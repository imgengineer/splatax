"""Pallas Mosaic GPU fused 3DGS, 2DGS, and UT pinhole projection forward & backward kernels."""

from __future__ import annotations

import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.experimental import pallas as pl
from jax.experimental.mosaic import gpu as mgpu
from jax.experimental.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, scf
from jaxlib.mlir.dialects import gpu as gpu_d
from jaxlib.mlir.dialects import math as math_d
from jaxlib.mlir.dialects import memref as memref_d

from .._constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND, MIN_COMPENSATION
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _emit_atomic_add_elem,
    _extract_splat,
    _ptx_abs,
    _ptx_ld_global_v4_f32,
    _ptx_rsqrt_approx,
    _ptx_st_global_v4_f32,
    _scalar_from_reg,
    mgpu_arange,
    mgpu_atomic_add,
    mgpu_call,
    mgpu_ceil,
    mgpu_full,
    mgpu_load,
    mgpu_program_id,
    mgpu_store,
    mgpu_zero_buffers,
    mgpu_zeros,
)

_LN2: float = 0.6931471805599453
_NO_REDUCE = plgpu.CompilerParams(reduction_scratch_bytes=0)


def _mgpu_reduce_add_cam12(
    gvm_ref,
    vb: Array,
    act: Array,
    vr_list: tuple[Array, ...],
    s_cam_ref,
) -> None:
    """Single-barrier 17-shuffle CTA reduction + parallel atomic_add for 12 camera-grad terms."""
    layout = plgpu.Layout.WG_STRIDED((128,), vec_size=1)
    act_c = plgpu.layout_cast(act.astype(jnp.int32), layout)
    vrs_c = tuple(plgpu.layout_cast(v.astype(jnp.float32), layout) for v in vr_list)
    vb_s = jnp.asarray(vb, dtype=jnp.int32)

    @plgpu.inline_mgpu(
        arg_types=(
            plgpu.RefType(),
            plgpu.RefType(),
            plgpu.Layout.WG_SPLAT,
            layout,
            *((layout,) * 12),
        ),
        return_type=(),
    )
    def _red12(ctx, gvm_ir, scam_ir, vb_fa, act_fa, *vr_fas):
        del ctx
        idx_ty = ir.IndexType.get()
        i32 = ir.IntegerType.get_signless(32)
        f32 = ir.F32Type.get()
        c0_i32 = arith.constant(i32, 0)
        c1_i32 = arith.constant(i32, 1)
        c0_f32 = arith.constant(f32, 0.0)

        tid = gpu_d.thread_id(gpu_d.Dimension.x)
        tid_i32 = arith.index_cast(i32, tid)
        warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
        lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
        vb_v = _extract_splat(vb_fa)

        is_act = arith.cmpi(
            arith.CmpIPredicate.ne, _scalar_from_reg(act_fa.registers.ravel()[0]), c0_i32
        )
        level: list[ir.Value] = [
            arith.select(is_act, _scalar_from_reg(vf.registers.ravel()[0]), c0_f32) for vf in vr_fas
        ] + [c0_f32] * 4  # pad 12 -> 16 for butterfly-packed warp_sums (17 shuffles total!)

        for step in range(5):
            bit = 4 - step
            delta = 1 << bit
            if step < 4:
                half = len(level) // 2
                shifted = lane_i32 if bit == 0 else arith.shrui(lane_i32, arith.constant(i32, bit))
                upper = arith.cmpi(arith.CmpIPredicate.ne, arith.andi(shifted, c1_i32), c0_i32)
                merged: list[ir.Value] = []
                for j in range(half):
                    a_v, b_v = level[j], level[j + half]
                    keep = arith.select(upper, b_v, a_v)
                    send = arith.select(upper, a_v, b_v)
                    merged.append(arith.addf(keep, mgpu.utils.shfl_bfly(send, delta)))
                level = merged
            else:
                level = [arith.addf(level[0], mgpu.utils.shfl_bfly(level[0], delta))]

        # Lanes 2*k (k=0..11) hold warp sum of vr_list[k] -> store to s_cam[warp*12 + k]
        k_i32 = arith.shrui(lane_i32, c1_i32)
        do_st = arith.andi(
            arith.cmpi(arith.CmpIPredicate.eq, arith.andi(lane_i32, c1_i32), c0_i32),
            arith.cmpi(arith.CmpIPredicate.slt, k_i32, arith.constant(i32, 12)),
        )
        if_st = scf.IfOp(do_st)
        with ir.InsertionPoint(if_st.then_block):
            s_off = arith.addi(
                arith.muli(arith.index_cast(idx_ty, warp_i32), arith.constant(idx_ty, 12)),
                arith.index_cast(idx_ty, k_i32),
            )
            memref_d.store(level[0], scam_ir, [s_off])
            scf.yield_([])
        gpu_d.barrier()

        if_fl = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, 12)))
        with ir.InsertionPoint(if_fl.then_block):
            acc = memref_d.load(scam_ir, [tid])
            for w in range(1, 4):
                acc = arith.addf(
                    acc, memref_d.load(scam_ir, [arith.addi(arith.constant(idx_ty, w * 12), tid)])
                )
            if_nz = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, acc, c0_f32))
            with ir.InsertionPoint(if_nz.then_block):
                _emit_atomic_add_elem(gvm_ir, arith.addi(vb_v, tid_i32), acc, True)
                scf.yield_([])
            scf.yield_([])

    _red12(gvm_ref, s_cam_ref, vb_s, act_c, *vrs_c)


def _quat_to_rot_vec(qw, qx, qy, qz):
    q_inv = lax.rsqrt(jnp.maximum(qw * qw + qx * qx + qy * qy + qz * qz, jnp.float32(1e-12)))
    w, x, y, z = qw * q_inv, qx * q_inv, qy * q_inv, qz * q_inv
    f1 = jnp.float32(1.0)
    f2 = jnp.float32(2.0)
    r00 = f1 - f2 * (y * y + z * z)
    r01 = f2 * (x * y - w * z)
    r02 = f2 * (x * z + w * y)
    r10 = f2 * (x * y + w * z)
    r11 = f1 - f2 * (x * x + z * z)
    r12 = f2 * (y * z - w * x)
    r20 = f2 * (x * z - w * y)
    r21 = f2 * (y * z + w * x)
    r22 = f1 - f2 * (x * x + y * y)
    return q_inv, w, x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22


def _rot_grad_to_quat(q_inv, w, x, y, z, v00, v01, v02, v10, v11, v12, v20, v21, v22):
    f2 = jnp.float32(2.0)
    vw = f2 * (y * v02 + z * v10 + x * v21 - z * v01 - x * v12 - y * v20)
    vx = f2 * (
        y * v01 + z * v02 + y * v10 - f2 * x * v11 - w * v12 + z * v20 + w * v21 - f2 * x * v22
    )
    vy = f2 * (
        jnp.float32(-2.0) * y * v00
        + x * v01
        + w * v02
        + x * v10
        + z * v12
        - w * v20
        + z * v21
        - f2 * y * v22
    )
    vz = f2 * (
        jnp.float32(-2.0) * z * v00
        - w * v01
        + x * v02
        + w * v10
        - f2 * z * v11
        + y * v12
        + x * v20
        + y * v21
    )
    dot = vw * w + vx * x + vy * y + vz * z
    return (
        (vw - dot * w) * q_inv,
        (vx - dot * x) * q_inv,
        (vy - dot * y) * q_inv,
        (vz - dot * z) * q_inv,
    )


# ===========================================================================
# 1. 3DGS Projection (Pinhole & Ortho)
# ===========================================================================


def _proj_3dgs_fwd_pallas(
    means_1d: Array,
    quats_1d: Array,
    scales_1d: Array,
    covars_1d: Array,
    vm_1d: Array,
    k_1d: Array,
    opa_1d: Array,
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
    use_covars: bool,
    calc_comp: bool,
    has_opa: bool,
    is_ortho: bool,
    packed_mode: int = 0,
    slots_1d: Array | None = None,
    nnz: int = 0,
):
    n_total = B * C * N
    block = 128
    slots_arg = jnp.zeros((1,), dtype=jnp.int32) if slots_1d is None else slots_1d

    def kernel(*k_args):
        m_ref, q_ref, s_ref, cov_ref, vm_ref, k_ref, op_ref, sl_ref = k_args[:8]
        out_refs = k_args[8:]
        bc_arg = mgpu_program_id(0)
        nb_arg = mgpu_program_id(1)

        @plgpu.inline_mgpu(
            arg_types=(
                *((_REF_RO,) * 8),
                *((_REF_WO,) * len(out_refs)),
                plgpu.Layout.WG_SPLAT,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run_fwd(ctx, *ir_args):
            del ctx
            m_ir, q_ir, s_ir, cov_ir, vm_ir, k_ir, op_ir, sl_ir = ir_args[:8]
            o_irs = ir_args[8:-2]
            bc_fa, nb_fa = ir_args[-2], ir_args[-1]
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i8 = ir.IntegerType.get_signless(8)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bc = _extract_splat(bc_fa)
            nb = _extract_splat(nb_fa)
            n_i32 = arith.addi(arith.muli(nb, arith.constant(i32, block)), tid_i32)

            if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, n_i32, arith.constant(i32, N)))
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

                b_idx = arith.divui(bc, arith.constant(i32, C))
                idx_i32 = arith.addi(arith.muli(bc, arith.constant(i32, N)), n_i32)
                bn_i32 = arith.addi(arith.muli(b_idx, arith.constant(i32, N)), n_i32)
                idx_i = arith.index_cast(idx_ty, idx_i32)
                bn_i = arith.index_cast(idx_ty, bn_i32)

                vb = arith.muli(arith.index_cast(idx_ty, bc), arith.constant(idx_ty, 16))
                R00 = memref_d.load(vm_ir, [vb])
                R01 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 1))])
                R02 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 2))])
                t0 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 3))])
                R10 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 4))])
                R11 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 5))])
                R12 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 6))])
                t1 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 7))])
                R20 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 8))])
                R21 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 9))])
                R22 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 10))])
                t2 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 11))])

                bn3 = arith.muli(bn_i, c3_idx)
                mx = memref_d.load(m_ir, [bn3])
                my = memref_d.load(m_ir, [arith.addi(bn3, c1_idx)])
                mz = memref_d.load(m_ir, [arith.addi(bn3, c2_idx)])
                tx = math_d.fma(R00, mx, math_d.fma(R01, my, math_d.fma(R02, mz, t0)))
                ty = math_d.fma(R10, mx, math_d.fma(R11, my, math_d.fma(R12, mz, t1)))
                tz = math_d.fma(R20, mx, math_d.fma(R21, my, math_d.fma(R22, mz, t2)))

                in_z = arith.andi(
                    arith.cmpf(arith.CmpFPredicate.OGE, tz, arith.constant(f32, float(near_plane))),
                    arith.cmpf(arith.CmpFPredicate.OLE, tz, arith.constant(f32, float(far_plane))),
                )
                if has_opa:
                    if_op = scf.IfOp(in_z, [i1, f32], has_else=True)
                    with ir.InsertionPoint(if_op.then_block):
                        op_v = memref_d.load(op_ir, [bn_i])
                        if eps2d >= 0.0:
                            ok_op = arith.cmpf(
                                arith.CmpFPredicate.OGE,
                                op_v,
                                arith.constant(f32, float(ALPHA_THRESHOLD)),
                            )
                        else:
                            ok_op = arith.constant(i1, 1)
                        scf.yield_([ok_op, op_v])
                    with ir.InsertionPoint(if_op.else_block):
                        scf.yield_([c0_i1, c0_f])
                    valid0, raw_opac = if_op.results[0], if_op.results[1]
                else:
                    valid0, raw_opac = in_z, c1_f

                res_tys = [i1, i32, i32, f32, f32, f32, f32, f32, f32]
                if_v0 = scf.IfOp(valid0, res_tys, has_else=True)
                with ir.InsertionPoint(if_v0.then_block):
                    if use_covars:
                        bn6 = arith.muli(bn_i, arith.constant(idx_ty, 6))
                        s00 = memref_d.load(cov_ir, [bn6])
                        s01 = memref_d.load(cov_ir, [arith.addi(bn6, c1_idx)])
                        s02 = memref_d.load(cov_ir, [arith.addi(bn6, c2_idx)])
                        s11 = memref_d.load(cov_ir, [arith.addi(bn6, c3_idx)])
                        s12 = memref_d.load(cov_ir, [arith.addi(bn6, arith.constant(idx_ty, 4))])
                        s22 = memref_d.load(cov_ir, [arith.addi(bn6, arith.constant(idx_ty, 5))])
                    else:
                        bn4_i64 = arith.muli(arith.extsi(i64, bn_i32), arith.constant(i64, 4))
                        qw, qx, qy, qz = _ptx_ld_global_v4_f32(q_ir, bn4_i64)
                        q_n2 = math_d.fma(
                            qw, qw, math_d.fma(qx, qx, math_d.fma(qy, qy, arith.mulf(qz, qz)))
                        )
                        c_qeps = arith.constant(f32, 1e-12)
                        q_inv = _ptx_rsqrt_approx(
                            arith.select(
                                arith.cmpf(arith.CmpFPredicate.OGT, q_n2, c_qeps), q_n2, c_qeps
                            )
                        )
                        w, x, y, z = (
                            arith.mulf(qw, q_inv),
                            arith.mulf(qx, q_inv),
                            arith.mulf(qy, q_inv),
                            arith.mulf(qz, q_inv),
                        )
                        sx = memref_d.load(s_ir, [bn3])
                        sy = memref_d.load(s_ir, [arith.addi(bn3, c1_idx)])
                        sz = memref_d.load(s_ir, [arith.addi(bn3, c2_idx)])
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
                        s00 = math_d.fma(m00, m00, math_d.fma(m01, m01, arith.mulf(m02, m02)))
                        s01 = math_d.fma(m00, m10, math_d.fma(m01, m11, arith.mulf(m02, m12)))
                        s02 = math_d.fma(m00, m20, math_d.fma(m01, m21, arith.mulf(m02, m22)))
                        s11 = math_d.fma(m10, m10, math_d.fma(m11, m11, arith.mulf(m12, m12)))
                        s12 = math_d.fma(m10, m20, math_d.fma(m11, m21, arith.mulf(m12, m22)))
                        s22 = math_d.fma(m20, m20, math_d.fma(m21, m21, arith.mulf(m22, m22)))

                    a00 = math_d.fma(R00, s00, math_d.fma(R01, s01, arith.mulf(R02, s02)))
                    a01 = math_d.fma(R00, s01, math_d.fma(R01, s11, arith.mulf(R02, s12)))
                    a02 = math_d.fma(R00, s02, math_d.fma(R01, s12, arith.mulf(R02, s22)))
                    a10 = math_d.fma(R10, s00, math_d.fma(R11, s01, arith.mulf(R12, s02)))
                    a11 = math_d.fma(R10, s01, math_d.fma(R11, s11, arith.mulf(R12, s12)))
                    a12 = math_d.fma(R10, s02, math_d.fma(R11, s12, arith.mulf(R12, s22)))
                    a20 = math_d.fma(R20, s00, math_d.fma(R21, s01, arith.mulf(R22, s02)))
                    a21 = math_d.fma(R20, s01, math_d.fma(R21, s11, arith.mulf(R22, s12)))
                    a22 = math_d.fma(R20, s02, math_d.fma(R21, s12, arith.mulf(R22, s22)))

                    cc00 = math_d.fma(a00, R00, math_d.fma(a01, R01, arith.mulf(a02, R02)))
                    cc01 = math_d.fma(a00, R10, math_d.fma(a01, R11, arith.mulf(a02, R12)))
                    cc02 = math_d.fma(a00, R20, math_d.fma(a01, R21, arith.mulf(a02, R22)))
                    cc11 = math_d.fma(a10, R10, math_d.fma(a11, R11, arith.mulf(a12, R12)))
                    cc12 = math_d.fma(a10, R20, math_d.fma(a11, R21, arith.mulf(a12, R22)))
                    cc22 = math_d.fma(a20, R20, math_d.fma(a21, R21, arith.mulf(a22, R22)))

                    kb = arith.muli(arith.index_cast(idx_ty, bc), arith.constant(idx_ty, 9))
                    fx = memref_d.load(k_ir, [kb])
                    fy = memref_d.load(k_ir, [arith.addi(kb, arith.constant(idx_ty, 4))])
                    cx = memref_d.load(k_ir, [arith.addi(kb, c2_idx)])
                    cy = memref_d.load(k_ir, [arith.addi(kb, arith.constant(idx_ty, 5))])
                    c_w_f = arith.constant(f32, float(width))
                    c_h_f = arith.constant(f32, float(height))

                    if is_ortho:
                        u2d = math_d.fma(fx, tx, cx)
                        v2d = math_d.fma(fy, ty, cy)
                        j00, j02, j11, j12 = fx, c0_f, fy, c0_f
                    else:
                        safe_tz = arith.select(
                            arith.cmpf(
                                arith.CmpFPredicate.OGT, _ptx_abs(tz), arith.constant(f32, 1e-8)
                            ),
                            tz,
                            c1_f,
                        )
                        rz = arith.divf(c1_f, safe_tz)
                        rz2 = arith.mulf(rz, rz)
                        inv_fx = arith.divf(c1_f, fx)
                        inv_fy = arith.divf(c1_f, fy)
                        tan_fovx = arith.mulf(arith.constant(f32, 0.5 * width), inv_fx)
                        tan_fovy = arith.mulf(arith.constant(f32, 0.5 * height), inv_fy)
                        c03_f = arith.constant(f32, 0.3)
                        lim_xp = math_d.fma(
                            c03_f, tan_fovx, arith.mulf(arith.subf(c_w_f, cx), inv_fx)
                        )
                        lim_xn = math_d.fma(c03_f, tan_fovx, arith.mulf(cx, inv_fx))
                        lim_yp = math_d.fma(
                            c03_f, tan_fovy, arith.mulf(arith.subf(c_h_f, cy), inv_fy)
                        )
                        lim_yn = math_d.fma(c03_f, tan_fovy, arith.mulf(cy, inv_fy))
                        rx_r = arith.mulf(tx, rz)
                        ry_r = arith.mulf(ty, rz)
                        neg_lxn = arith.negf(lim_xn)
                        neg_lyn = arith.negf(lim_yn)
                        cl_x = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, rx_r, neg_lxn), rx_r, neg_lxn
                        )
                        cl_x = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLT, cl_x, lim_xp), cl_x, lim_xp
                        )
                        cl_y = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, ry_r, neg_lyn), ry_r, neg_lyn
                        )
                        cl_y = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLT, cl_y, lim_yp), cl_y, lim_yp
                        )
                        tx_c = arith.mulf(tz, cl_x)
                        ty_c = arith.mulf(tz, cl_y)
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
                    v00 = math_d.fma(b00, j00, arith.mulf(b02, j02))
                    v01 = math_d.fma(b01, j11, arith.mulf(b02, j12))
                    v11 = math_d.fma(b11, j11, arith.mulf(b12, j12))

                    det_orig = math_d.fma(v00, v11, arith.negf(arith.mulf(v01, v01)))
                    c_eps2d = arith.constant(f32, float(eps2d))
                    c00 = arith.addf(v00, c_eps2d)
                    c01 = v01
                    c11 = arith.addf(v11, c_eps2d)
                    det_blur = math_d.fma(c00, c11, arith.negf(arith.mulf(c01, c01)))
                    val = arith.cmpf(arith.CmpFPredicate.OGT, det_blur, c0_f)
                    inv_det = arith.select(
                        val, arith.divf(c1_f, arith.select(val, det_blur, c1_f)), c0_f
                    )
                    if calc_comp:
                        ratio = arith.select(val, arith.mulf(det_orig, inv_det), c0_f)
                        c_mc2 = arith.constant(f32, float(MIN_COMPENSATION * MIN_COMPENSATION))
                        comp = math_d.sqrt(
                            arith.select(
                                arith.cmpf(arith.CmpFPredicate.OGT, ratio, c_mc2), ratio, c_mc2
                            )
                        )
                    else:
                        comp = c1_f

                    c_ext = arith.constant(f32, float(GAUSSIAN_EXTEND))
                    if has_opa:
                        opac = arith.mulf(raw_opac, comp) if calc_comp else raw_opac
                        c_athr = arith.constant(f32, float(ALPHA_THRESHOLD))
                        val = arith.andi(val, arith.cmpf(arith.CmpFPredicate.OGE, opac, c_athr))
                        safe_op = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, opac, c_athr), opac, c_athr
                        )
                        ext_c = math_d.sqrt(
                            arith.mulf(
                                c2_f,
                                math_d.log(
                                    arith.mulf(
                                        safe_op, arith.constant(f32, float(1.0 / ALPHA_THRESHOLD))
                                    )
                                ),
                            )
                        )
                        ext = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLT, ext_c, c_ext), ext_c, c_ext
                        )
                    else:
                        ext = c_ext

                    rx_f = math_d.ceil(
                        arith.mulf(
                            ext,
                            math_d.sqrt(
                                arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, c00, c0_f), c00, c0_f
                                )
                            ),
                        )
                    )
                    ry_f = math_d.ceil(
                        arith.mulf(
                            ext,
                            math_d.sqrt(
                                arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, c11, c0_f), c11, c0_f
                                )
                            ),
                        )
                    )
                    c_rclip = arith.constant(f32, float(radius_clip))
                    val = arith.andi(
                        val,
                        arith.andi(
                            arith.ori(
                                arith.cmpf(arith.CmpFPredicate.OGT, rx_f, c_rclip),
                                arith.cmpf(arith.CmpFPredicate.OGT, ry_f, c_rclip),
                            ),
                            arith.andi(
                                arith.andi(
                                    arith.cmpf(
                                        arith.CmpFPredicate.OGT, arith.addf(u2d, rx_f), c0_f
                                    ),
                                    arith.cmpf(
                                        arith.CmpFPredicate.OLT, arith.subf(u2d, rx_f), c_w_f
                                    ),
                                ),
                                arith.andi(
                                    arith.cmpf(
                                        arith.CmpFPredicate.OGT, arith.addf(v2d, ry_f), c0_f
                                    ),
                                    arith.cmpf(
                                        arith.CmpFPredicate.OLT, arith.subf(v2d, ry_f), c_h_f
                                    ),
                                ),
                            ),
                        ),
                    )
                    scf.yield_(
                        [
                            val,
                            arith.fptosi(i32, rx_f),
                            arith.fptosi(i32, ry_f),
                            u2d,
                            v2d,
                            arith.mulf(c11, inv_det),
                            arith.negf(arith.mulf(c01, inv_det)),
                            arith.mulf(c00, inv_det),
                            comp,
                        ]
                    )
                with ir.InsertionPoint(if_v0.else_block):
                    scf.yield_([c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f])

                rv = list(if_v0.results)
                v_ok = rv[0]
                if packed_mode == 1:
                    vis_o = o_irs[0]
                    memref_d.store(
                        arith.select(v_ok, arith.constant(i8, 1), arith.constant(i8, 0)),
                        vis_o,
                        [idx_i],
                    )
                elif packed_mode == 2:
                    bids_o, cids_o, gids_o, rad_o, m2d_o, dep_o, con_o, cmp_o = o_irs
                    if_p = scf.IfOp(v_ok)
                    with ir.InsertionPoint(if_p.then_block):
                        slot_i32 = arith.subi(memref_d.load(sl_ir, [idx_i]), arith.constant(i32, 1))
                        slot_i = arith.index_cast(idx_ty, slot_i32)
                        s2 = arith.muli(slot_i, c2_idx)
                        s3 = arith.muli(slot_i, c3_idx)
                        c_idx_i32 = arith.subi(bc, arith.muli(b_idx, arith.constant(i32, C)))
                        memref_d.store(b_idx, bids_o, [slot_i])
                        memref_d.store(c_idx_i32, cids_o, [slot_i])
                        memref_d.store(n_i32, gids_o, [slot_i])
                        memref_d.store(rv[1], rad_o, [s2])
                        memref_d.store(rv[2], rad_o, [arith.addi(s2, c1_idx)])
                        memref_d.store(rv[3], m2d_o, [s2])
                        memref_d.store(rv[4], m2d_o, [arith.addi(s2, c1_idx)])
                        memref_d.store(tz, dep_o, [slot_i])
                        memref_d.store(rv[5], con_o, [s3])
                        memref_d.store(rv[6], con_o, [arith.addi(s3, c1_idx)])
                        memref_d.store(rv[7], con_o, [arith.addi(s3, c2_idx)])
                        if calc_comp:
                            memref_d.store(rv[8], cmp_o, [slot_i])
                        scf.yield_([])
                else:
                    rad_o, m2d_o, dep_o, con_o, cmp_o = o_irs
                    idx2 = arith.muli(idx_i, c2_idx)
                    idx3 = arith.muli(idx_i, c3_idx)
                    memref_d.store(arith.select(v_ok, rv[1], c0_i32), rad_o, [idx2])
                    memref_d.store(
                        arith.select(v_ok, rv[2], c0_i32), rad_o, [arith.addi(idx2, c1_idx)]
                    )
                    memref_d.store(arith.select(v_ok, rv[3], c0_f), m2d_o, [idx2])
                    memref_d.store(
                        arith.select(v_ok, rv[4], c0_f), m2d_o, [arith.addi(idx2, c1_idx)]
                    )
                    memref_d.store(arith.select(v_ok, tz, c0_f), dep_o, [idx_i])
                    memref_d.store(arith.select(v_ok, rv[5], c0_f), con_o, [idx3])
                    memref_d.store(
                        arith.select(v_ok, rv[6], c0_f), con_o, [arith.addi(idx3, c1_idx)]
                    )
                    memref_d.store(
                        arith.select(v_ok, rv[7], c0_f), con_o, [arith.addi(idx3, c2_idx)]
                    )
                    if calc_comp:
                        memref_d.store(arith.select(v_ok, rv[8], c0_f), cmp_o, [idx_i])
                scf.yield_([])

        _run_fwd(
            m_ref,
            q_ref,
            s_ref,
            cov_ref,
            vm_ref,
            k_ref,
            op_ref,
            sl_ref,
            *out_refs,
            bc_arg,
            nb_arg,
        )

    if packed_mode == 1:
        out_shape: Any = jax.ShapeDtypeStruct((n_total,), jnp.int8)
    elif packed_mode == 2:
        out_shape = (
            jax.ShapeDtypeStruct((nnz,), jnp.int32),
            jax.ShapeDtypeStruct((nnz,), jnp.int32),
            jax.ShapeDtypeStruct((nnz,), jnp.int32),
            jax.ShapeDtypeStruct((nnz * 2,), jnp.int32),
            jax.ShapeDtypeStruct((nnz * 2,), jnp.float32),
            jax.ShapeDtypeStruct((nnz,), jnp.float32),
            jax.ShapeDtypeStruct((nnz * 3,), jnp.float32),
            jax.ShapeDtypeStruct((nnz if calc_comp else 1,), jnp.float32),
        )
    else:
        out_shape = (
            jax.ShapeDtypeStruct((n_total * 2,), jnp.int32),
            jax.ShapeDtypeStruct((n_total * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_total,), jnp.float32),
            jax.ShapeDtypeStruct((n_total * 3,), jnp.float32),
            jax.ShapeDtypeStruct((n_total if calc_comp else 1,), jnp.float32),
        )

    return mgpu_call(
        kernel,
        out_shape=out_shape,
        grid=(B * C, pl.cdiv(N, block)),
        num_threads=1,
        compiler_params=_NO_REDUCE,
    )(means_1d, quats_1d, scales_1d, covars_1d, vm_1d, k_1d, opa_1d, slots_arg)


def _proj_3dgs_bwd_pallas(
    means_1d: Array,
    quats_1d: Array,
    scales_1d: Array,
    covars_1d: Array,
    vm_1d: Array,
    k_1d: Array,
    radii_1d: Array,
    conics_1d: Array,
    comps_1d: Array,
    v_m2d_1d: Array,
    v_dep_1d: Array,
    v_con_1d: Array,
    v_cmp_1d: Array,
    *,
    B: int,
    C: int,
    N: int,
    width: int,
    height: int,
    eps2d: float,
    use_covars: bool,
    calc_comp: bool,
    is_ortho: bool,
    compute_cam_grad: bool = True,
    packed_ids: tuple[Array, Array, Array] | None = None,
    nnz: int = 0,
):
    bn_count = max(B * N, 1)
    bc_count = max(B * C, 1)
    is_packed = packed_ids is not None
    single_cam = (C == 1) and (not is_packed)
    use_smem_cam = compute_cam_grad and (not is_packed)
    block = 256

    out_specs: list[tuple[str, int]] = [("gm", bn_count * 3)]
    if use_covars:
        out_specs.append(("gcov", bn_count * 6))
    else:
        out_specs.append(("gq", bn_count * 4))
        out_specs.append(("gs", bn_count * 3))
    if compute_cam_grad:
        out_specs.append(("gvm", bc_count * 16))

    d_i32 = jnp.zeros((1,), dtype=jnp.int32)
    b_ids_a, c_ids_a, g_ids_a = packed_ids if packed_ids is not None else (d_i32, d_i32, d_i32)
    ro_args = (
        means_1d,
        quats_1d,
        scales_1d,
        covars_1d,
        vm_1d,
        k_1d,
        radii_1d,
        conics_1d,
        comps_1d,
        v_m2d_1d,
        v_dep_1d,
        v_con_1d,
        v_cmp_1d,
        b_ids_a,
        c_ids_a,
        g_ids_a,
    )
    n_ro = len(ro_args)
    n_out = len(out_specs)
    zero_out_indices = [
        i for i, (name, _) in enumerate(out_specs) if (name == "gvm" or not single_cam)
    ]
    zero_bufs = (
        mgpu_zero_buffers([out_specs[i][1] for i in zero_out_indices]) if zero_out_indices else ()
    )
    n_zb = len(zero_bufs)
    aliases = (
        {n_ro + k: out_i for k, out_i in enumerate(zero_out_indices)} if zero_out_indices else None
    )
    aliased_out_set = set(zero_out_indices)

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_zb : n_ro + n_zb + n_out]
        s_cam_refs = k_args[n_ro + n_zb + n_out :]
        bc_arg = mgpu_program_id(0)
        nb_arg = mgpu_program_id(1)

        out_arg_types = tuple(_REF_RW if i in aliased_out_set else _REF_WO for i in range(n_out))
        arg_types: tuple[object, ...] = (
            *((_REF_RO,) * n_ro),
            *out_arg_types,
            *((plgpu.RefType(),) * len(s_cam_refs)),
            plgpu.Layout.WG_SPLAT,
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_bwd(ctx, *ir_args):
            del ctx
            (
                m_ir,
                q_ir,
                s_ir,
                cov_ir,
                vm_ir,
                k_ir,
                rad_ir,
                con_ir,
                cmp_ir,
                vm2d_ir,
                vdep_ir,
                vcon_ir,
                vcmp_ir,
                bids_ir,
                cids_ir,
                gids_ir,
            ) = ir_args[:n_ro]
            out_irs = ir_args[n_ro : n_ro + n_out]
            out_map = {name: ref for (name, _), ref in zip(out_specs, out_irs, strict=True)}
            gm_ir = out_map["gm"]
            gq_ir = out_map.get("gq")
            gs_ir = out_map.get("gs")
            gcov_ir = out_map.get("gcov")
            gvm_ir = out_map.get("gvm")
            s_cam_ir = ir_args[n_ro + n_out] if use_smem_cam else None
            bc_grid = _extract_splat(ir_args[-2])
            nb = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))

            c0_i1 = arith.constant(i1, 0)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c3_idx = arith.constant(idx_ty, 3)
            c0_f = arith.constant(f32, 0.0)
            c05_f = arith.constant(f32, 0.5)
            c1_f = arith.constant(f32, 1.0)
            c2_f = arith.constant(f32, 2.0)
            cm2_f = arith.constant(f32, -2.0)

            elem_i32 = arith.addi(arith.muli(nb, arith.constant(i32, block)), tid_i32)
            in_b = arith.cmpi(
                arith.CmpIPredicate.slt, elem_i32, arith.constant(i32, nnz if is_packed else N)
            )

            cam_res_tys = [f32] * 12 if use_smem_cam else []
            if_in = scf.IfOp(in_b, cam_res_tys, has_else=use_smem_cam)
            with ir.InsertionPoint(if_in.then_block):
                if is_packed:
                    idx_i32 = elem_i32
                    idx_i = arith.index_cast(idx_ty, idx_i32)
                    b_idx = memref_d.load(bids_ir, [idx_i])
                    c_idx = memref_d.load(cids_ir, [idx_i])
                    n_i32 = memref_d.load(gids_ir, [idx_i])
                    bc = arith.addi(arith.muli(b_idx, arith.constant(i32, C)), c_idx)
                    bn_i32 = arith.addi(arith.muli(b_idx, arith.constant(i32, N)), n_i32)
                else:
                    bc = bc_grid
                    n_i32 = elem_i32
                    b_idx = arith.divui(bc, arith.constant(i32, C))
                    idx_i32 = arith.addi(arith.muli(bc, arith.constant(i32, N)), n_i32)
                    bn_i32 = arith.addi(arith.muli(b_idx, arith.constant(i32, N)), n_i32)
                    idx_i = arith.index_cast(idx_ty, idx_i32)
                bn_i = arith.index_cast(idx_ty, bn_i32)
                idx2 = arith.muli(idx_i, c2_idx)
                rx = memref_d.load(rad_ir, [idx2])
                ry = memref_d.load(rad_ir, [arith.addi(idx2, c1_idx)])
                vis = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                    arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                )
                # Only load cotangents for visible Gaussians!
                cot_tys = [i1, f32, f32, f32, f32, f32, f32, f32]
                if_vis = scf.IfOp(vis, cot_tys, has_else=True)
                with ir.InsertionPoint(if_vis.then_block):
                    idx3 = arith.muli(idx_i, c3_idx)
                    vc0 = memref_d.load(vcon_ir, [idx3])
                    vc1 = arith.mulf(c05_f, memref_d.load(vcon_ir, [arith.addi(idx3, c1_idx)]))
                    vc2 = memref_d.load(vcon_ir, [arith.addi(idx3, c2_idx)])
                    vu = memref_d.load(vm2d_ir, [idx2])
                    vv = memref_d.load(vm2d_ir, [arith.addi(idx2, c1_idx)])
                    vtz_in = memref_d.load(vdep_ir, [idx_i])
                    v_comp = memref_d.load(vcmp_ir, [idx_i]) if calc_comp else c0_f
                    cmag = arith.addf(
                        arith.addf(_ptx_abs(vc0), _ptx_abs(vc1)),
                        arith.addf(
                            arith.addf(_ptx_abs(vc2), _ptx_abs(vu)),
                            arith.addf(_ptx_abs(vv), _ptx_abs(vtz_in)),
                        ),
                    )
                    if calc_comp:
                        cmag = arith.addf(cmag, _ptx_abs(v_comp))
                    has_g = arith.cmpf(arith.CmpFPredicate.OGT, cmag, c0_f)
                    scf.yield_([has_g, vc0, vc1, vc2, vu, vv, vtz_in, v_comp])
                with ir.InsertionPoint(if_vis.else_block):
                    scf.yield_([c0_i1, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f])

                act, vc0, vc1, vc2, vu, vv, vtz_in, v_comp = list(if_vis.results)
                if_act = scf.IfOp(act, cam_res_tys, has_else=(single_cam or use_smem_cam))
                with ir.InsertionPoint(if_act.then_block):
                    vb = arith.muli(arith.index_cast(idx_ty, bc), arith.constant(idx_ty, 16))
                    R00 = memref_d.load(vm_ir, [vb])
                    R01 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 1))])
                    R02 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 2))])
                    t0 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 3))])
                    R10 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 4))])
                    R11 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 5))])
                    R12 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 6))])
                    t1 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 7))])
                    R20 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 8))])
                    R21 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 9))])
                    R22 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 10))])
                    t2 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 11))])

                    bn3 = arith.muli(bn_i, c3_idx)
                    mx = memref_d.load(m_ir, [bn3])
                    my = memref_d.load(m_ir, [arith.addi(bn3, c1_idx)])
                    mz = memref_d.load(m_ir, [arith.addi(bn3, c2_idx)])
                    tx = math_d.fma(R00, mx, math_d.fma(R01, my, math_d.fma(R02, mz, t0)))
                    ty = math_d.fma(R10, mx, math_d.fma(R11, my, math_d.fma(R12, mz, t1)))
                    tz = math_d.fma(R20, mx, math_d.fma(R21, my, math_d.fma(R22, mz, t2)))

                    q_inv = w = x = y = z = sx = sy = sz = c0_f
                    q00 = q01 = q02 = q10 = q11 = q12 = q20 = q21 = q22 = c0_f
                    m00 = m01 = m02 = m10 = m11 = m12 = m20 = m21 = m22 = c0_f
                    if use_covars:
                        bn6 = arith.muli(bn_i, arith.constant(idx_ty, 6))
                        s00 = memref_d.load(cov_ir, [bn6])
                        s01 = memref_d.load(cov_ir, [arith.addi(bn6, c1_idx)])
                        s02 = memref_d.load(cov_ir, [arith.addi(bn6, c2_idx)])
                        s11 = memref_d.load(cov_ir, [arith.addi(bn6, c3_idx)])
                        s12 = memref_d.load(cov_ir, [arith.addi(bn6, arith.constant(idx_ty, 4))])
                        s22 = memref_d.load(cov_ir, [arith.addi(bn6, arith.constant(idx_ty, 5))])
                    else:
                        bn4_i64 = arith.muli(arith.extsi(i64, bn_i32), arith.constant(i64, 4))
                        qw, qx, qy, qz = _ptx_ld_global_v4_f32(q_ir, bn4_i64)
                        q_n2 = math_d.fma(
                            qw, qw, math_d.fma(qx, qx, math_d.fma(qy, qy, arith.mulf(qz, qz)))
                        )
                        c_qeps = arith.constant(f32, 1e-12)
                        q_inv = _ptx_rsqrt_approx(
                            arith.select(
                                arith.cmpf(arith.CmpFPredicate.OGT, q_n2, c_qeps), q_n2, c_qeps
                            )
                        )
                        w, x, y, z = (
                            arith.mulf(qw, q_inv),
                            arith.mulf(qx, q_inv),
                            arith.mulf(qy, q_inv),
                            arith.mulf(qz, q_inv),
                        )
                        xx, yy, zz = arith.mulf(x, x), arith.mulf(y, y), arith.mulf(z, z)
                        xy, xz, yz = arith.mulf(x, y), arith.mulf(x, z), arith.mulf(y, z)
                        wx, wy, wz = arith.mulf(w, x), arith.mulf(w, y), arith.mulf(w, z)
                        q00 = math_d.fma(cm2_f, arith.addf(yy, zz), c1_f)
                        q01 = arith.mulf(c2_f, arith.subf(xy, wz))
                        q02 = arith.mulf(c2_f, arith.addf(xz, wy))
                        q10 = arith.mulf(c2_f, arith.addf(xy, wz))
                        q11 = math_d.fma(cm2_f, arith.addf(xx, zz), c1_f)
                        q12 = arith.mulf(c2_f, arith.subf(yz, wx))
                        q20 = arith.mulf(c2_f, arith.subf(xz, wy))
                        q21 = arith.mulf(c2_f, arith.addf(yz, wx))
                        q22 = math_d.fma(cm2_f, arith.addf(xx, yy), c1_f)
                        sx = memref_d.load(s_ir, [bn3])
                        sy = memref_d.load(s_ir, [arith.addi(bn3, c1_idx)])
                        sz = memref_d.load(s_ir, [arith.addi(bn3, c2_idx)])
                        m00, m01, m02 = (
                            arith.mulf(q00, sx),
                            arith.mulf(q01, sy),
                            arith.mulf(q02, sz),
                        )
                        m10, m11, m12 = (
                            arith.mulf(q10, sx),
                            arith.mulf(q11, sy),
                            arith.mulf(q12, sz),
                        )
                        m20, m21, m22 = (
                            arith.mulf(q20, sx),
                            arith.mulf(q21, sy),
                            arith.mulf(q22, sz),
                        )
                        s00 = math_d.fma(m00, m00, math_d.fma(m01, m01, arith.mulf(m02, m02)))
                        s01 = math_d.fma(m00, m10, math_d.fma(m01, m11, arith.mulf(m02, m12)))
                        s02 = math_d.fma(m00, m20, math_d.fma(m01, m21, arith.mulf(m02, m22)))
                        s11 = math_d.fma(m10, m10, math_d.fma(m11, m11, arith.mulf(m12, m12)))
                        s12 = math_d.fma(m10, m20, math_d.fma(m11, m21, arith.mulf(m12, m22)))
                        s22 = math_d.fma(m20, m20, math_d.fma(m21, m21, arith.mulf(m22, m22)))

                    a00 = math_d.fma(R00, s00, math_d.fma(R01, s01, arith.mulf(R02, s02)))
                    a01 = math_d.fma(R00, s01, math_d.fma(R01, s11, arith.mulf(R02, s12)))
                    a02 = math_d.fma(R00, s02, math_d.fma(R01, s12, arith.mulf(R02, s22)))
                    a10 = math_d.fma(R10, s00, math_d.fma(R11, s01, arith.mulf(R12, s02)))
                    a11 = math_d.fma(R10, s01, math_d.fma(R11, s11, arith.mulf(R12, s12)))
                    a12 = math_d.fma(R10, s02, math_d.fma(R11, s12, arith.mulf(R12, s22)))
                    a20 = math_d.fma(R20, s00, math_d.fma(R21, s01, arith.mulf(R22, s02)))
                    a21 = math_d.fma(R20, s01, math_d.fma(R21, s11, arith.mulf(R22, s12)))
                    a22 = math_d.fma(R20, s02, math_d.fma(R21, s12, arith.mulf(R22, s22)))

                    cc00 = math_d.fma(a00, R00, math_d.fma(a01, R01, arith.mulf(a02, R02)))
                    cc01 = math_d.fma(a00, R10, math_d.fma(a01, R11, arith.mulf(a02, R12)))
                    cc02 = math_d.fma(a00, R20, math_d.fma(a01, R21, arith.mulf(a02, R22)))
                    cc11 = math_d.fma(a10, R10, math_d.fma(a11, R11, arith.mulf(a12, R12)))
                    cc12 = math_d.fma(a10, R20, math_d.fma(a11, R21, arith.mulf(a12, R22)))
                    cc22 = math_d.fma(a20, R20, math_d.fma(a21, R21, arith.mulf(a22, R22)))

                    kb = arith.muli(arith.index_cast(idx_ty, bc), arith.constant(idx_ty, 9))
                    fx = memref_d.load(k_ir, [kb])
                    fy = memref_d.load(k_ir, [arith.addi(kb, arith.constant(idx_ty, 4))])
                    cx = memref_d.load(k_ir, [arith.addi(kb, c2_idx)])
                    cy = memref_d.load(k_ir, [arith.addi(kb, arith.constant(idx_ty, 5))])

                    rz = rz2 = tx_c = ty_c = c0_f
                    tx_in = ty_in = c0_i1
                    if is_ortho:
                        j00, j02, j11, j12 = fx, c0_f, fy, c0_f
                    else:
                        safe_tz = arith.select(
                            arith.cmpf(
                                arith.CmpFPredicate.OGT, _ptx_abs(tz), arith.constant(f32, 1e-8)
                            ),
                            tz,
                            c1_f,
                        )
                        rz = arith.divf(c1_f, safe_tz)
                        rz2 = arith.mulf(rz, rz)
                        inv_fx = arith.divf(c1_f, fx)
                        inv_fy = arith.divf(c1_f, fy)
                        c_w_f = arith.constant(f32, float(width))
                        c_h_f = arith.constant(f32, float(height))
                        tan_fovx = arith.mulf(arith.constant(f32, 0.5 * width), inv_fx)
                        tan_fovy = arith.mulf(arith.constant(f32, 0.5 * height), inv_fy)
                        c03_f = arith.constant(f32, 0.3)
                        lim_xp = math_d.fma(
                            c03_f, tan_fovx, arith.mulf(arith.subf(c_w_f, cx), inv_fx)
                        )
                        lim_xn = math_d.fma(c03_f, tan_fovx, arith.mulf(cx, inv_fx))
                        lim_yp = math_d.fma(
                            c03_f, tan_fovy, arith.mulf(arith.subf(c_h_f, cy), inv_fy)
                        )
                        lim_yn = math_d.fma(c03_f, tan_fovy, arith.mulf(cy, inv_fy))
                        rx_r = arith.mulf(tx, rz)
                        ry_r = arith.mulf(ty, rz)
                        neg_lxn = arith.negf(lim_xn)
                        neg_lyn = arith.negf(lim_yn)
                        tx_in = arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OGE, rx_r, neg_lxn),
                            arith.cmpf(arith.CmpFPredicate.OLE, rx_r, lim_xp),
                        )
                        ty_in = arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OGE, ry_r, neg_lyn),
                            arith.cmpf(arith.CmpFPredicate.OLE, ry_r, lim_yp),
                        )
                        cl_x = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, rx_r, neg_lxn), rx_r, neg_lxn
                        )
                        cl_x = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLT, cl_x, lim_xp), cl_x, lim_xp
                        )
                        cl_y = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, ry_r, neg_lyn), ry_r, neg_lyn
                        )
                        cl_y = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLT, cl_y, lim_yp), cl_y, lim_yp
                        )
                        tx_c = arith.mulf(tz, cl_x)
                        ty_c = arith.mulf(tz, cl_y)
                        j00 = arith.mulf(fx, rz)
                        j02 = arith.negf(arith.mulf(arith.mulf(fx, tx_c), rz2))
                        j11 = arith.mulf(fy, rz)
                        j12 = arith.negf(arith.mulf(arith.mulf(fy, ty_c), rz2))

                    b00 = math_d.fma(j00, cc00, arith.mulf(j02, cc02))
                    b01 = math_d.fma(j00, cc01, arith.mulf(j02, cc12))
                    b02 = math_d.fma(j00, cc02, arith.mulf(j02, cc22))
                    b10 = math_d.fma(j11, cc01, arith.mulf(j12, cc02))
                    b11 = math_d.fma(j11, cc11, arith.mulf(j12, cc12))
                    b12 = math_d.fma(j11, cc12, arith.mulf(j12, cc22))
                    v00 = math_d.fma(b00, j00, arith.mulf(b02, j02))
                    v01 = math_d.fma(b01, j11, arith.mulf(b02, j12))
                    v11 = math_d.fma(b11, j11, arith.mulf(b12, j12))

                    idx3 = arith.muli(idx_i, c3_idx)
                    c0 = memref_d.load(con_ir, [idx3])
                    c1 = memref_d.load(con_ir, [arith.addi(idx3, c1_idx)])
                    c2 = memref_d.load(con_ir, [arith.addi(idx3, c2_idx)])
                    t00 = math_d.fma(c0, vc0, arith.mulf(c1, vc1))
                    t01 = math_d.fma(c0, vc1, arith.mulf(c1, vc2))
                    t10 = math_d.fma(c1, vc0, arith.mulf(c2, vc1))
                    t11 = math_d.fma(c1, vc1, arith.mulf(c2, vc2))
                    v_cov2d_00 = arith.negf(math_d.fma(t00, c0, arith.mulf(t01, c1)))
                    v_cov2d_01 = arith.negf(math_d.fma(t00, c1, arith.mulf(t01, c2)))
                    v_cov2d_11 = arith.negf(math_d.fma(t10, c1, arith.mulf(t11, c2)))

                    if calc_comp:
                        comp_v = memref_d.load(cmp_ir, [idx_i])
                        c_eps2d = arith.constant(f32, float(eps2d))
                        c00_b = arith.addf(v00, c_eps2d)
                        c11_b = arith.addf(v11, c_eps2d)
                        det_b = math_d.fma(c00_b, c11_b, arith.negf(arith.mulf(v01, v01)))
                        det_o = math_d.fma(v00, v11, arith.negf(arith.mulf(v01, v01)))
                        c_de = arith.constant(f32, 1e-12)
                        safe_db = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, det_b, c_de), det_b, c_de
                        )
                        ratio = arith.divf(det_o, safe_db)
                        cmp_ok = arith.andi(
                            arith.cmpf(
                                arith.CmpFPredicate.OGT,
                                ratio,
                                arith.constant(f32, float(MIN_COMPENSATION * MIN_COMPENSATION)),
                            ),
                            arith.cmpf(arith.CmpFPredicate.OGT, comp_v, c0_f),
                        )
                        v_ratio = arith.select(
                            cmp_ok,
                            arith.divf(
                                arith.mulf(c05_f, v_comp), arith.select(cmp_ok, comp_v, c1_f)
                            ),
                            c0_f,
                        )
                        inv_db = arith.select(
                            cmp_ok, arith.divf(c1_f, arith.select(cmp_ok, det_b, c1_f)), c0_f
                        )
                        v_do = arith.mulf(v_ratio, inv_db)
                        v_db = arith.negf(
                            arith.mulf(arith.mulf(v_ratio, det_o), arith.mulf(inv_db, inv_db))
                        )
                        v_cov2d_00 = math_d.fma(v_db, c11_b, math_d.fma(v_do, v11, v_cov2d_00))
                        v_cov2d_11 = math_d.fma(v_db, c00_b, math_d.fma(v_do, v00, v_cov2d_11))
                        v_cov2d_01 = math_d.fma(arith.negf(arith.addf(v_do, v_db)), v01, v_cov2d_01)

                    jt00 = arith.mulf(j00, v_cov2d_00)
                    jt01 = arith.mulf(j00, v_cov2d_01)
                    jt10 = arith.mulf(j11, v_cov2d_01)
                    jt11 = arith.mulf(j11, v_cov2d_11)
                    jt20 = math_d.fma(j02, v_cov2d_00, arith.mulf(j12, v_cov2d_01))
                    jt21 = math_d.fma(j02, v_cov2d_01, arith.mulf(j12, v_cov2d_11))
                    vcc00 = arith.mulf(jt00, j00)
                    vcc01 = arith.mulf(jt01, j11)
                    vcc02 = math_d.fma(jt00, j02, arith.mulf(jt01, j12))
                    vcc11 = arith.mulf(jt11, j11)
                    vcc12 = math_d.fma(jt10, j02, arith.mulf(jt11, j12))
                    vcc22 = math_d.fma(jt20, j02, arith.mulf(jt21, j12))

                    vj00 = arith.mulf(
                        c2_f, math_d.fma(v_cov2d_00, b00, arith.mulf(v_cov2d_01, b10))
                    )
                    vj02 = arith.mulf(
                        c2_f, math_d.fma(v_cov2d_00, b02, arith.mulf(v_cov2d_01, b12))
                    )
                    vj11 = arith.mulf(
                        c2_f, math_d.fma(v_cov2d_01, b01, arith.mulf(v_cov2d_11, b11))
                    )
                    vj12 = arith.mulf(
                        c2_f, math_d.fma(v_cov2d_01, b02, arith.mulf(v_cov2d_11, b12))
                    )

                    if is_ortho:
                        vtx = arith.mulf(fx, vu)
                        vty = arith.mulf(fy, vv)
                        vtz = vtz_in
                    else:
                        v_txc = arith.negf(arith.mulf(arith.mulf(fx, rz2), vj02))
                        v_tyc = arith.negf(arith.mulf(arith.mulf(fy, rz2), vj12))
                        vtx = arith.addf(
                            arith.mulf(arith.mulf(fx, rz), vu),
                            arith.select(tx_in, v_txc, c0_f),
                        )
                        vty = arith.addf(
                            arith.mulf(arith.mulf(fy, rz), vv),
                            arith.select(ty_in, v_tyc, c0_f),
                        )
                        t_sub1 = arith.mulf(
                            math_d.fma(fx, arith.mulf(tx, vu), arith.mulf(fy, arith.mulf(ty, vv))),
                            rz2,
                        )
                        t_sub2 = arith.mulf(math_d.fma(fx, vj00, arith.mulf(fy, vj11)), rz2)
                        t_add3 = arith.mulf(
                            arith.mulf(
                                c2_f,
                                math_d.fma(
                                    arith.mulf(fx, tx_c),
                                    vj02,
                                    arith.mulf(arith.mulf(fy, ty_c), vj12),
                                ),
                            ),
                            arith.mulf(rz2, rz),
                        )
                        vtz = arith.addf(
                            arith.subf(arith.subf(vtz_in, t_sub1), t_sub2),
                            arith.addf(
                                t_add3,
                                arith.addf(
                                    arith.select(
                                        tx_in, c0_f, arith.mulf(v_txc, arith.mulf(tx_c, rz))
                                    ),
                                    arith.select(
                                        ty_in, c0_f, arith.mulf(v_tyc, arith.mulf(ty_c, rz))
                                    ),
                                ),
                            ),
                        )

                    vmx = math_d.fma(R00, vtx, math_d.fma(R10, vty, arith.mulf(R20, vtz)))
                    vmy = math_d.fma(R01, vtx, math_d.fma(R11, vty, arith.mulf(R21, vtz)))
                    vmz = math_d.fma(R02, vtx, math_d.fma(R12, vty, arith.mulf(R22, vtz)))
                    if single_cam:
                        memref_d.store(vmx, gm_ir, [bn3])
                        memref_d.store(vmy, gm_ir, [arith.addi(bn3, c1_idx)])
                        memref_d.store(vmz, gm_ir, [arith.addi(bn3, c2_idx)])
                    else:
                        bn3_i32 = arith.muli(bn_i32, arith.constant(i32, 3))
                        _emit_atomic_add_elem(gm_ir, bn3_i32, vmx, True)
                        _emit_atomic_add_elem(gm_ir, arith.addi(bn3_i32, c1_i32), vmy, True)
                        _emit_atomic_add_elem(
                            gm_ir, arith.addi(bn3_i32, arith.constant(i32, 2)), vmz, True
                        )

                    p00 = math_d.fma(R00, vcc00, math_d.fma(R10, vcc01, arith.mulf(R20, vcc02)))
                    p01 = math_d.fma(R00, vcc01, math_d.fma(R10, vcc11, arith.mulf(R20, vcc12)))
                    p02 = math_d.fma(R00, vcc02, math_d.fma(R10, vcc12, arith.mulf(R20, vcc22)))
                    p10 = math_d.fma(R01, vcc00, math_d.fma(R11, vcc01, arith.mulf(R21, vcc02)))
                    p11 = math_d.fma(R01, vcc01, math_d.fma(R11, vcc11, arith.mulf(R21, vcc12)))
                    p12 = math_d.fma(R01, vcc02, math_d.fma(R11, vcc12, arith.mulf(R21, vcc22)))
                    p20 = math_d.fma(R02, vcc00, math_d.fma(R12, vcc01, arith.mulf(R22, vcc02)))
                    p21 = math_d.fma(R02, vcc01, math_d.fma(R12, vcc11, arith.mulf(R22, vcc12)))
                    p22 = math_d.fma(R02, vcc02, math_d.fma(R12, vcc12, arith.mulf(R22, vcc22)))

                    vs00 = math_d.fma(p00, R00, math_d.fma(p01, R10, arith.mulf(p02, R20)))
                    vs01 = math_d.fma(p00, R01, math_d.fma(p01, R11, arith.mulf(p02, R21)))
                    vs02 = math_d.fma(p00, R02, math_d.fma(p01, R12, arith.mulf(p02, R22)))
                    vs11 = math_d.fma(p10, R01, math_d.fma(p11, R11, arith.mulf(p12, R21)))
                    vs12 = math_d.fma(p10, R02, math_d.fma(p11, R12, arith.mulf(p12, R22)))
                    vs22 = math_d.fma(p20, R02, math_d.fma(p21, R12, arith.mulf(p22, R22)))

                    if use_covars:
                        assert gcov_ir is not None
                        gcv = (
                            vs00,
                            arith.mulf(c2_f, vs01),
                            arith.mulf(c2_f, vs02),
                            vs11,
                            arith.mulf(c2_f, vs12),
                            vs22,
                        )
                        if single_cam:
                            bn6 = arith.muli(bn_i, arith.constant(idx_ty, 6))
                            for ki in range(6):
                                memref_d.store(
                                    gcv[ki],
                                    gcov_ir,
                                    [
                                        bn6
                                        if ki == 0
                                        else arith.addi(bn6, arith.constant(idx_ty, ki))
                                    ],
                                )
                        else:
                            bn6_i32 = arith.muli(bn_i32, arith.constant(i32, 6))
                            for ki in range(6):
                                _emit_atomic_add_elem(
                                    gcov_ir,
                                    bn6_i32
                                    if ki == 0
                                    else arith.addi(bn6_i32, arith.constant(i32, ki)),
                                    gcv[ki],
                                    True,
                                )
                    else:
                        assert gs_ir is not None and gq_ir is not None
                        vm00 = arith.mulf(
                            c2_f,
                            math_d.fma(vs00, m00, math_d.fma(vs01, m10, arith.mulf(vs02, m20))),
                        )
                        vm01 = arith.mulf(
                            c2_f,
                            math_d.fma(vs00, m01, math_d.fma(vs01, m11, arith.mulf(vs02, m21))),
                        )
                        vm02 = arith.mulf(
                            c2_f,
                            math_d.fma(vs00, m02, math_d.fma(vs01, m12, arith.mulf(vs02, m22))),
                        )
                        vm10 = arith.mulf(
                            c2_f,
                            math_d.fma(vs01, m00, math_d.fma(vs11, m10, arith.mulf(vs12, m20))),
                        )
                        vm11 = arith.mulf(
                            c2_f,
                            math_d.fma(vs01, m01, math_d.fma(vs11, m11, arith.mulf(vs12, m21))),
                        )
                        vm12 = arith.mulf(
                            c2_f,
                            math_d.fma(vs01, m02, math_d.fma(vs11, m12, arith.mulf(vs12, m22))),
                        )
                        vm20 = arith.mulf(
                            c2_f,
                            math_d.fma(vs02, m00, math_d.fma(vs12, m10, arith.mulf(vs22, m20))),
                        )
                        vm21 = arith.mulf(
                            c2_f,
                            math_d.fma(vs02, m01, math_d.fma(vs12, m11, arith.mulf(vs22, m21))),
                        )
                        vm22 = arith.mulf(
                            c2_f,
                            math_d.fma(vs02, m02, math_d.fma(vs12, m12, arith.mulf(vs22, m22))),
                        )

                        gsx = math_d.fma(vm00, q00, math_d.fma(vm10, q10, arith.mulf(vm20, q20)))
                        gsy = math_d.fma(vm01, q01, math_d.fma(vm11, q11, arith.mulf(vm21, q21)))
                        gsz = math_d.fma(vm02, q02, math_d.fma(vm12, q12, arith.mulf(vm22, q22)))

                        vr00, vr01, vr02 = (
                            arith.mulf(vm00, sx),
                            arith.mulf(vm01, sy),
                            arith.mulf(vm02, sz),
                        )
                        vr10, vr11, vr12 = (
                            arith.mulf(vm10, sx),
                            arith.mulf(vm11, sy),
                            arith.mulf(vm12, sz),
                        )
                        vr20, vr21, vr22 = (
                            arith.mulf(vm20, sx),
                            arith.mulf(vm21, sy),
                            arith.mulf(vm22, sz),
                        )
                        vw = arith.mulf(
                            c2_f,
                            math_d.fma(
                                x,
                                arith.subf(vr21, vr12),
                                math_d.fma(
                                    y,
                                    arith.subf(vr02, vr20),
                                    arith.mulf(z, arith.subf(vr10, vr01)),
                                ),
                            ),
                        )
                        vx = arith.mulf(
                            c2_f,
                            math_d.fma(
                                cm2_f,
                                arith.mulf(x, arith.addf(vr11, vr22)),
                                math_d.fma(
                                    y,
                                    arith.addf(vr01, vr10),
                                    math_d.fma(
                                        z,
                                        arith.addf(vr02, vr20),
                                        arith.mulf(w, arith.subf(vr21, vr12)),
                                    ),
                                ),
                            ),
                        )
                        vy = arith.mulf(
                            c2_f,
                            math_d.fma(
                                cm2_f,
                                arith.mulf(y, arith.addf(vr00, vr22)),
                                math_d.fma(
                                    x,
                                    arith.addf(vr01, vr10),
                                    math_d.fma(
                                        z,
                                        arith.addf(vr12, vr21),
                                        arith.mulf(w, arith.subf(vr02, vr20)),
                                    ),
                                ),
                            ),
                        )
                        vz = arith.mulf(
                            c2_f,
                            math_d.fma(
                                cm2_f,
                                arith.mulf(z, arith.addf(vr00, vr11)),
                                math_d.fma(
                                    x,
                                    arith.addf(vr02, vr20),
                                    math_d.fma(
                                        y,
                                        arith.addf(vr12, vr21),
                                        arith.mulf(w, arith.subf(vr10, vr01)),
                                    ),
                                ),
                            ),
                        )
                        dot_q = math_d.fma(
                            vw, w, math_d.fma(vx, x, math_d.fma(vy, y, arith.mulf(vz, z)))
                        )
                        neg_dq = arith.negf(dot_q)
                        gqw = arith.mulf(math_d.fma(neg_dq, w, vw), q_inv)
                        gqx = arith.mulf(math_d.fma(neg_dq, x, vx), q_inv)
                        gqy = arith.mulf(math_d.fma(neg_dq, y, vy), q_inv)
                        gqz = arith.mulf(math_d.fma(neg_dq, z, vz), q_inv)

                        if single_cam:
                            memref_d.store(gsx, gs_ir, [bn3])
                            memref_d.store(gsy, gs_ir, [arith.addi(bn3, c1_idx)])
                            memref_d.store(gsz, gs_ir, [arith.addi(bn3, c2_idx)])
                            bn4_i64 = arith.muli(arith.extsi(i64, bn_i32), arith.constant(i64, 4))
                            _ptx_st_global_v4_f32(gqw, gqx, gqy, gqz, gq_ir, bn4_i64)
                        else:
                            bn3_i32 = arith.muli(bn_i32, arith.constant(i32, 3))
                            _emit_atomic_add_elem(gs_ir, bn3_i32, gsx, True)
                            _emit_atomic_add_elem(gs_ir, arith.addi(bn3_i32, c1_i32), gsy, True)
                            _emit_atomic_add_elem(
                                gs_ir, arith.addi(bn3_i32, arith.constant(i32, 2)), gsz, True
                            )
                            bn4_i32 = arith.muli(bn_i32, arith.constant(i32, 4))
                            _emit_atomic_add_elem(gq_ir, bn4_i32, gqw, True)
                            _emit_atomic_add_elem(gq_ir, arith.addi(bn4_i32, c1_i32), gqx, True)
                            _emit_atomic_add_elem(
                                gq_ir, arith.addi(bn4_i32, arith.constant(i32, 2)), gqy, True
                            )
                            _emit_atomic_add_elem(
                                gq_ir, arith.addi(bn4_i32, arith.constant(i32, 3)), gqz, True
                            )

                    if compute_cam_grad:
                        cam12_vals = [
                            math_d.fma(
                                vtx,
                                mx,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        vcc00,
                                        a00,
                                        math_d.fma(vcc01, a10, arith.mulf(vcc02, a20)),
                                    ),
                                ),
                            ),
                            math_d.fma(
                                vtx,
                                my,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        vcc00,
                                        a01,
                                        math_d.fma(vcc01, a11, arith.mulf(vcc02, a21)),
                                    ),
                                ),
                            ),
                            math_d.fma(
                                vtx,
                                mz,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        vcc00,
                                        a02,
                                        math_d.fma(vcc01, a12, arith.mulf(vcc02, a22)),
                                    ),
                                ),
                            ),
                            vtx,
                            math_d.fma(
                                vty,
                                mx,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        vcc01,
                                        a00,
                                        math_d.fma(vcc11, a10, arith.mulf(vcc12, a20)),
                                    ),
                                ),
                            ),
                            math_d.fma(
                                vty,
                                my,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        vcc01,
                                        a01,
                                        math_d.fma(vcc11, a11, arith.mulf(vcc12, a21)),
                                    ),
                                ),
                            ),
                            math_d.fma(
                                vty,
                                mz,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        vcc01,
                                        a02,
                                        math_d.fma(vcc11, a12, arith.mulf(vcc12, a22)),
                                    ),
                                ),
                            ),
                            vty,
                            math_d.fma(
                                vtz,
                                mx,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        vcc02,
                                        a00,
                                        math_d.fma(vcc12, a10, arith.mulf(vcc22, a20)),
                                    ),
                                ),
                            ),
                            math_d.fma(
                                vtz,
                                my,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        vcc02,
                                        a01,
                                        math_d.fma(vcc12, a11, arith.mulf(vcc22, a21)),
                                    ),
                                ),
                            ),
                            math_d.fma(
                                vtz,
                                mz,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        vcc02,
                                        a02,
                                        math_d.fma(vcc12, a12, arith.mulf(vcc22, a22)),
                                    ),
                                ),
                            ),
                            vtz,
                        ]
                        if is_packed:
                            assert gvm_ir is not None
                            vb_i32 = arith.muli(bc, arith.constant(i32, 16))
                            for ki in range(12):
                                _emit_atomic_add_elem(
                                    gvm_ir,
                                    vb_i32
                                    if ki == 0
                                    else arith.addi(vb_i32, arith.constant(i32, ki)),
                                    cam12_vals[ki],
                                    True,
                                )
                            scf.yield_([])
                        else:
                            scf.yield_(cam12_vals)
                    else:
                        scf.yield_([])
                if single_cam or use_smem_cam:
                    with ir.InsertionPoint(if_act.else_block):
                        if single_cam:
                            bn3 = arith.muli(bn_i, c3_idx)
                            memref_d.store(c0_f, gm_ir, [bn3])
                            memref_d.store(c0_f, gm_ir, [arith.addi(bn3, c1_idx)])
                            memref_d.store(c0_f, gm_ir, [arith.addi(bn3, c2_idx)])
                            if use_covars:
                                assert gcov_ir is not None
                                bn6 = arith.muli(bn_i, arith.constant(idx_ty, 6))
                                for ki in range(6):
                                    memref_d.store(
                                        c0_f,
                                        gcov_ir,
                                        [
                                            bn6
                                            if ki == 0
                                            else arith.addi(bn6, arith.constant(idx_ty, ki))
                                        ],
                                    )
                            else:
                                assert gs_ir is not None and gq_ir is not None
                                memref_d.store(c0_f, gs_ir, [bn3])
                                memref_d.store(c0_f, gs_ir, [arith.addi(bn3, c1_idx)])
                                memref_d.store(c0_f, gs_ir, [arith.addi(bn3, c2_idx)])
                                bn4_i64 = arith.muli(
                                    arith.extsi(i64, bn_i32), arith.constant(i64, 4)
                                )
                                _ptx_st_global_v4_f32(c0_f, c0_f, c0_f, c0_f, gq_ir, bn4_i64)
                        scf.yield_([c0_f] * 12 if use_smem_cam else [])
                scf.yield_(list(if_act.results) if use_smem_cam else [])
            if use_smem_cam:
                with ir.InsertionPoint(if_in.else_block):
                    scf.yield_([c0_f] * 12)
                assert s_cam_ir is not None and gvm_ir is not None
                level: list[ir.Value] = list(if_in.results) + [c0_f] * 4
                for step in range(5):
                    bit = 4 - step
                    delta = 1 << bit
                    if step < 4:
                        half = len(level) // 2
                        shifted = (
                            lane_i32
                            if bit == 0
                            else arith.shrui(lane_i32, arith.constant(i32, bit))
                        )
                        upper = arith.cmpi(
                            arith.CmpIPredicate.ne, arith.andi(shifted, c1_i32), c0_i32
                        )
                        merged: list[ir.Value] = []
                        for j in range(half):
                            a_v, b_v = level[j], level[j + half]
                            keep = arith.select(upper, b_v, a_v)
                            send = arith.select(upper, a_v, b_v)
                            merged.append(arith.addf(keep, mgpu.utils.shfl_bfly(send, delta)))
                        level = merged
                    else:
                        level = [arith.addf(level[0], mgpu.utils.shfl_bfly(level[0], delta))]
                k_i32 = arith.shrui(lane_i32, c1_i32)
                do_st = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.eq, arith.andi(lane_i32, c1_i32), c0_i32),
                    arith.cmpi(arith.CmpIPredicate.slt, k_i32, arith.constant(i32, 12)),
                )
                if_st = scf.IfOp(do_st)
                with ir.InsertionPoint(if_st.then_block):
                    s_off = arith.addi(
                        arith.muli(arith.index_cast(idx_ty, warp_i32), arith.constant(idx_ty, 12)),
                        arith.index_cast(idx_ty, k_i32),
                    )
                    memref_d.store(level[0], s_cam_ir, [s_off])
                    scf.yield_([])
                gpu_d.barrier()
                if_fl = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, 12))
                )
                with ir.InsertionPoint(if_fl.then_block):
                    acc = memref_d.load(s_cam_ir, [tid])
                    for w in range(1, 8):
                        acc = arith.addf(
                            acc,
                            memref_d.load(
                                s_cam_ir, [arith.addi(arith.constant(idx_ty, w * 12), tid)]
                            ),
                        )
                    if_nz = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, acc, c0_f))
                    with ir.InsertionPoint(if_nz.then_block):
                        vb_i32 = arith.muli(bc_grid, arith.constant(i32, 16))
                        _emit_atomic_add_elem(gvm_ir, arith.addi(vb_i32, tid_i32), acc, True)
                        scf.yield_([])
                    scf.yield_([])

        _run_bwd(*ro_refs, *out_refs, *s_cam_refs, bc_arg, nb_arg)

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for _, sz in out_specs),
        grid=(1, pl.cdiv(nnz, block)) if is_packed else (B * C, pl.cdiv(N, block)),
        input_output_aliases=aliases,
        scratch_types=(plgpu.SMEM((8 * 12,), jnp.float32),) if use_smem_cam else (),
        num_threads=2,
        uninit_outputs=True,
        compiler_params=_NO_REDUCE,
    )(*ro_args, *zero_bufs)
    res_t = tuple(res) if isinstance(res, (tuple, list)) else (res,)
    out_vals = {name: arr for (name, _), arr in zip(out_specs, res_t, strict=True)}
    z1 = jnp.zeros((1,), dtype=jnp.float32)
    return (
        out_vals["gm"],
        out_vals.get("gq", z1),
        out_vals.get("gs", z1),
        out_vals.get("gcov", z1),
        out_vals.get("gvm", z1),
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20),
)
def _proj_3dgs_pallas_op(
    m_f,
    q_f,
    s_f,
    cov_f,
    vm_f,
    k_f,
    op_f,
    B: int,
    C: int,
    N: int,
    width: int,
    height: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    use_covars: bool,
    calc_comp: bool,
    has_opa: bool,
    is_ortho: bool,
    compute_cam_grad: bool,
):
    del compute_cam_grad
    return _proj_3dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        cov_f,
        vm_f,
        k_f,
        op_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        use_covars=use_covars,
        calc_comp=calc_comp,
        has_opa=has_opa,
        is_ortho=is_ortho,
    )


def _proj_3dgs_pallas_fwd(
    m_f,
    q_f,
    s_f,
    cov_f,
    vm_f,
    k_f,
    op_f,
    B,
    C,
    N,
    width,
    height,
    eps2d,
    near_plane,
    far_plane,
    radius_clip,
    use_covars,
    calc_comp,
    has_opa,
    is_ortho,
    compute_cam_grad,
):
    del compute_cam_grad
    rad, m2d, dep, con, cmp_ = _proj_3dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        cov_f,
        vm_f,
        k_f,
        op_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        use_covars=use_covars,
        calc_comp=calc_comp,
        has_opa=has_opa,
        is_ortho=is_ortho,
    )
    return (rad, m2d, dep, con, cmp_), (m_f, q_f, s_f, cov_f, vm_f, k_f, rad, con, cmp_)


def _proj_3dgs_pallas_bwd(
    B,
    C,
    N,
    width,
    height,
    eps2d,
    near_plane,
    far_plane,
    radius_clip,
    use_covars,
    calc_comp,
    has_opa,
    is_ortho,
    compute_cam_grad,
    res,
    cotangents,
):
    del near_plane, far_plane, radius_clip
    m_f, q_f, s_f, cov_f, vm_f, k_f, rad, con, cmp_ = res
    _, v_m2d, v_dep, v_con, v_cmp = cotangents
    gm, gq, gs, gcov, gvm = _proj_3dgs_bwd_pallas(
        m_f,
        q_f,
        s_f,
        cov_f,
        vm_f,
        k_f,
        rad,
        con,
        cmp_,
        v_m2d.astype(jnp.float32).reshape(-1),
        v_dep.astype(jnp.float32).reshape(-1),
        v_con.astype(jnp.float32).reshape(-1),
        v_cmp.astype(jnp.float32).reshape(-1),
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        eps2d=eps2d,
        use_covars=use_covars,
        calc_comp=calc_comp,
        is_ortho=is_ortho,
        compute_cam_grad=compute_cam_grad,
    )
    return (
        gm,
        gq if not use_covars else jnp.broadcast_to(jnp.float32(0.0), q_f.shape),
        gs if not use_covars else jnp.broadcast_to(jnp.float32(0.0), s_f.shape),
        gcov if use_covars else jnp.broadcast_to(jnp.float32(0.0), cov_f.shape),
        gvm if compute_cam_grad else jnp.broadcast_to(jnp.float32(0.0), vm_f.shape),
        jnp.broadcast_to(jnp.float32(0.0), k_f.shape),
        jnp.broadcast_to(jnp.float32(0.0), (1,))
        if not has_opa
        else jnp.broadcast_to(jnp.float32(0.0), (B * N,)),
    )


_proj_3dgs_pallas_op.defvjp(_proj_3dgs_pallas_fwd, _proj_3dgs_pallas_bwd)


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22),
)
def _proj_3dgs_packed_pallas_op(
    m_f,
    q_f,
    s_f,
    cov_f,
    vm_f,
    k_f,
    op_f,
    slots,
    B: int,
    C: int,
    N: int,
    nnz: int,
    width: int,
    height: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    use_covars: bool,
    calc_comp: bool,
    has_opa: bool,
    is_ortho: bool,
    compute_cam_grad: bool,
):
    del compute_cam_grad
    return _proj_3dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        cov_f,
        vm_f,
        k_f,
        op_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        use_covars=use_covars,
        calc_comp=calc_comp,
        has_opa=has_opa,
        is_ortho=is_ortho,
        packed_mode=2,
        slots_1d=slots,
        nnz=nnz,
    )


def _proj_3dgs_packed_pallas_fwd(
    m_f,
    q_f,
    s_f,
    cov_f,
    vm_f,
    k_f,
    op_f,
    slots,
    B,
    C,
    N,
    nnz,
    width,
    height,
    eps2d,
    near_plane,
    far_plane,
    radius_clip,
    use_covars,
    calc_comp,
    has_opa,
    is_ortho,
    compute_cam_grad,
):
    del compute_cam_grad
    out = _proj_3dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        cov_f,
        vm_f,
        k_f,
        op_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        use_covars=use_covars,
        calc_comp=calc_comp,
        has_opa=has_opa,
        is_ortho=is_ortho,
        packed_mode=2,
        slots_1d=slots,
        nnz=nnz,
    )
    b_ids, c_ids, g_ids, rad, _m2d, _dep, con, cmp_ = out
    return out, (m_f, q_f, s_f, cov_f, vm_f, k_f, b_ids, c_ids, g_ids, rad, con, cmp_)


def _proj_3dgs_packed_pallas_bwd(
    B,
    C,
    N,
    nnz,
    width,
    height,
    eps2d,
    near_plane,
    far_plane,
    radius_clip,
    use_covars,
    calc_comp,
    has_opa,
    is_ortho,
    compute_cam_grad,
    res,
    cotangents,
):
    del near_plane, far_plane, radius_clip
    m_f, q_f, s_f, cov_f, vm_f, k_f, b_ids, c_ids, g_ids, rad, con, cmp_ = res
    _, _, _, _, v_m2d, v_dep, v_con, v_cmp = cotangents
    gm, gq, gs, gcov, gvm = _proj_3dgs_bwd_pallas(
        m_f,
        q_f,
        s_f,
        cov_f,
        vm_f,
        k_f,
        rad,
        con,
        cmp_,
        v_m2d.astype(jnp.float32).reshape(-1),
        v_dep.astype(jnp.float32).reshape(-1),
        v_con.astype(jnp.float32).reshape(-1),
        v_cmp.astype(jnp.float32).reshape(-1),
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        eps2d=eps2d,
        use_covars=use_covars,
        calc_comp=calc_comp,
        is_ortho=is_ortho,
        compute_cam_grad=compute_cam_grad,
        packed_ids=(b_ids, c_ids, g_ids),
        nnz=nnz,
    )
    return (
        gm,
        gq if not use_covars else jnp.broadcast_to(jnp.float32(0.0), q_f.shape),
        gs if not use_covars else jnp.broadcast_to(jnp.float32(0.0), s_f.shape),
        gcov if use_covars else jnp.broadcast_to(jnp.float32(0.0), cov_f.shape),
        gvm if compute_cam_grad else jnp.broadcast_to(jnp.float32(0.0), vm_f.shape),
        jnp.broadcast_to(jnp.float32(0.0), k_f.shape),
        jnp.broadcast_to(jnp.float32(0.0), (1,))
        if not has_opa
        else jnp.broadcast_to(jnp.float32(0.0), (B * N,)),
        None,
    )


_proj_3dgs_packed_pallas_op.defvjp(_proj_3dgs_packed_pallas_fwd, _proj_3dgs_packed_pallas_bwd)


def fully_fused_projection_pallas(
    means: Array,
    covars: Array | None,
    quats: Array | None,
    scales: Array | None,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    eps2d: float = 0.3,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    calc_compensations: bool = False,
    camera_model: str = "pinhole",
    opacities: Array | None = None,
    compute_cam_grad: bool = True,
    packed: bool = False,
):
    """Pallas Mosaic GPU fused 3DGS projection (dense & packed) matching fully_fused_projection_cute."""
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    out_prefix = (*batch_shape, C, N)
    if B * C * N == 0:
        if packed:
            return (
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((B * C + 1,), dtype=jnp.int32),
                jnp.zeros((0, 2), dtype=jnp.int32),
                jnp.zeros((0, 2), dtype=jnp.float32),
                jnp.zeros((0,), dtype=jnp.float32),
                jnp.zeros((0, 3), dtype=jnp.float32),
                jnp.zeros((0,), dtype=jnp.float32) if calc_compensations else None,
            )
        return (
            jnp.zeros((*out_prefix, 2), dtype=jnp.int32),
            jnp.zeros((*out_prefix, 2), dtype=jnp.float32),
            jnp.zeros(out_prefix, dtype=jnp.float32),
            jnp.zeros((*out_prefix, 3), dtype=jnp.float32),
            jnp.zeros(out_prefix, dtype=jnp.float32) if calc_compensations else None,
        )

    use_covars = covars is not None
    is_ortho = camera_model == "ortho"
    has_opa = opacities is not None
    m_f = means.astype(jnp.float32).reshape(-1)
    vm_f = viewmats.astype(jnp.float32).reshape(-1)
    k_f = Ks.astype(jnp.float32).reshape(-1)
    if use_covars:
        assert covars is not None
        if covars.ndim >= 3 and covars.shape[-2:] == (3, 3):
            cov6 = jnp.stack(
                [
                    covars[..., 0, 0],
                    0.5 * (covars[..., 0, 1] + covars[..., 1, 0]),
                    0.5 * (covars[..., 0, 2] + covars[..., 2, 0]),
                    covars[..., 1, 1],
                    0.5 * (covars[..., 1, 2] + covars[..., 2, 1]),
                    covars[..., 2, 2],
                ],
                axis=-1,
            )
        else:
            cov6 = covars
        cov_f = cov6.astype(jnp.float32).reshape(-1)
        q_f = jnp.zeros((1,), dtype=jnp.float32)
        s_f = jnp.zeros((1,), dtype=jnp.float32)
    else:
        assert quats is not None and scales is not None
        cov_f = jnp.zeros((1,), dtype=jnp.float32)
        q_f = quats.astype(jnp.float32).reshape(-1)
        s_f = scales.astype(jnp.float32).reshape(-1)
    op_f = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_opa
        else jax.lax.stop_gradient(
            jnp.broadcast_to(opacities, (*batch_shape, N)).astype(jnp.float32).reshape(-1)
        )
    )

    if packed:
        vis_u8 = _proj_3dgs_fwd_pallas(
            jax.lax.stop_gradient(m_f),
            jax.lax.stop_gradient(q_f),
            jax.lax.stop_gradient(s_f),
            jax.lax.stop_gradient(cov_f),
            jax.lax.stop_gradient(vm_f),
            k_f,
            op_f,
            B=B,
            C=C,
            N=N,
            width=int(width),
            height=int(height),
            eps2d=float(eps2d),
            near_plane=float(near_plane),
            far_plane=float(far_plane),
            radius_clip=float(radius_clip),
            use_covars=use_covars,
            calc_comp=bool(calc_compensations),
            has_opa=has_opa,
            is_ortho=is_ortho,
            packed_mode=1,
        )
        slots = jnp.cumsum(vis_u8.astype(jnp.int32), dtype=jnp.int32)
        indptr = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), slots[N - 1 :: N]])
        if isinstance(slots, jax.core.Tracer):
            raise ValueError(
                "fully_fused_projection(..., packed=True) has data-dependent output length "
                "and cannot be traced under jax.jit/vmap; pass packed=False inside @jax.jit."
            )
        nnz = int(slots[-1])
        if nnz == 0:
            return (
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                indptr,
                jnp.zeros((0, 2), dtype=jnp.int32),
                jnp.zeros((0, 2), dtype=jnp.float32),
                jnp.zeros((0,), dtype=jnp.float32),
                jnp.zeros((0, 3), dtype=jnp.float32),
                jnp.zeros((0,), dtype=jnp.float32) if calc_compensations else None,
            )
        b_ids, c_ids, g_ids, rad, m2d, dep, con, cmp_ = _proj_3dgs_packed_pallas_op(
            m_f,
            q_f,
            s_f,
            cov_f,
            vm_f,
            k_f,
            op_f,
            slots,
            B,
            C,
            N,
            nnz,
            int(width),
            int(height),
            float(eps2d),
            float(near_plane),
            float(far_plane),
            float(radius_clip),
            use_covars,
            bool(calc_compensations),
            has_opa,
            is_ortho,
            bool(compute_cam_grad),
        )
        return (
            b_ids,
            c_ids,
            g_ids,
            indptr,
            rad.reshape(nnz, 2),
            m2d.reshape(nnz, 2),
            dep.reshape(nnz),
            con.reshape(nnz, 3),
            cmp_.reshape(nnz) if calc_compensations else None,
        )

    rad, m2d, dep, con, cmp_ = _proj_3dgs_pallas_op(
        m_f,
        q_f,
        s_f,
        cov_f,
        vm_f,
        k_f,
        op_f,
        B,
        C,
        N,
        int(width),
        int(height),
        float(eps2d),
        float(near_plane),
        float(far_plane),
        float(radius_clip),
        use_covars,
        bool(calc_compensations),
        has_opa,
        is_ortho,
        bool(compute_cam_grad),
    )
    return (
        rad.reshape(*out_prefix, 2),
        m2d.reshape(*out_prefix, 2),
        dep.reshape(*out_prefix),
        con.reshape(*out_prefix, 3),
        cmp_.reshape(*out_prefix) if calc_compensations else None,
    )


# ===========================================================================
# 2. 2DGS Surfel Projection
# ===========================================================================


def _proj_2dgs_fwd_pallas(
    m_f: Array,
    q_f: Array,
    s_f: Array,
    vm_f: Array,
    k_f: Array,
    *,
    B: int,
    C: int,
    N: int,
    width: int,
    height: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    packed_mode: int = 0,
    slots_1d: Array | None = None,
    nnz: int = 0,
):
    n_total = B * C * N
    block = 128
    slots_arg = jnp.zeros((1,), dtype=jnp.int32) if slots_1d is None else slots_1d

    def kernel(*k_args):
        m_ref, q_ref, s_ref, vm_ref, k_ref, sl_ref = k_args[:6]
        out_refs = k_args[6:]
        bc = mgpu_program_id(0)
        nb = mgpu_program_id(1)
        b_idx = bc // jnp.int32(C)
        n = nb * jnp.int32(block) + mgpu_arange(block, jnp.int32)
        in_b = n < jnp.int32(N)
        idx = bc * jnp.int32(N) + n
        bn = b_idx * jnp.int32(N) + n

        vb = bc * jnp.int32(16)
        R00, R01, R02, t0 = vm_ref[vb], vm_ref[vb + 1], vm_ref[vb + 2], vm_ref[vb + 3]
        R10, R11, R12, t1 = vm_ref[vb + 4], vm_ref[vb + 5], vm_ref[vb + 6], vm_ref[vb + 7]
        R20, R21, R22, t2 = vm_ref[vb + 8], vm_ref[vb + 9], vm_ref[vb + 10], vm_ref[vb + 11]

        mx = mgpu_load(m_ref, bn * jnp.int32(3), mask=in_b, other=jnp.float32(0.0))
        my = mgpu_load(m_ref, bn * jnp.int32(3) + jnp.int32(1), mask=in_b, other=jnp.float32(0.0))
        mz = mgpu_load(m_ref, bn * jnp.int32(3) + jnp.int32(2), mask=in_b, other=jnp.float32(0.0))
        mc0 = R00 * mx + R01 * my + R02 * mz + t0
        mc1 = R10 * mx + R11 * my + R12 * mz + t1
        mc2 = R20 * mx + R21 * my + R22 * mz + t2
        in_z = in_b & (mc2 > jnp.float32(near_plane)) & (mc2 < jnp.float32(far_plane))

        qw = mgpu_load(q_ref, bn * jnp.int32(4), mask=in_z, other=jnp.float32(1.0))
        qx = mgpu_load(q_ref, bn * jnp.int32(4) + jnp.int32(1), mask=in_z, other=jnp.float32(0.0))
        qy = mgpu_load(q_ref, bn * jnp.int32(4) + jnp.int32(2), mask=in_z, other=jnp.float32(0.0))
        qz = mgpu_load(q_ref, bn * jnp.int32(4) + jnp.int32(3), mask=in_z, other=jnp.float32(0.0))
        _, _, _, _, _, r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_rot_vec(
            qw, qx, qy, qz
        )
        sx = mgpu_load(s_ref, bn * jnp.int32(3), mask=in_z, other=jnp.float32(0.0))
        sy = mgpu_load(s_ref, bn * jnp.int32(3) + jnp.int32(1), mask=in_z, other=jnp.float32(0.0))

        w00, w01, w02 = r00 * sx, r01 * sy, r02
        w10, w11, w12 = r10 * sx, r11 * sy, r12
        w20, w21, w22 = r20 * sx, r21 * sy, r22

        u0 = R00 * w00 + R01 * w10 + R02 * w20
        u1 = R10 * w00 + R11 * w10 + R12 * w20
        u2 = R20 * w00 + R21 * w10 + R22 * w20
        v0 = R00 * w01 + R01 * w11 + R02 * w21
        v1 = R10 * w01 + R11 * w11 + R12 * w21
        v2 = R20 * w01 + R21 * w11 + R22 * w21
        n0 = R00 * w02 + R01 * w12 + R02 * w22
        n1 = R10 * w02 + R11 * w12 + R12 * w22
        n2 = R20 * w02 + R21 * w12 + R22 * w22

        dot_view = jnp.float32(-1.0) * (n0 * mc0 + n1 * mc1 + n2 * mc2)
        sgn = jnp.where(dot_view <= jnp.float32(0.0), jnp.float32(-1.0), jnp.float32(1.0))
        nor0, nor1, nor2 = sgn * n0, sgn * n1, sgn * n2

        kb = bc * jnp.int32(9)
        k00, k01, k02 = k_ref[kb], k_ref[kb + 1], k_ref[kb + 2]
        k10, k11, k12 = k_ref[kb + 3], k_ref[kb + 4], k_ref[kb + 5]
        k20, k21, k22 = k_ref[kb + 6], k_ref[kb + 7], k_ref[kb + 8]

        M00 = k00 * u0 + k01 * u1 + k02 * u2
        M01 = k00 * v0 + k01 * v1 + k02 * v2
        M02 = k00 * mc0 + k01 * mc1 + k02 * mc2
        M10 = k10 * u0 + k11 * u1 + k12 * u2
        M11 = k10 * v0 + k11 * v1 + k12 * v2
        M12 = k10 * mc0 + k11 * mc1 + k12 * mc2
        M20 = k20 * u0 + k21 * u1 + k22 * u2
        M21 = k20 * v0 + k21 * v1 + k22 * v2
        M22 = k20 * mc0 + k21 * mc1 + k22 * mc2

        d = M20 * M20 + M21 * M21 - M22 * M22
        d_ok = jnp.abs(d) > jnp.float32(1e-12)
        inv_d = jnp.where(
            d_ok, jnp.float32(1.0) / jnp.where(d_ok, d, jnp.float32(1.0)), jnp.float32(0.0)
        )
        f0 = inv_d
        f1 = inv_d
        f2 = jnp.float32(-1.0) * inv_d
        mean_x = f0 * M00 * M20 + f1 * M01 * M21 + f2 * M02 * M22
        mean_y = f0 * M10 * M20 + f1 * M11 * M21 + f2 * M12 * M22
        hx = mean_x * mean_x - (f0 * M00 * M00 + f1 * M01 * M01 + f2 * M02 * M02)
        hy = mean_y * mean_y - (f0 * M10 * M10 + f1 * M11 * M11 + f2 * M12 * M12)
        rxf = mgpu_ceil(jnp.float32(GAUSSIAN_EXTEND) * jnp.sqrt(jnp.maximum(jnp.float32(1e-4), hx)))
        ryf = mgpu_ceil(jnp.float32(GAUSSIAN_EXTEND) * jnp.sqrt(jnp.maximum(jnp.float32(1e-4), hy)))

        valid = (
            in_z
            & d_ok
            & ((rxf > jnp.float32(radius_clip)) | (ryf > jnp.float32(radius_clip)))
            & (mean_x + rxf > jnp.float32(0.0))
            & (mean_x - rxf < jnp.float32(width))
            & (mean_y + ryf > jnp.float32(0.0))
            & (mean_y - ryf < jnp.float32(height))
        )

        z0 = jnp.float32(0.0)
        ms = (M00, M01, M02, M10, M11, M12, M20, M21, M22)
        if packed_mode == 1:
            mgpu_store(
                out_refs[0],
                idx,
                jnp.where(valid, jnp.int32(1), jnp.int32(0)).astype(jnp.int8),
                mask=in_b,
            )
        elif packed_mode == 2:
            o_bids, o_cids, o_gids, o_rad, o_m2d, o_dep, o_rt, o_nor = out_refs
            slot = mgpu_load(sl_ref, idx, mask=valid, other=jnp.int32(1)) - jnp.int32(1)
            c_idx_v = bc - b_idx * jnp.int32(C)
            b_vec = jnp.broadcast_to(b_idx, (block,))
            c_vec = jnp.broadcast_to(c_idx_v, (block,))
            mgpu_store(o_bids, slot, b_vec, mask=valid)
            mgpu_store(o_cids, slot, c_vec, mask=valid)
            mgpu_store(o_gids, slot, n, mask=valid)
            mgpu_store(o_rad, slot * jnp.int32(2), rxf.astype(jnp.int32), mask=valid)
            mgpu_store(o_rad, slot * jnp.int32(2) + jnp.int32(1), ryf.astype(jnp.int32), mask=valid)
            mgpu_store(o_m2d, slot * jnp.int32(2), mean_x, mask=valid)
            mgpu_store(o_m2d, slot * jnp.int32(2) + jnp.int32(1), mean_y, mask=valid)
            mgpu_store(o_dep, slot, mc2, mask=valid)
            for j in range(9):
                mgpu_store(o_rt, slot * jnp.int32(9) + jnp.int32(j), ms[j], mask=valid)
            mgpu_store(o_nor, slot * jnp.int32(3), nor0, mask=valid)
            mgpu_store(o_nor, slot * jnp.int32(3) + jnp.int32(1), nor1, mask=valid)
            mgpu_store(o_nor, slot * jnp.int32(3) + jnp.int32(2), nor2, mask=valid)
        else:
            o_rad, o_m2d, o_dep, o_rt, o_nor = out_refs
            mgpu_store(
                o_rad,
                idx * jnp.int32(2),
                jnp.where(valid, rxf.astype(jnp.int32), jnp.int32(0)),
                mask=in_b,
            )
            mgpu_store(
                o_rad,
                idx * jnp.int32(2) + jnp.int32(1),
                jnp.where(valid, ryf.astype(jnp.int32), jnp.int32(0)),
                mask=in_b,
            )
            mgpu_store(o_m2d, idx * jnp.int32(2), jnp.where(valid, mean_x, z0), mask=in_b)
            mgpu_store(
                o_m2d, idx * jnp.int32(2) + jnp.int32(1), jnp.where(valid, mean_y, z0), mask=in_b
            )
            mgpu_store(o_dep, idx, jnp.where(valid, mc2, z0), mask=in_b)
            for j in range(9):
                mgpu_store(
                    o_rt, idx * jnp.int32(9) + jnp.int32(j), jnp.where(valid, ms[j], z0), mask=in_b
                )
            mgpu_store(o_nor, idx * jnp.int32(3), jnp.where(valid, nor0, z0), mask=in_b)
            mgpu_store(
                o_nor, idx * jnp.int32(3) + jnp.int32(1), jnp.where(valid, nor1, z0), mask=in_b
            )
            mgpu_store(
                o_nor, idx * jnp.int32(3) + jnp.int32(2), jnp.where(valid, nor2, z0), mask=in_b
            )

    if packed_mode == 1:
        out_shape: Any = jax.ShapeDtypeStruct((n_total,), jnp.int8)
    elif packed_mode == 2:
        out_shape = (
            jax.ShapeDtypeStruct((nnz,), jnp.int32),
            jax.ShapeDtypeStruct((nnz,), jnp.int32),
            jax.ShapeDtypeStruct((nnz,), jnp.int32),
            jax.ShapeDtypeStruct((nnz * 2,), jnp.int32),
            jax.ShapeDtypeStruct((nnz * 2,), jnp.float32),
            jax.ShapeDtypeStruct((nnz,), jnp.float32),
            jax.ShapeDtypeStruct((nnz * 9,), jnp.float32),
            jax.ShapeDtypeStruct((nnz * 3,), jnp.float32),
        )
    else:
        out_shape = (
            jax.ShapeDtypeStruct((n_total * 2,), jnp.int32),
            jax.ShapeDtypeStruct((n_total * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_total,), jnp.float32),
            jax.ShapeDtypeStruct((n_total * 9,), jnp.float32),
            jax.ShapeDtypeStruct((n_total * 3,), jnp.float32),
        )

    return mgpu_call(
        kernel,
        out_shape=out_shape,
        grid=(B * C, pl.cdiv(N, block)),
        compiler_params=_NO_REDUCE,
    )(m_f, q_f, s_f, vm_f, k_f, slots_arg)


def _proj_2dgs_bwd_pallas(
    m_f: Array,
    q_f: Array,
    s_f: Array,
    vm_f: Array,
    k_f: Array,
    rad_f: Array,
    rt_f: Array,
    m2d_f: Array,
    v_m2d_f: Array,
    v_dep_f: Array,
    v_rt_f: Array,
    v_nor_f: Array,
    *,
    B: int,
    C: int,
    N: int,
    compute_cam_grad: bool = True,
    packed_ids: tuple[Array, Array, Array] | None = None,
    nnz: int = 0,
):
    bn_count = max(B * N, 1)
    bc_count = max(B * C, 1)
    is_packed = packed_ids is not None
    single_cam = (C == 1) and (not is_packed)
    use_smem_cam = compute_cam_grad and (not is_packed)
    block = 128

    out_specs: list[tuple[str, int]] = [
        ("gm", bn_count * 3),
        ("gq", bn_count * 4),
        ("gs", bn_count * 3),
    ]
    if compute_cam_grad:
        out_specs.append(("gvm", bc_count * 16))
    d_i32 = jnp.zeros((1,), dtype=jnp.int32)
    b_ids_a, c_ids_a, g_ids_a = packed_ids if packed_ids is not None else (d_i32, d_i32, d_i32)
    ro_args = (
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        rad_f,
        rt_f,
        m2d_f,
        v_m2d_f,
        v_dep_f,
        v_rt_f,
        v_nor_f,
        b_ids_a,
        c_ids_a,
        g_ids_a,
    )
    n_ro = len(ro_args)
    n_out = len(out_specs)
    zero_out_indices = [
        i for i, (name, _) in enumerate(out_specs) if (name == "gvm" or not single_cam)
    ]
    zero_bufs = (
        mgpu_zero_buffers([out_specs[i][1] for i in zero_out_indices]) if zero_out_indices else ()
    )
    n_zb = len(zero_bufs)
    aliases = (
        {n_ro + k: out_i for k, out_i in enumerate(zero_out_indices)} if zero_out_indices else None
    )

    def kernel(*k_args):
        (
            m_ref,
            q_ref,
            s_ref,
            vm_ref,
            k_ref,
            rad_ref,
            rt_ref,
            m2d_ref,
            vm2d_r,
            vdep_r,
            vrt_r,
            vnor_r,
            bids_r,
            cids_r,
            gids_r,
        ) = k_args[:n_ro]
        out_refs = k_args[n_ro + n_zb : n_ro + n_zb + n_out]
        s_cam_ref = k_args[n_ro + n_zb + n_out] if use_smem_cam else None
        g_refs = {name: ref for (name, _), ref in zip(out_specs, out_refs, strict=True)}
        gm_ref = g_refs["gm"]
        gq_ref = g_refs["gq"]
        gs_ref = g_refs["gs"]
        gvm_ref = g_refs.get("gvm")
        if is_packed:
            nb = mgpu_program_id(1)
            idx = nb * jnp.int32(block) + mgpu_arange(block, jnp.int32)
            in_b = idx < jnp.int32(nnz)
            b_idx = mgpu_load(bids_r, idx, mask=in_b, other=jnp.int32(0))
            c_idx = mgpu_load(cids_r, idx, mask=in_b, other=jnp.int32(0))
            n = mgpu_load(gids_r, idx, mask=in_b, other=jnp.int32(0))
            bc = b_idx * jnp.int32(C) + c_idx
            bn = b_idx * jnp.int32(N) + n
        else:
            bc = mgpu_program_id(0)
            nb = mgpu_program_id(1)
            b_idx = bc // jnp.int32(C)
            n = nb * jnp.int32(block) + mgpu_arange(block, jnp.int32)
            in_b = n < jnp.int32(N)
            idx = bc * jnp.int32(N) + n
            bn = b_idx * jnp.int32(N) + n

        rx = mgpu_load(rad_ref, idx * jnp.int32(2), mask=in_b, other=jnp.int32(0))
        ry = mgpu_load(rad_ref, idx * jnp.int32(2) + jnp.int32(1), mask=in_b, other=jnp.int32(0))
        act = in_b & (rx > 0) & (ry > 0)

        vb = bc * jnp.int32(16)
        if is_packed:
            R00 = mgpu_load(vm_ref, vb, mask=act, other=jnp.float32(0.0))
            R01 = mgpu_load(vm_ref, vb + jnp.int32(1), mask=act, other=jnp.float32(0.0))
            R02 = mgpu_load(vm_ref, vb + jnp.int32(2), mask=act, other=jnp.float32(0.0))
            t0 = mgpu_load(vm_ref, vb + jnp.int32(3), mask=act, other=jnp.float32(0.0))
            R10 = mgpu_load(vm_ref, vb + jnp.int32(4), mask=act, other=jnp.float32(0.0))
            R11 = mgpu_load(vm_ref, vb + jnp.int32(5), mask=act, other=jnp.float32(0.0))
            R12 = mgpu_load(vm_ref, vb + jnp.int32(6), mask=act, other=jnp.float32(0.0))
            t1 = mgpu_load(vm_ref, vb + jnp.int32(7), mask=act, other=jnp.float32(0.0))
            R20 = mgpu_load(vm_ref, vb + jnp.int32(8), mask=act, other=jnp.float32(0.0))
            R21 = mgpu_load(vm_ref, vb + jnp.int32(9), mask=act, other=jnp.float32(0.0))
            R22 = mgpu_load(vm_ref, vb + jnp.int32(10), mask=act, other=jnp.float32(0.0))
            t2 = mgpu_load(vm_ref, vb + jnp.int32(11), mask=act, other=jnp.float32(0.0))
        else:
            R00, R01, R02, t0 = vm_ref[vb], vm_ref[vb + 1], vm_ref[vb + 2], vm_ref[vb + 3]
            R10, R11, R12, t1 = vm_ref[vb + 4], vm_ref[vb + 5], vm_ref[vb + 6], vm_ref[vb + 7]
            R20, R21, R22, t2 = vm_ref[vb + 8], vm_ref[vb + 9], vm_ref[vb + 10], vm_ref[vb + 11]

        mx = mgpu_load(m_ref, bn * jnp.int32(3), mask=act, other=jnp.float32(0.0))
        my = mgpu_load(m_ref, bn * jnp.int32(3) + jnp.int32(1), mask=act, other=jnp.float32(0.0))
        mz = mgpu_load(m_ref, bn * jnp.int32(3) + jnp.int32(2), mask=act, other=jnp.float32(0.0))
        mc0 = R00 * mx + R01 * my + R02 * mz + t0
        mc1 = R10 * mx + R11 * my + R12 * mz + t1
        mc2 = R20 * mx + R21 * my + R22 * mz + t2

        qw = mgpu_load(q_ref, bn * jnp.int32(4), mask=act, other=jnp.float32(1.0))
        qx = mgpu_load(q_ref, bn * jnp.int32(4) + jnp.int32(1), mask=act, other=jnp.float32(0.0))
        qy = mgpu_load(q_ref, bn * jnp.int32(4) + jnp.int32(2), mask=act, other=jnp.float32(0.0))
        qz = mgpu_load(q_ref, bn * jnp.int32(4) + jnp.int32(3), mask=act, other=jnp.float32(0.0))
        q_inv, w, x, y, z, rq00, rq01, rq02, rq10, rq11, rq12, rq20, rq21, rq22 = _quat_to_rot_vec(
            qw, qx, qy, qz
        )
        sx = mgpu_load(s_ref, bn * jnp.int32(3), mask=act, other=jnp.float32(0.0))
        sy = mgpu_load(s_ref, bn * jnp.int32(3) + jnp.int32(1), mask=act, other=jnp.float32(0.0))

        w00, w01, w02 = rq00 * sx, rq01 * sy, rq02
        w10, w11, w12 = rq10 * sx, rq11 * sy, rq12
        w20, w21, w22 = rq20 * sx, rq21 * sy, rq22
        n0 = R00 * w02 + R01 * w12 + R02 * w22
        n1 = R10 * w02 + R11 * w12 + R12 * w22
        n2 = R20 * w02 + R21 * w12 + R22 * w22
        dot_view = jnp.float32(-1.0) * (n0 * mc0 + n1 * mc1 + n2 * mc2)
        sgn = jnp.where(dot_view <= jnp.float32(0.0), jnp.float32(-1.0), jnp.float32(1.0))

        rb = idx * jnp.int32(9)
        M00 = mgpu_load(rt_ref, rb, mask=act, other=jnp.float32(0.0))
        M01 = mgpu_load(rt_ref, rb + jnp.int32(1), mask=act, other=jnp.float32(0.0))
        M02 = mgpu_load(rt_ref, rb + jnp.int32(2), mask=act, other=jnp.float32(0.0))
        M10 = mgpu_load(rt_ref, rb + jnp.int32(3), mask=act, other=jnp.float32(0.0))
        M11 = mgpu_load(rt_ref, rb + jnp.int32(4), mask=act, other=jnp.float32(0.0))
        M12 = mgpu_load(rt_ref, rb + jnp.int32(5), mask=act, other=jnp.float32(0.0))
        M20 = mgpu_load(rt_ref, rb + jnp.int32(6), mask=act, other=jnp.float32(0.0))
        M21 = mgpu_load(rt_ref, rb + jnp.int32(7), mask=act, other=jnp.float32(0.0))
        M22 = mgpu_load(rt_ref, rb + jnp.int32(8), mask=act, other=jnp.float32(0.0))

        vM00 = mgpu_load(vrt_r, rb, mask=act, other=jnp.float32(0.0))
        vM01 = mgpu_load(vrt_r, rb + jnp.int32(1), mask=act, other=jnp.float32(0.0))
        vM02 = mgpu_load(vrt_r, rb + jnp.int32(2), mask=act, other=jnp.float32(0.0))
        vM10 = mgpu_load(vrt_r, rb + jnp.int32(3), mask=act, other=jnp.float32(0.0))
        vM11 = mgpu_load(vrt_r, rb + jnp.int32(4), mask=act, other=jnp.float32(0.0))
        vM12 = mgpu_load(vrt_r, rb + jnp.int32(5), mask=act, other=jnp.float32(0.0))
        vM20 = mgpu_load(vrt_r, rb + jnp.int32(6), mask=act, other=jnp.float32(0.0))
        vM21 = mgpu_load(vrt_r, rb + jnp.int32(7), mask=act, other=jnp.float32(0.0))
        vM22 = mgpu_load(vrt_r, rb + jnp.int32(8), mask=act, other=jnp.float32(0.0))

        vmx = mgpu_load(vm2d_r, idx * jnp.int32(2), mask=act, other=jnp.float32(0.0))
        vmy = mgpu_load(vm2d_r, idx * jnp.int32(2) + jnp.int32(1), mask=act, other=jnp.float32(0.0))
        mean_x = mgpu_load(m2d_ref, idx * jnp.int32(2), mask=act, other=jnp.float32(0.0))
        mean_y = mgpu_load(
            m2d_ref, idx * jnp.int32(2) + jnp.int32(1), mask=act, other=jnp.float32(0.0)
        )
        d = M20 * M20 + M21 * M21 - M22 * M22
        d_ok = jnp.abs(d) > jnp.float32(1e-12)
        inv_d = jnp.where(
            d_ok, jnp.float32(1.0) / jnp.where(d_ok, d, jnp.float32(1.0)), jnp.float32(0.0)
        )
        f0 = inv_d
        f1 = inv_d
        f2 = jnp.float32(-1.0) * inv_d
        vM00 = vM00 + vmx * f0 * M20
        vM01 = vM01 + vmx * f1 * M21
        vM02 = vM02 + vmx * f2 * M22
        vM10 = vM10 + vmy * f0 * M20
        vM11 = vM11 + vmy * f1 * M21
        vM12 = vM12 + vmy * f2 * M22
        vM20 = vM20 + f0 * (
            vmx * (M00 - jnp.float32(2.0) * mean_x * M20)
            + vmy * (M10 - jnp.float32(2.0) * mean_y * M20)
        )
        vM21 = vM21 + f1 * (
            vmx * (M01 - jnp.float32(2.0) * mean_x * M21)
            + vmy * (M11 - jnp.float32(2.0) * mean_y * M21)
        )
        vM22 = vM22 + f2 * (
            vmx * (M02 - jnp.float32(2.0) * mean_x * M22)
            + vmy * (M12 - jnp.float32(2.0) * mean_y * M22)
        )

        kb = bc * jnp.int32(9)
        if is_packed:
            k00 = mgpu_load(k_ref, kb, mask=act, other=jnp.float32(0.0))
            k01 = mgpu_load(k_ref, kb + jnp.int32(1), mask=act, other=jnp.float32(0.0))
            k02 = mgpu_load(k_ref, kb + jnp.int32(2), mask=act, other=jnp.float32(0.0))
            k10 = mgpu_load(k_ref, kb + jnp.int32(3), mask=act, other=jnp.float32(0.0))
            k11 = mgpu_load(k_ref, kb + jnp.int32(4), mask=act, other=jnp.float32(0.0))
            k12 = mgpu_load(k_ref, kb + jnp.int32(5), mask=act, other=jnp.float32(0.0))
            k20 = mgpu_load(k_ref, kb + jnp.int32(6), mask=act, other=jnp.float32(0.0))
            k21 = mgpu_load(k_ref, kb + jnp.int32(7), mask=act, other=jnp.float32(0.0))
            k22 = mgpu_load(k_ref, kb + jnp.int32(8), mask=act, other=jnp.float32(0.0))
        else:
            k00, k01, k02 = k_ref[kb], k_ref[kb + 1], k_ref[kb + 2]
            k10, k11, k12 = k_ref[kb + 3], k_ref[kb + 4], k_ref[kb + 5]
            k20, k21, k22 = k_ref[kb + 6], k_ref[kb + 7], k_ref[kb + 8]

        vu0 = k00 * vM00 + k10 * vM10 + k20 * vM20
        vu1 = k01 * vM00 + k11 * vM10 + k21 * vM20
        vu2 = k02 * vM00 + k12 * vM10 + k22 * vM20
        vv0 = k00 * vM01 + k10 * vM11 + k20 * vM21
        vv1 = k01 * vM01 + k11 * vM11 + k21 * vM21
        vv2 = k02 * vM01 + k12 * vM11 + k22 * vM21
        vmc0 = k00 * vM02 + k10 * vM12 + k20 * vM22
        vmc1 = k01 * vM02 + k11 * vM12 + k21 * vM22
        vmc2 = (
            k02 * vM02
            + k12 * vM12
            + k22 * vM22
            + mgpu_load(vdep_r, idx, mask=act, other=jnp.float32(0.0))
        )

        vn0 = sgn * mgpu_load(vnor_r, idx * jnp.int32(3), mask=act, other=jnp.float32(0.0))
        vn1 = sgn * mgpu_load(
            vnor_r, idx * jnp.int32(3) + jnp.int32(1), mask=act, other=jnp.float32(0.0)
        )
        vn2 = sgn * mgpu_load(
            vnor_r, idx * jnp.int32(3) + jnp.int32(2), mask=act, other=jnp.float32(0.0)
        )

        z0 = jnp.float32(0.0)
        gmx = jnp.where(act, R00 * vmc0 + R10 * vmc1 + R20 * vmc2, z0)
        gmy = jnp.where(act, R01 * vmc0 + R11 * vmc1 + R21 * vmc2, z0)
        gmz = jnp.where(act, R02 * vmc0 + R12 * vmc1 + R22 * vmc2, z0)

        if compute_cam_grad:
            vr_list = (
                vmc0 * mx + vu0 * w00 + vv0 * w01 + vn0 * w02,
                vmc0 * my + vu0 * w10 + vv0 * w11 + vn0 * w12,
                vmc0 * mz + vu0 * w20 + vv0 * w21 + vn0 * w22,
                vmc0,
                vmc1 * mx + vu1 * w00 + vv1 * w01 + vn1 * w02,
                vmc1 * my + vu1 * w10 + vv1 * w11 + vn1 * w12,
                vmc1 * mz + vu1 * w20 + vv1 * w21 + vn1 * w22,
                vmc1,
                vmc2 * mx + vu2 * w00 + vv2 * w01 + vn2 * w02,
                vmc2 * my + vu2 * w10 + vv2 * w11 + vn2 * w12,
                vmc2 * mz + vu2 * w20 + vv2 * w21 + vn2 * w22,
                vmc2,
            )
            if is_packed:
                for ki in range(12):
                    mgpu_atomic_add(gvm_ref, vb + jnp.int32(ki), vr_list[ki], mask=act)
            else:
                _mgpu_reduce_add_cam12(gvm_ref, vb, act, vr_list, s_cam_ref)

        vw00 = R00 * vu0 + R10 * vu1 + R20 * vu2
        vw10 = R01 * vu0 + R11 * vu1 + R21 * vu2
        vw20 = R02 * vu0 + R12 * vu1 + R22 * vu2
        vw01 = R00 * vv0 + R10 * vv1 + R20 * vv2
        vw11 = R01 * vv0 + R11 * vv1 + R21 * vv2
        vw21 = R02 * vv0 + R12 * vv1 + R22 * vv2
        vw02 = R00 * vn0 + R10 * vn1 + R20 * vn2
        vw12 = R01 * vn0 + R11 * vn1 + R21 * vn2
        vw22 = R02 * vn0 + R12 * vn1 + R22 * vn2

        gsx = jnp.where(act, vw00 * rq00 + vw10 * rq10 + vw20 * rq20, z0)
        gsy = jnp.where(act, vw01 * rq01 + vw11 * rq11 + vw21 * rq21, z0)
        gqw, gqx, gqy, gqz = _rot_grad_to_quat(
            q_inv,
            w,
            x,
            y,
            z,
            vw00 * sx,
            vw01 * sy,
            vw02,
            vw10 * sx,
            vw11 * sy,
            vw12,
            vw20 * sx,
            vw21 * sy,
            vw22,
        )
        gqw = jnp.where(act, gqw, z0)
        gqx = jnp.where(act, gqx, z0)
        gqy = jnp.where(act, gqy, z0)
        gqz = jnp.where(act, gqz, z0)

        if single_cam:
            mgpu_store(gm_ref, bn * jnp.int32(3), gmx, mask=in_b)
            mgpu_store(gm_ref, bn * jnp.int32(3) + jnp.int32(1), gmy, mask=in_b)
            mgpu_store(gm_ref, bn * jnp.int32(3) + jnp.int32(2), gmz, mask=in_b)
            mgpu_store(gq_ref, bn * jnp.int32(4), gqw, mask=in_b)
            mgpu_store(gq_ref, bn * jnp.int32(4) + jnp.int32(1), gqx, mask=in_b)
            mgpu_store(gq_ref, bn * jnp.int32(4) + jnp.int32(2), gqy, mask=in_b)
            mgpu_store(gq_ref, bn * jnp.int32(4) + jnp.int32(3), gqz, mask=in_b)
            mgpu_store(gs_ref, bn * jnp.int32(3), gsx, mask=in_b)
            mgpu_store(gs_ref, bn * jnp.int32(3) + jnp.int32(1), gsy, mask=in_b)
            mgpu_store(
                gs_ref, bn * jnp.int32(3) + jnp.int32(2), mgpu_zeros(block, jnp.float32), mask=in_b
            )
        else:
            mgpu_atomic_add(gm_ref, bn * jnp.int32(3), gmx, mask=act)
            mgpu_atomic_add(gm_ref, bn * jnp.int32(3) + jnp.int32(1), gmy, mask=act)
            mgpu_atomic_add(gm_ref, bn * jnp.int32(3) + jnp.int32(2), gmz, mask=act)
            mgpu_atomic_add(gq_ref, bn * jnp.int32(4), gqw, mask=act)
            mgpu_atomic_add(gq_ref, bn * jnp.int32(4) + jnp.int32(1), gqx, mask=act)
            mgpu_atomic_add(gq_ref, bn * jnp.int32(4) + jnp.int32(2), gqy, mask=act)
            mgpu_atomic_add(gq_ref, bn * jnp.int32(4) + jnp.int32(3), gqz, mask=act)
            mgpu_atomic_add(gs_ref, bn * jnp.int32(3), gsx, mask=act)
            mgpu_atomic_add(gs_ref, bn * jnp.int32(3) + jnp.int32(1), gsy, mask=act)

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for _, sz in out_specs),
        grid=(1, pl.cdiv(nnz, block)) if is_packed else (B * C, pl.cdiv(N, block)),
        input_output_aliases=aliases,
        scratch_types=(plgpu.SMEM((4 * 12,), jnp.float32),) if use_smem_cam else (),
        uninit_outputs=True,
        compiler_params=_NO_REDUCE,
    )(*ro_args, *zero_bufs)
    res_t = tuple(res) if isinstance(res, (tuple, list)) else (res,)
    out_vals = {name: arr for (name, _), arr in zip(out_specs, res_t, strict=True)}
    return (
        out_vals["gm"],
        out_vals["gq"],
        out_vals["gs"],
        out_vals.get("gvm", jnp.zeros((1,), dtype=jnp.float32)),
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=(5, 6, 7, 8, 9, 10, 11, 12, 13))
def _proj_2dgs_pallas_op(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    B: int,
    C: int,
    N: int,
    width: int,
    height: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    compute_cam_grad: bool,
):
    del compute_cam_grad
    return _proj_2dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
    )


def _proj_2dgs_pallas_fwd(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    B,
    C,
    N,
    width,
    height,
    near_plane,
    far_plane,
    radius_clip,
    compute_cam_grad,
):
    del compute_cam_grad
    rad, m2d, dep, rt, nor = _proj_2dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
    )
    return (rad, m2d, dep, rt, nor), (m_f, q_f, s_f, vm_f, k_f, rad, rt, m2d)


def _proj_2dgs_pallas_bwd(
    B,
    C,
    N,
    width,
    height,
    near_plane,
    far_plane,
    radius_clip,
    compute_cam_grad,
    res,
    cotangents,
):
    del width, height, near_plane, far_plane, radius_clip
    m_f, q_f, s_f, vm_f, k_f, rad, rt, m2d = res
    _, v_m2d, v_dep, v_rt, v_nor = cotangents
    gm, gq, gs, gvm = _proj_2dgs_bwd_pallas(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        rad,
        rt,
        m2d,
        v_m2d.astype(jnp.float32).reshape(-1),
        v_dep.astype(jnp.float32).reshape(-1),
        v_rt.astype(jnp.float32).reshape(-1),
        v_nor.astype(jnp.float32).reshape(-1),
        B=B,
        C=C,
        N=N,
        compute_cam_grad=compute_cam_grad,
    )
    return (
        gm,
        gq,
        gs,
        gvm if compute_cam_grad else jnp.broadcast_to(jnp.float32(0.0), vm_f.shape),
        jnp.broadcast_to(jnp.float32(0.0), k_f.shape),
    )


_proj_2dgs_pallas_op.defvjp(_proj_2dgs_pallas_fwd, _proj_2dgs_pallas_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(6, 7, 8, 9, 10, 11, 12, 13, 14, 15))
def _proj_2dgs_packed_pallas_op(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    slots,
    B: int,
    C: int,
    N: int,
    nnz: int,
    width: int,
    height: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    compute_cam_grad: bool,
):
    del compute_cam_grad
    return _proj_2dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        packed_mode=2,
        slots_1d=slots,
        nnz=nnz,
    )


def _proj_2dgs_packed_pallas_fwd(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    slots,
    B,
    C,
    N,
    nnz,
    width,
    height,
    near_plane,
    far_plane,
    radius_clip,
    compute_cam_grad,
):
    del compute_cam_grad
    out = _proj_2dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        packed_mode=2,
        slots_1d=slots,
        nnz=nnz,
    )
    b_ids, c_ids, g_ids, rad, m2d, _dep, rt, _nor = out
    return out, (m_f, q_f, s_f, vm_f, k_f, b_ids, c_ids, g_ids, rad, rt, m2d)


def _proj_2dgs_packed_pallas_bwd(
    B,
    C,
    N,
    nnz,
    width,
    height,
    near_plane,
    far_plane,
    radius_clip,
    compute_cam_grad,
    res,
    cotangents,
):
    del width, height, near_plane, far_plane, radius_clip
    m_f, q_f, s_f, vm_f, k_f, b_ids, c_ids, g_ids, rad, rt, m2d = res
    _, _, _, _, v_m2d, v_dep, v_rt, v_nor = cotangents
    gm, gq, gs, gvm = _proj_2dgs_bwd_pallas(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        rad,
        rt,
        m2d,
        v_m2d.astype(jnp.float32).reshape(-1),
        v_dep.astype(jnp.float32).reshape(-1),
        v_rt.astype(jnp.float32).reshape(-1),
        v_nor.astype(jnp.float32).reshape(-1),
        B=B,
        C=C,
        N=N,
        compute_cam_grad=compute_cam_grad,
        packed_ids=(b_ids, c_ids, g_ids),
        nnz=nnz,
    )
    return (
        gm,
        gq,
        gs,
        gvm if compute_cam_grad else jnp.broadcast_to(jnp.float32(0.0), vm_f.shape),
        jnp.broadcast_to(jnp.float32(0.0), k_f.shape),
        None,
    )


_proj_2dgs_packed_pallas_op.defvjp(_proj_2dgs_packed_pallas_fwd, _proj_2dgs_packed_pallas_bwd)


def fully_fused_projection_2dgs_pallas(
    means: Array,
    quats: Array,
    scales: Array,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    compute_cam_grad: bool = True,
    packed: bool = False,
):
    """Pallas Mosaic GPU fused 2DGS projection (dense & packed) matching fully_fused_projection_2dgs_cute."""
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    out_prefix = (*batch_shape, C, N)
    if B * C * N == 0:
        if packed:
            return (
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((B * C + 1,), dtype=jnp.int32),
                jnp.zeros((0, 2), dtype=jnp.int32),
                jnp.zeros((0, 2), dtype=jnp.float32),
                jnp.zeros((0,), dtype=jnp.float32),
                jnp.zeros((0, 3, 3), dtype=jnp.float32),
                jnp.zeros((0, 3), dtype=jnp.float32),
            )
        return (
            jnp.zeros((*out_prefix, 2), dtype=jnp.int32),
            jnp.zeros((*out_prefix, 2), dtype=jnp.float32),
            jnp.zeros(out_prefix, dtype=jnp.float32),
            jnp.zeros((*out_prefix, 3, 3), dtype=jnp.float32),
            jnp.zeros((*out_prefix, 3), dtype=jnp.float32),
        )

    m_f = means.astype(jnp.float32).reshape(-1)
    q_f = quats.astype(jnp.float32).reshape(-1)
    s_f = scales.astype(jnp.float32).reshape(-1)
    vm_f = viewmats.astype(jnp.float32).reshape(-1)
    k_f = Ks.astype(jnp.float32).reshape(-1)

    if packed:
        vis_u8 = _proj_2dgs_fwd_pallas(
            jax.lax.stop_gradient(m_f),
            jax.lax.stop_gradient(q_f),
            jax.lax.stop_gradient(s_f),
            jax.lax.stop_gradient(vm_f),
            k_f,
            B=B,
            C=C,
            N=N,
            width=int(width),
            height=int(height),
            near_plane=float(near_plane),
            far_plane=float(far_plane),
            radius_clip=float(radius_clip),
            packed_mode=1,
        )
        slots = jnp.cumsum(vis_u8.astype(jnp.int32), dtype=jnp.int32)
        indptr = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), slots[N - 1 :: N]])
        if isinstance(slots, jax.core.Tracer):
            raise ValueError(
                "fully_fused_projection_2dgs(..., packed=True) has data-dependent output length "
                "and cannot be traced under jax.jit/vmap; pass packed=False inside @jax.jit."
            )
        nnz = int(slots[-1])
        if nnz == 0:
            return (
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                indptr,
                jnp.zeros((0, 2), dtype=jnp.int32),
                jnp.zeros((0, 2), dtype=jnp.float32),
                jnp.zeros((0,), dtype=jnp.float32),
                jnp.zeros((0, 3, 3), dtype=jnp.float32),
                jnp.zeros((0, 3), dtype=jnp.float32),
            )
        b_ids, c_ids, g_ids, rad, m2d, dep, rt, nor = _proj_2dgs_packed_pallas_op(
            m_f,
            q_f,
            s_f,
            vm_f,
            k_f,
            slots,
            B,
            C,
            N,
            nnz,
            int(width),
            int(height),
            float(near_plane),
            float(far_plane),
            float(radius_clip),
            bool(compute_cam_grad),
        )
        return (
            b_ids,
            c_ids,
            g_ids,
            indptr,
            rad.reshape(nnz, 2),
            m2d.reshape(nnz, 2),
            dep.reshape(nnz),
            rt.reshape(nnz, 3, 3),
            nor.reshape(nnz, 3),
        )

    rad, m2d, dep, rt, nor = _proj_2dgs_pallas_op(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        B,
        C,
        N,
        int(width),
        int(height),
        float(near_plane),
        float(far_plane),
        float(radius_clip),
        bool(compute_cam_grad),
    )
    return (
        rad.reshape(*out_prefix, 2),
        m2d.reshape(*out_prefix, 2),
        dep.reshape(*out_prefix),
        rt.reshape(*out_prefix, 3, 3),
        nor.reshape(*out_prefix, 3),
    )


# ===========================================================================
# 3. Unscented Transform (3DGUT) Pinhole Projection
# ===========================================================================


def fully_fused_projection_ut_pinhole_pallas(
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
    ut_alpha: float = 0.1,
    ut_beta: float = 2.0,
    ut_kappa: float = 0.0,
    margin_factor: float = 0.1,
    require_all_valid: bool = True,
    global_z_order: bool = True,
) -> tuple[Array, Array, Array, Array, Array | None]:
    """Non-differentiable Pallas Mosaic GPU pinhole Unscented Transform projection."""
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
    has_opa = opacities is not None
    op_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_opa
        else jax.lax.stop_gradient(
            jnp.broadcast_to(opacities, (*batch_shape, N)).astype(jnp.float32).reshape(-1)
        )
    )
    block = 128

    def kernel(m_ref, q_ref, s_ref, op_ref, vm_ref, k_ref, o_rad, o_m2d, o_dep, o_con, o_cmp):
        bc = mgpu_program_id(0)
        nb = mgpu_program_id(1)
        b_idx = bc // jnp.int32(C)
        n = nb * jnp.int32(block) + mgpu_arange(block, jnp.int32)
        in_b = n < jnp.int32(N)
        idx = bc * jnp.int32(N) + n
        bn = b_idx * jnp.int32(N) + n

        vb = bc * jnp.int32(16)
        R00, R01, R02, t0 = vm_ref[vb], vm_ref[vb + 1], vm_ref[vb + 2], vm_ref[vb + 3]
        R10, R11, R12, t1 = vm_ref[vb + 4], vm_ref[vb + 5], vm_ref[vb + 6], vm_ref[vb + 7]
        R20, R21, R22, t2 = vm_ref[vb + 8], vm_ref[vb + 9], vm_ref[vb + 10], vm_ref[vb + 11]

        mx = mgpu_load(m_ref, bn * jnp.int32(3), mask=in_b, other=jnp.float32(0.0))
        my = mgpu_load(m_ref, bn * jnp.int32(3) + jnp.int32(1), mask=in_b, other=jnp.float32(0.0))
        mz = mgpu_load(m_ref, bn * jnp.int32(3) + jnp.int32(2), mask=in_b, other=jnp.float32(0.0))
        mc0 = R00 * mx + R01 * my + R02 * mz + t0
        mc1 = R10 * mx + R11 * my + R12 * mz + t1
        mc2 = R20 * mx + R21 * my + R22 * mz + t2
        in_z = in_b & (mc2 >= jnp.float32(near_plane)) & (mc2 <= jnp.float32(far_plane))

        qw = mgpu_load(q_ref, bn * jnp.int32(4), mask=in_z, other=jnp.float32(1.0))
        qx = mgpu_load(q_ref, bn * jnp.int32(4) + jnp.int32(1), mask=in_z, other=jnp.float32(0.0))
        qy = mgpu_load(q_ref, bn * jnp.int32(4) + jnp.int32(2), mask=in_z, other=jnp.float32(0.0))
        qz = mgpu_load(q_ref, bn * jnp.int32(4) + jnp.int32(3), mask=in_z, other=jnp.float32(0.0))
        q2 = qw * qw + qx * qx + qy * qy + qz * qz
        sx = mgpu_load(s_ref, bn * jnp.int32(3), mask=in_z, other=jnp.float32(0.0))
        sy = mgpu_load(s_ref, bn * jnp.int32(3) + jnp.int32(1), mask=in_z, other=jnp.float32(0.0))
        sz = mgpu_load(s_ref, bn * jnp.int32(3) + jnp.int32(2), mask=in_z, other=jnp.float32(0.0))
        eps_f = jnp.float32(1.1920929e-7)
        valid = in_z & (q2 > eps_f) & (sx > eps_f) & (sy > eps_f) & (sz > eps_f)

        depth_out = mc2 if global_z_order else jnp.sqrt(mc0 * mc0 + mc1 * mc1 + mc2 * mc2)
        _, _, _, _, _, r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_rot_vec(
            qw, qx, qy, qz
        )
        s0 = jnp.float32(sqrt_d_lam) * sx
        s1 = jnp.float32(sqrt_d_lam) * sy
        s2 = jnp.float32(sqrt_d_lam) * sz
        d0x, d0y, d0z = (
            (R00 * r00 + R01 * r10 + R02 * r20) * s0,
            (R10 * r00 + R11 * r10 + R12 * r20) * s0,
            (R20 * r00 + R21 * r10 + R22 * r20) * s0,
        )
        d1x, d1y, d1z = (
            (R00 * r01 + R01 * r11 + R02 * r21) * s1,
            (R10 * r01 + R11 * r11 + R12 * r21) * s1,
            (R20 * r01 + R21 * r11 + R22 * r21) * s1,
        )
        d2x, d2y, d2z = (
            (R00 * r02 + R01 * r12 + R02 * r22) * s2,
            (R10 * r02 + R11 * r12 + R12 * r22) * s2,
            (R20 * r02 + R21 * r12 + R22 * r22) * s2,
        )

        kb = bc * jnp.int32(9)
        fx, fy, cx, cy = k_ref[kb], k_ref[kb + 4], k_ref[kb + 2], k_ref[kb + 5]
        x_lo = jnp.float32(-margin_factor * width)
        x_hi = jnp.float32((1.0 + margin_factor) * width)
        y_lo = jnp.float32(-margin_factor * height)
        y_hi = jnp.float32((1.0 + margin_factor) * height)

        pts = (
            (mc0, mc1, mc2),
            (mc0 + d0x, mc1 + d0y, mc2 + d0z),
            (mc0 + d1x, mc1 + d1y, mc2 + d1z),
            (mc0 + d2x, mc1 + d2y, mc2 + d2z),
            (mc0 - d0x, mc1 - d0y, mc2 - d0z),
            (mc0 - d1x, mc1 - d1y, mc2 - d1z),
            (mc0 - d2x, mc1 - d2y, mc2 - d2z),
        )
        pu = []
        pv = []
        n_valid = mgpu_zeros(block, jnp.int32)
        z0 = jnp.float32(0.0)
        for px_c, py_c, pz_c in pts:
            pz_ok = pz_c > z0
            inv_z = jnp.float32(1.0) / jnp.where(pz_ok, pz_c, jnp.float32(1.0))
            u_s = px_c * inv_z * fx + cx
            v_s = py_c * inv_z * fy + cy
            p_ok = pz_ok & (u_s >= x_lo) & (u_s < x_hi) & (v_s >= y_lo) & (v_s < y_hi)
            pu.append(jnp.where(p_ok, u_s, z0))
            pv.append(jnp.where(p_ok, v_s, z0))
            n_valid = n_valid + p_ok.astype(jnp.int32)

        valid = valid & ((n_valid == 7) if require_all_valid else (n_valid > 0))
        mx2 = jnp.float32(w0_m) * pu[0] + jnp.float32(wi) * (
            pu[1] + pu[2] + pu[3] + pu[4] + pu[5] + pu[6]
        )
        my2 = jnp.float32(w0_m) * pv[0] + jnp.float32(wi) * (
            pv[1] + pv[2] + pv[3] + pv[4] + pv[5] + pv[6]
        )
        du0, dv0 = pu[0] - mx2, pv[0] - my2
        cov00 = jnp.float32(w0_c) * du0 * du0
        cov01 = jnp.float32(w0_c) * du0 * dv0
        cov11 = jnp.float32(w0_c) * dv0 * dv0
        for s_idx in range(1, 7):
            dus, dvs = pu[s_idx] - mx2, pv[s_idx] - my2
            cov00 = cov00 + jnp.float32(wi) * dus * dus
            cov01 = cov01 + jnp.float32(wi) * dus * dvs
            cov11 = cov11 + jnp.float32(wi) * dvs * dvs

        det_orig = cov00 * cov11 - cov01 * cov01
        c00 = cov00 + jnp.float32(eps2d)
        c01 = cov01
        c11 = cov11 + jnp.float32(eps2d)
        det_blur = c00 * c11 - c01 * c01
        valid = valid & (det_blur > z0) & (c00 > z0) & (c11 > z0)
        inv_det = jnp.where(
            valid, jnp.float32(1.0) / jnp.where(valid, det_blur, jnp.float32(1.0)), z0
        )
        con0 = c11 * inv_det
        con1 = jnp.float32(-1.0) * c01 * inv_det
        con2 = c00 * inv_det
        if calc_compensations:
            comp_val = jnp.sqrt(
                jnp.maximum(jnp.float32(MIN_COMPENSATION * MIN_COMPENSATION), det_orig * inv_det)
            )
        else:
            comp_val = mgpu_full(block, jnp.float32(1.0), jnp.float32)

        extend = mgpu_full(block, jnp.float32(GAUSSIAN_EXTEND), jnp.float32)
        if has_opa:
            eff_op = mgpu_load(op_ref, bn, mask=in_z, other=z0)
            if calc_compensations:
                eff_op = eff_op * comp_val
            valid = valid & (eff_op >= jnp.float32(ALPHA_THRESHOLD))
            safe_op = jnp.maximum(eff_op, jnp.float32(ALPHA_THRESHOLD))
            extend = jnp.minimum(
                jnp.float32(GAUSSIAN_EXTEND),
                jnp.sqrt(jnp.float32(2.0) * jnp.log(safe_op / jnp.float32(ALPHA_THRESHOLD))),
            )

        b_half = jnp.float32(0.5) * (c00 + c11)
        disc = jnp.maximum(jnp.float32(0.01), b_half * b_half - det_blur)
        lam1 = b_half + jnp.sqrt(disc)
        r1 = extend * jnp.sqrt(jnp.maximum(z0, lam1))
        rxf = mgpu_ceil(jnp.minimum(extend * jnp.sqrt(jnp.maximum(z0, c00)), r1))
        ryf = mgpu_ceil(jnp.minimum(extend * jnp.sqrt(jnp.maximum(z0, c11)), r1))
        valid = (
            valid
            & (jnp.maximum(rxf, ryf) > jnp.float32(radius_clip))
            & (mx2 + rxf > z0)
            & (mx2 - rxf < jnp.float32(width))
            & (my2 + ryf > z0)
            & (my2 - ryf < jnp.float32(height))
        )

        mgpu_store(
            o_rad,
            idx * jnp.int32(2),
            jnp.where(valid, rxf.astype(jnp.int32), jnp.int32(0)),
            mask=in_b,
        )
        mgpu_store(
            o_rad,
            idx * jnp.int32(2) + jnp.int32(1),
            jnp.where(valid, ryf.astype(jnp.int32), jnp.int32(0)),
            mask=in_b,
        )
        mgpu_store(o_m2d, idx * jnp.int32(2), jnp.where(valid, mx2, z0), mask=in_b)
        mgpu_store(o_m2d, idx * jnp.int32(2) + jnp.int32(1), jnp.where(valid, my2, z0), mask=in_b)
        mgpu_store(o_dep, idx, jnp.where(valid, depth_out, z0), mask=in_b)
        mgpu_store(o_con, idx * jnp.int32(3), jnp.where(valid, con0, z0), mask=in_b)
        mgpu_store(o_con, idx * jnp.int32(3) + jnp.int32(1), jnp.where(valid, con1, z0), mask=in_b)
        mgpu_store(o_con, idx * jnp.int32(3) + jnp.int32(2), jnp.where(valid, con2, z0), mask=in_b)
        if calc_compensations:
            mgpu_store(o_cmp, idx, jnp.where(valid, comp_val, z0), mask=in_b)

    rad, m2d, dep, con, cmp_ = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_total * 2,), jnp.int32),
            jax.ShapeDtypeStruct((n_total * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_total,), jnp.float32),
            jax.ShapeDtypeStruct((n_total * 3,), jnp.float32),
            jax.ShapeDtypeStruct((n_total if calc_compensations else 1,), jnp.float32),
        ),
        grid=(B * C, pl.cdiv(N, block)),
        compiler_params=_NO_REDUCE,
    )(
        jax.lax.stop_gradient(means.astype(jnp.float32).reshape(-1)),
        jax.lax.stop_gradient(quats.astype(jnp.float32).reshape(-1)),
        jax.lax.stop_gradient(scales.astype(jnp.float32).reshape(-1)),
        op_arg,
        jax.lax.stop_gradient(viewmats.astype(jnp.float32).reshape(-1)),
        jax.lax.stop_gradient(Ks.astype(jnp.float32).reshape(-1)),
    )
    return (
        rad.reshape(*out_prefix, 2),
        m2d.reshape(*out_prefix, 2),
        dep.reshape(*out_prefix),
        con.reshape(*out_prefix, 3),
        cmp_.reshape(*out_prefix) if calc_compensations else None,
    )


__all__ = [
    "fully_fused_projection_2dgs_pallas",
    "fully_fused_projection_pallas",
    "fully_fused_projection_ut_pinhole_pallas",
]
