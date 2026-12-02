"""Pallas Mosaic GPU fused 3DGS, 2DGS, and UT pinhole projection forward & backward kernels."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.experimental import pallas as pl
from jax.experimental.mosaic import gpu as mgpu
from jax.experimental.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, scf
from jaxlib.mlir.dialects import gpu as gpu_d
from jaxlib.mlir.dialects import memref as memref_d

from .._constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND, MIN_COMPENSATION
from ._mgpu import (
    _emit_atomic_add_elem,
    _extract_splat,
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
):
    n_total = B * C * N
    block = 128

    def kernel(
        m_ref,
        q_ref,
        s_ref,
        cov_ref,
        vm_ref,
        k_ref,
        op_ref,
        o_rad,
        o_m2d,
        o_dep,
        o_con,
        o_cmp,
    ):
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
        tx = R00 * mx + R01 * my + R02 * mz + t0
        ty = R10 * mx + R11 * my + R12 * mz + t1
        tz = R20 * mx + R21 * my + R22 * mz + t2
        in_z = in_b & (tz >= jnp.float32(near_plane)) & (tz <= jnp.float32(far_plane))

        if use_covars:
            s00 = mgpu_load(cov_ref, bn * jnp.int32(6), mask=in_z, other=jnp.float32(0.0))
            s01 = mgpu_load(
                cov_ref, bn * jnp.int32(6) + jnp.int32(1), mask=in_z, other=jnp.float32(0.0)
            )
            s02 = mgpu_load(
                cov_ref, bn * jnp.int32(6) + jnp.int32(2), mask=in_z, other=jnp.float32(0.0)
            )
            s11 = mgpu_load(
                cov_ref, bn * jnp.int32(6) + jnp.int32(3), mask=in_z, other=jnp.float32(0.0)
            )
            s12 = mgpu_load(
                cov_ref, bn * jnp.int32(6) + jnp.int32(4), mask=in_z, other=jnp.float32(0.0)
            )
            s22 = mgpu_load(
                cov_ref, bn * jnp.int32(6) + jnp.int32(5), mask=in_z, other=jnp.float32(0.0)
            )
        else:
            qw = mgpu_load(q_ref, bn * jnp.int32(4), mask=in_z, other=jnp.float32(1.0))
            qx = mgpu_load(
                q_ref, bn * jnp.int32(4) + jnp.int32(1), mask=in_z, other=jnp.float32(0.0)
            )
            qy = mgpu_load(
                q_ref, bn * jnp.int32(4) + jnp.int32(2), mask=in_z, other=jnp.float32(0.0)
            )
            qz = mgpu_load(
                q_ref, bn * jnp.int32(4) + jnp.int32(3), mask=in_z, other=jnp.float32(0.0)
            )
            _, _, _, _, _, r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_rot_vec(
                qw, qx, qy, qz
            )
            sx = mgpu_load(s_ref, bn * jnp.int32(3), mask=in_z, other=jnp.float32(0.0))
            sy = mgpu_load(
                s_ref, bn * jnp.int32(3) + jnp.int32(1), mask=in_z, other=jnp.float32(0.0)
            )
            sz = mgpu_load(
                s_ref, bn * jnp.int32(3) + jnp.int32(2), mask=in_z, other=jnp.float32(0.0)
            )
            m00, m01, m02 = r00 * sx, r01 * sy, r02 * sz
            m10, m11, m12 = r10 * sx, r11 * sy, r12 * sz
            m20, m21, m22 = r20 * sx, r21 * sy, r22 * sz
            s00 = m00 * m00 + m01 * m01 + m02 * m02
            s01 = m00 * m10 + m01 * m11 + m02 * m12
            s02 = m00 * m20 + m01 * m21 + m02 * m22
            s11 = m10 * m10 + m11 * m11 + m12 * m12
            s12 = m10 * m20 + m11 * m21 + m12 * m22
            s22 = m20 * m20 + m21 * m21 + m22 * m22

        a00 = R00 * s00 + R01 * s01 + R02 * s02
        a01 = R00 * s01 + R01 * s11 + R02 * s12
        a02 = R00 * s02 + R01 * s12 + R02 * s22
        a10 = R10 * s00 + R11 * s01 + R12 * s02
        a11 = R10 * s01 + R11 * s11 + R12 * s12
        a12 = R10 * s02 + R11 * s12 + R12 * s22
        a20 = R20 * s00 + R21 * s01 + R22 * s02
        a21 = R20 * s01 + R21 * s11 + R22 * s12
        a22 = R20 * s02 + R21 * s12 + R22 * s22

        cc00 = a00 * R00 + a01 * R01 + a02 * R02
        cc01 = a00 * R10 + a01 * R11 + a02 * R12
        cc02 = a00 * R20 + a01 * R21 + a02 * R22
        cc11 = a10 * R10 + a11 * R11 + a12 * R12
        cc12 = a10 * R20 + a11 * R21 + a12 * R22
        cc22 = a20 * R20 + a21 * R21 + a22 * R22

        kb = bc * jnp.int32(9)
        fx, fy, cx, cy = k_ref[kb], k_ref[kb + 4], k_ref[kb + 2], k_ref[kb + 5]
        if is_ortho:
            u2d = fx * tx + cx
            v2d = fy * ty + cy
            j00 = fx
            j02 = jnp.float32(0.0)
            j11 = fy
            j12 = jnp.float32(0.0)
        else:
            safe_tz = jnp.where(jnp.abs(tz) > jnp.float32(1e-8), tz, jnp.float32(1.0))
            rz = jnp.float32(1.0) / safe_tz
            rz2 = rz * rz
            tan_fovx = jnp.float32(0.5 * width) / fx
            tan_fovy = jnp.float32(0.5 * height) / fy
            lim_xp = (jnp.float32(width) - cx) / fx + jnp.float32(0.3) * tan_fovx
            lim_xn = cx / fx + jnp.float32(0.3) * tan_fovx
            lim_yp = (jnp.float32(height) - cy) / fy + jnp.float32(0.3) * tan_fovy
            lim_yn = cy / fy + jnp.float32(0.3) * tan_fovy
            tx_c = tz * jnp.clip(tx * rz, jnp.float32(0.0) - lim_xn, lim_xp)
            ty_c = tz * jnp.clip(ty * rz, jnp.float32(0.0) - lim_yn, lim_yp)
            u2d = fx * tx * rz + cx
            v2d = fy * ty * rz + cy
            j00 = fx * rz
            j02 = jnp.float32(-1.0) * fx * tx_c * rz2
            j11 = fy * rz
            j12 = jnp.float32(-1.0) * fy * ty_c * rz2

        b00 = j00 * cc00 + j02 * cc02
        b01 = j00 * cc01 + j02 * cc12
        b02 = j00 * cc02 + j02 * cc22
        b11 = j11 * cc11 + j12 * cc12
        b12 = j11 * cc12 + j12 * cc22
        v00 = b00 * j00 + b02 * j02
        v01 = b01 * j11 + b02 * j12
        v11 = b11 * j11 + b12 * j12

        det_orig = v00 * v11 - v01 * v01
        c00 = v00 + jnp.float32(eps2d)
        c01 = v01
        c11 = v11 + jnp.float32(eps2d)
        det_blur = c00 * c11 - c01 * c01

        valid = in_z & (det_blur > jnp.float32(0.0))
        inv_det = jnp.where(
            valid,
            jnp.float32(1.0) / jnp.where(valid, det_blur, jnp.float32(1.0)),
            jnp.float32(0.0),
        )
        if calc_comp:
            ratio = jnp.where(valid, det_orig * inv_det, jnp.float32(0.0))
            comp = jnp.sqrt(jnp.maximum(jnp.float32(MIN_COMPENSATION * MIN_COMPENSATION), ratio))
        else:
            comp = mgpu_full(block, jnp.float32(1.0), jnp.float32)

        ext = mgpu_full(block, jnp.float32(GAUSSIAN_EXTEND), jnp.float32)
        if has_opa:
            opac = mgpu_load(op_ref, bn, mask=in_z, other=jnp.float32(0.0))
            if calc_comp:
                opac = opac * comp
            valid = valid & (opac >= jnp.float32(ALPHA_THRESHOLD))
            safe_op = jnp.maximum(opac, jnp.float32(ALPHA_THRESHOLD))
            ext = jnp.minimum(
                jnp.float32(GAUSSIAN_EXTEND),
                jnp.sqrt(jnp.float32(2.0) * jnp.log(safe_op / jnp.float32(ALPHA_THRESHOLD))),
            )

        rx = mgpu_ceil(ext * jnp.sqrt(jnp.maximum(c00, jnp.float32(0.0))))
        ry = mgpu_ceil(ext * jnp.sqrt(jnp.maximum(c11, jnp.float32(0.0))))
        valid = (
            valid
            & ((rx > jnp.float32(radius_clip)) | (ry > jnp.float32(radius_clip)))
            & (u2d + rx > jnp.float32(0.0))
            & (u2d - rx < jnp.float32(width))
            & (v2d + ry > jnp.float32(0.0))
            & (v2d - ry < jnp.float32(height))
        )

        z0 = jnp.float32(0.0)
        mgpu_store(
            o_rad,
            idx * jnp.int32(2),
            jnp.where(valid, rx.astype(jnp.int32), jnp.int32(0)),
            mask=in_b,
        )
        mgpu_store(
            o_rad,
            idx * jnp.int32(2) + jnp.int32(1),
            jnp.where(valid, ry.astype(jnp.int32), jnp.int32(0)),
            mask=in_b,
        )
        mgpu_store(o_m2d, idx * jnp.int32(2), jnp.where(valid, u2d, z0), mask=in_b)
        mgpu_store(o_m2d, idx * jnp.int32(2) + jnp.int32(1), jnp.where(valid, v2d, z0), mask=in_b)
        mgpu_store(o_dep, idx, jnp.where(valid, tz, z0), mask=in_b)
        mgpu_store(o_con, idx * jnp.int32(3), jnp.where(valid, c11 * inv_det, z0), mask=in_b)
        mgpu_store(
            o_con,
            idx * jnp.int32(3) + jnp.int32(1),
            jnp.where(valid, jnp.float32(-1.0) * c01 * inv_det, z0),
            mask=in_b,
        )
        mgpu_store(
            o_con, idx * jnp.int32(3) + jnp.int32(2), jnp.where(valid, c00 * inv_det, z0), mask=in_b
        )
        if calc_comp:
            mgpu_store(o_cmp, idx, jnp.where(valid, comp, z0), mask=in_b)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_total * 2,), jnp.int32),
            jax.ShapeDtypeStruct((n_total * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_total,), jnp.float32),
            jax.ShapeDtypeStruct((n_total * 3,), jnp.float32),
            jax.ShapeDtypeStruct((n_total if calc_comp else 1,), jnp.float32),
        ),
        grid=(B * C, pl.cdiv(N, block)),
        compiler_params=_NO_REDUCE,
    )(means_1d, quats_1d, scales_1d, covars_1d, vm_1d, k_1d, opa_1d)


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
):
    bn_count = max(B * N, 1)
    bc_count = max(B * C, 1)
    single_cam = C == 1
    block = 128

    out_specs: list[tuple[str, int]] = [("gm", bn_count * 3)]
    if use_covars:
        out_specs.append(("gcov", bn_count * 6))
    else:
        out_specs.append(("gq", bn_count * 4))
        out_specs.append(("gs", bn_count * 3))
    if compute_cam_grad:
        out_specs.append(("gvm", bc_count * 16))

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
    )
    n_ro = len(ro_args)
    n_out = len(out_specs)
    # Only zero buffers that actually use atomics (gvm always; gm/gq/gs/gcov only when C > 1)!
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
            cov_ref,
            vm_ref,
            k_ref,
            rad_ref,
            con_ref,
            cmp_ref,
            vm2d_r,
            vdep_r,
            vcon_r,
            vcmp_r,
        ) = k_args[:n_ro]
        out_refs = k_args[n_ro + n_zb : n_ro + n_zb + n_out]
        s_cam_ref = k_args[n_ro + n_zb + n_out] if compute_cam_grad else None
        out_map = {name: ref for (name, _), ref in zip(out_specs, out_refs, strict=True)}
        gm_ref = out_map["gm"]
        gq_ref = out_map.get("gq")
        gs_ref = out_map.get("gs")
        gcov_ref = out_map.get("gcov")
        gvm_ref = out_map.get("gvm")
        bc = mgpu_program_id(0)
        nb = mgpu_program_id(1)
        b_idx = bc // jnp.int32(C)
        n = nb * jnp.int32(block) + mgpu_arange(block, jnp.int32)
        in_b = n < jnp.int32(N)
        idx = bc * jnp.int32(N) + n
        bn = b_idx * jnp.int32(N) + n

        rx = mgpu_load(rad_ref, idx * jnp.int32(2), mask=in_b, other=jnp.int32(0))
        ry = mgpu_load(rad_ref, idx * jnp.int32(2) + jnp.int32(1), mask=in_b, other=jnp.int32(0))
        vis = in_b & (rx > 0) & (ry > 0)

        vc0 = mgpu_load(vcon_r, idx * jnp.int32(3), mask=vis, other=jnp.float32(0.0))
        vc1 = jnp.float32(0.5) * mgpu_load(
            vcon_r, idx * jnp.int32(3) + jnp.int32(1), mask=vis, other=jnp.float32(0.0)
        )
        vc2 = mgpu_load(vcon_r, idx * jnp.int32(3) + jnp.int32(2), mask=vis, other=jnp.float32(0.0))
        vu = mgpu_load(vm2d_r, idx * jnp.int32(2), mask=vis, other=jnp.float32(0.0))
        vv = mgpu_load(vm2d_r, idx * jnp.int32(2) + jnp.int32(1), mask=vis, other=jnp.float32(0.0))
        vtz_in = mgpu_load(vdep_r, idx, mask=vis, other=jnp.float32(0.0))
        v_comp = (
            mgpu_load(vcmp_r, idx, mask=vis, other=jnp.float32(0.0))
            if calc_comp
            else mgpu_zeros(block, jnp.float32)
        )
        cot_mag = (
            jnp.abs(vc0)
            + jnp.abs(vc1)
            + jnp.abs(vc2)
            + jnp.abs(vu)
            + jnp.abs(vv)
            + jnp.abs(vtz_in)
            + jnp.abs(v_comp)
        )
        act = vis & (cot_mag > jnp.float32(0.0))

        vb = bc * jnp.int32(16)
        R00, R01, R02, t0 = vm_ref[vb], vm_ref[vb + 1], vm_ref[vb + 2], vm_ref[vb + 3]
        R10, R11, R12, t1 = vm_ref[vb + 4], vm_ref[vb + 5], vm_ref[vb + 6], vm_ref[vb + 7]
        R20, R21, R22, t2 = vm_ref[vb + 8], vm_ref[vb + 9], vm_ref[vb + 10], vm_ref[vb + 11]

        mx = mgpu_load(m_ref, bn * jnp.int32(3), mask=act, other=jnp.float32(0.0))
        my = mgpu_load(m_ref, bn * jnp.int32(3) + jnp.int32(1), mask=act, other=jnp.float32(0.0))
        mz = mgpu_load(m_ref, bn * jnp.int32(3) + jnp.int32(2), mask=act, other=jnp.float32(0.0))
        tx = R00 * mx + R01 * my + R02 * mz + t0
        ty = R10 * mx + R11 * my + R12 * mz + t1
        tz = R20 * mx + R21 * my + R22 * mz + t2

        if use_covars:
            s00 = mgpu_load(cov_ref, bn * jnp.int32(6), mask=act, other=jnp.float32(0.0))
            s01 = mgpu_load(
                cov_ref, bn * jnp.int32(6) + jnp.int32(1), mask=act, other=jnp.float32(0.0)
            )
            s02 = mgpu_load(
                cov_ref, bn * jnp.int32(6) + jnp.int32(2), mask=act, other=jnp.float32(0.0)
            )
            s11 = mgpu_load(
                cov_ref, bn * jnp.int32(6) + jnp.int32(3), mask=act, other=jnp.float32(0.0)
            )
            s12 = mgpu_load(
                cov_ref, bn * jnp.int32(6) + jnp.int32(4), mask=act, other=jnp.float32(0.0)
            )
            s22 = mgpu_load(
                cov_ref, bn * jnp.int32(6) + jnp.int32(5), mask=act, other=jnp.float32(0.0)
            )
            q_inv = w = x = y = z = sx = sy = sz = mgpu_zeros(block, jnp.float32)
            q00 = q01 = q02 = q10 = q11 = q12 = q20 = q21 = q22 = q_inv
            m00 = m01 = m02 = m10 = m11 = m12 = m20 = m21 = m22 = q_inv
        else:
            qw = mgpu_load(q_ref, bn * jnp.int32(4), mask=act, other=jnp.float32(1.0))
            qx = mgpu_load(
                q_ref, bn * jnp.int32(4) + jnp.int32(1), mask=act, other=jnp.float32(0.0)
            )
            qy = mgpu_load(
                q_ref, bn * jnp.int32(4) + jnp.int32(2), mask=act, other=jnp.float32(0.0)
            )
            qz = mgpu_load(
                q_ref, bn * jnp.int32(4) + jnp.int32(3), mask=act, other=jnp.float32(0.0)
            )
            q_inv, w, x, y, z, q00, q01, q02, q10, q11, q12, q20, q21, q22 = _quat_to_rot_vec(
                qw, qx, qy, qz
            )
            sx = mgpu_load(s_ref, bn * jnp.int32(3), mask=act, other=jnp.float32(0.0))
            sy = mgpu_load(
                s_ref, bn * jnp.int32(3) + jnp.int32(1), mask=act, other=jnp.float32(0.0)
            )
            sz = mgpu_load(
                s_ref, bn * jnp.int32(3) + jnp.int32(2), mask=act, other=jnp.float32(0.0)
            )
            m00, m01, m02 = q00 * sx, q01 * sy, q02 * sz
            m10, m11, m12 = q10 * sx, q11 * sy, q12 * sz
            m20, m21, m22 = q20 * sx, q21 * sy, q22 * sz
            s00 = m00 * m00 + m01 * m01 + m02 * m02
            s01 = m00 * m10 + m01 * m11 + m02 * m12
            s02 = m00 * m20 + m01 * m21 + m02 * m22
            s11 = m10 * m10 + m11 * m11 + m12 * m12
            s12 = m10 * m20 + m11 * m21 + m12 * m22
            s22 = m20 * m20 + m21 * m21 + m22 * m22

        a00 = R00 * s00 + R01 * s01 + R02 * s02
        a01 = R00 * s01 + R01 * s11 + R02 * s12
        a02 = R00 * s02 + R01 * s12 + R02 * s22
        a10 = R10 * s00 + R11 * s01 + R12 * s02
        a11 = R10 * s01 + R11 * s11 + R12 * s12
        a12 = R10 * s02 + R11 * s12 + R12 * s22
        a20 = R20 * s00 + R21 * s01 + R22 * s02
        a21 = R20 * s01 + R21 * s11 + R22 * s12
        a22 = R20 * s02 + R21 * s12 + R22 * s22

        cc00 = a00 * R00 + a01 * R01 + a02 * R02
        cc01 = a00 * R10 + a01 * R11 + a02 * R12
        cc02 = a00 * R20 + a01 * R21 + a02 * R22
        cc11 = a10 * R10 + a11 * R11 + a12 * R12
        cc12 = a10 * R20 + a11 * R21 + a12 * R22
        cc22 = a20 * R20 + a21 * R21 + a22 * R22

        kb = bc * jnp.int32(9)
        fx, fy, cx, cy = k_ref[kb], k_ref[kb + 4], k_ref[kb + 2], k_ref[kb + 5]
        if is_ortho:
            j00 = fx
            j02 = jnp.float32(0.0)
            j11 = fy
            j12 = jnp.float32(0.0)
            rz = rz2 = tx_c = ty_c = mgpu_zeros(block, jnp.float32)
            tx_in = ty_in = mgpu_zeros(block, jnp.int32) == jnp.int32(0)
        else:
            safe_tz = jnp.where(jnp.abs(tz) > jnp.float32(1e-8), tz, jnp.float32(1.0))
            rz = jnp.float32(1.0) / safe_tz
            rz2 = rz * rz
            tan_fovx = jnp.float32(0.5 * width) / fx
            tan_fovy = jnp.float32(0.5 * height) / fy
            lim_xp = (jnp.float32(width) - cx) / fx + jnp.float32(0.3) * tan_fovx
            lim_xn = cx / fx + jnp.float32(0.3) * tan_fovx
            lim_yp = (jnp.float32(height) - cy) / fy + jnp.float32(0.3) * tan_fovy
            lim_yn = cy / fy + jnp.float32(0.3) * tan_fovy
            rx_ratio = tx * rz
            ry_ratio = ty * rz
            neg_lxn = jnp.float32(0.0) - lim_xn
            neg_lyn = jnp.float32(0.0) - lim_yn
            tx_in = (rx_ratio >= neg_lxn) & (rx_ratio <= lim_xp)
            ty_in = (ry_ratio >= neg_lyn) & (ry_ratio <= lim_yp)
            tx_c = tz * jnp.clip(rx_ratio, neg_lxn, lim_xp)
            ty_c = tz * jnp.clip(ry_ratio, neg_lyn, lim_yp)
            j00 = fx * rz
            j02 = jnp.float32(-1.0) * fx * tx_c * rz2
            j11 = fy * rz
            j12 = jnp.float32(-1.0) * fy * ty_c * rz2

        b00 = j00 * cc00 + j02 * cc02
        b01 = j00 * cc01 + j02 * cc12
        b02 = j00 * cc02 + j02 * cc22
        b10 = j11 * cc01 + j12 * cc02
        b11 = j11 * cc11 + j12 * cc12
        b12 = j11 * cc12 + j12 * cc22
        v00 = b00 * j00 + b02 * j02
        v01 = b01 * j11 + b02 * j12
        v11 = b11 * j11 + b12 * j12

        c0 = mgpu_load(con_ref, idx * jnp.int32(3), mask=act, other=jnp.float32(0.0))
        c1 = mgpu_load(con_ref, idx * jnp.int32(3) + jnp.int32(1), mask=act, other=jnp.float32(0.0))
        c2 = mgpu_load(con_ref, idx * jnp.int32(3) + jnp.int32(2), mask=act, other=jnp.float32(0.0))
        t00 = c0 * vc0 + c1 * vc1
        t01 = c0 * vc1 + c1 * vc2
        t10 = c1 * vc0 + c2 * vc1
        t11 = c1 * vc1 + c2 * vc2
        v_cov2d_00 = jnp.float32(-1.0) * (t00 * c0 + t01 * c1)
        v_cov2d_01 = jnp.float32(-1.0) * (t00 * c1 + t01 * c2)
        v_cov2d_11 = jnp.float32(-1.0) * (t10 * c1 + t11 * c2)

        if calc_comp:
            comp_v = mgpu_load(cmp_ref, idx, mask=act, other=jnp.float32(0.0))
            c00_b = v00 + jnp.float32(eps2d)
            c11_b = v11 + jnp.float32(eps2d)
            det_b = c00_b * c11_b - v01 * v01
            det_o = v00 * v11 - v01 * v01
            ratio = det_o / jnp.maximum(det_b, jnp.float32(1e-12))
            cmp_ok = (ratio > jnp.float32(MIN_COMPENSATION * MIN_COMPENSATION)) & (
                comp_v > jnp.float32(0.0)
            )
            v_ratio = jnp.where(
                cmp_ok,
                jnp.float32(0.5) * v_comp / jnp.where(cmp_ok, comp_v, jnp.float32(1.0)),
                jnp.float32(0.0),
            )
            inv_db = jnp.where(
                cmp_ok,
                jnp.float32(1.0) / jnp.where(cmp_ok, det_b, jnp.float32(1.0)),
                jnp.float32(0.0),
            )
            v_do = v_ratio * inv_db
            v_db = jnp.float32(-1.0) * v_ratio * det_o * inv_db * inv_db
            v_cov2d_00 = v_cov2d_00 + v_do * v11 + v_db * c11_b
            v_cov2d_11 = v_cov2d_11 + v_do * v00 + v_db * c00_b
            v_cov2d_01 = v_cov2d_01 - (v_do + v_db) * v01

        jt00 = j00 * v_cov2d_00
        jt01 = j00 * v_cov2d_01
        jt10 = j11 * v_cov2d_01
        jt11 = j11 * v_cov2d_11
        jt20 = j02 * v_cov2d_00 + j12 * v_cov2d_01
        jt21 = j02 * v_cov2d_01 + j12 * v_cov2d_11
        vcc00 = jt00 * j00
        vcc01 = jt01 * j11
        vcc02 = jt00 * j02 + jt01 * j12
        vcc11 = jt11 * j11
        vcc12 = jt10 * j02 + jt11 * j12
        vcc22 = jt20 * j02 + jt21 * j12

        vj00 = jnp.float32(2.0) * (v_cov2d_00 * b00 + v_cov2d_01 * b10)
        vj02 = jnp.float32(2.0) * (v_cov2d_00 * b02 + v_cov2d_01 * b12)
        vj11 = jnp.float32(2.0) * (v_cov2d_01 * b01 + v_cov2d_11 * b11)
        vj12 = jnp.float32(2.0) * (v_cov2d_01 * b02 + v_cov2d_11 * b12)

        vtz = vtz_in
        if is_ortho:
            vtx = fx * vu
            vty = fy * vv
        else:
            v_txc = jnp.float32(-1.0) * fx * rz2 * vj02
            v_tyc = jnp.float32(-1.0) * fy * rz2 * vj12
            vtx = fx * rz * vu + jnp.where(tx_in, v_txc, jnp.float32(0.0))
            vty = fy * rz * vv + jnp.where(ty_in, v_tyc, jnp.float32(0.0))
            vtz = (
                vtz
                - (fx * tx * vu + fy * ty * vv) * rz2
                - (fx * vj00 + fy * vj11) * rz2
                + jnp.float32(2.0) * (fx * tx_c * vj02 + fy * ty_c * vj12) * rz2 * rz
                + jnp.where(tx_in, jnp.float32(0.0), v_txc * (tx_c * rz))
                + jnp.where(ty_in, jnp.float32(0.0), v_tyc * (ty_c * rz))
            )

        z0 = jnp.float32(0.0)
        vmx = jnp.where(act, R00 * vtx + R10 * vty + R20 * vtz, z0)
        vmy = jnp.where(act, R01 * vtx + R11 * vty + R21 * vtz, z0)
        vmz = jnp.where(act, R02 * vtx + R12 * vty + R22 * vtz, z0)
        if single_cam:
            mgpu_store(gm_ref, bn * jnp.int32(3), vmx, mask=in_b)
            mgpu_store(gm_ref, bn * jnp.int32(3) + jnp.int32(1), vmy, mask=in_b)
            mgpu_store(gm_ref, bn * jnp.int32(3) + jnp.int32(2), vmz, mask=in_b)
        else:
            mgpu_atomic_add(gm_ref, bn * jnp.int32(3), vmx, mask=act)
            mgpu_atomic_add(gm_ref, bn * jnp.int32(3) + jnp.int32(1), vmy, mask=act)
            mgpu_atomic_add(gm_ref, bn * jnp.int32(3) + jnp.int32(2), vmz, mask=act)

        f2 = jnp.float32(2.0)
        if compute_cam_grad:
            vr_list = (
                vtx * mx + f2 * (vcc00 * a00 + vcc01 * a10 + vcc02 * a20),
                vtx * my + f2 * (vcc00 * a01 + vcc01 * a11 + vcc02 * a21),
                vtx * mz + f2 * (vcc00 * a02 + vcc01 * a12 + vcc02 * a22),
                vtx,
                vty * mx + f2 * (vcc01 * a00 + vcc11 * a10 + vcc12 * a20),
                vty * my + f2 * (vcc01 * a01 + vcc11 * a11 + vcc12 * a21),
                vty * mz + f2 * (vcc01 * a02 + vcc11 * a12 + vcc12 * a22),
                vty,
                vtz * mx + f2 * (vcc02 * a00 + vcc12 * a10 + vcc22 * a20),
                vtz * my + f2 * (vcc02 * a01 + vcc12 * a11 + vcc22 * a21),
                vtz * mz + f2 * (vcc02 * a02 + vcc12 * a12 + vcc22 * a22),
                vtz,
            )
            _mgpu_reduce_add_cam12(gvm_ref, vb, act, vr_list, s_cam_ref)

        p00 = R00 * vcc00 + R10 * vcc01 + R20 * vcc02
        p01 = R00 * vcc01 + R10 * vcc11 + R20 * vcc12
        p02 = R00 * vcc02 + R10 * vcc12 + R20 * vcc22
        p10 = R01 * vcc00 + R11 * vcc01 + R21 * vcc02
        p11 = R01 * vcc01 + R11 * vcc11 + R21 * vcc12
        p12 = R01 * vcc02 + R11 * vcc12 + R21 * vcc22
        p20 = R02 * vcc00 + R12 * vcc01 + R22 * vcc02
        p21 = R02 * vcc01 + R12 * vcc11 + R22 * vcc12
        p22 = R02 * vcc02 + R12 * vcc12 + R22 * vcc22

        vs00 = p00 * R00 + p01 * R10 + p02 * R20
        vs01 = p00 * R01 + p01 * R11 + p02 * R21
        vs02 = p00 * R02 + p01 * R12 + p02 * R22
        vs11 = p10 * R01 + p11 * R11 + p12 * R21
        vs12 = p10 * R02 + p11 * R12 + p12 * R22
        vs22 = p20 * R02 + p21 * R12 + p22 * R22

        if use_covars:
            gcov_vals = (vs00, f2 * vs01, f2 * vs02, vs11, f2 * vs12, vs22)
            for k_i in range(6):
                val = jnp.where(act, gcov_vals[k_i], z0)
                if single_cam:
                    mgpu_store(gcov_ref, bn * jnp.int32(6) + jnp.int32(k_i), val, mask=in_b)
                else:
                    mgpu_atomic_add(gcov_ref, bn * jnp.int32(6) + jnp.int32(k_i), val, mask=act)
        else:
            vm00 = f2 * (vs00 * m00 + vs01 * m10 + vs02 * m20)
            vm01 = f2 * (vs00 * m01 + vs01 * m11 + vs02 * m21)
            vm02 = f2 * (vs00 * m02 + vs01 * m12 + vs02 * m22)
            vm10 = f2 * (vs01 * m00 + vs11 * m10 + vs12 * m20)
            vm11 = f2 * (vs01 * m01 + vs11 * m11 + vs12 * m21)
            vm12 = f2 * (vs01 * m02 + vs11 * m12 + vs12 * m22)
            vm20 = f2 * (vs02 * m00 + vs12 * m10 + vs22 * m20)
            vm21 = f2 * (vs02 * m01 + vs12 * m11 + vs22 * m21)
            vm22 = f2 * (vs02 * m02 + vs12 * m12 + vs22 * m22)

            gsx = jnp.where(act, vm00 * q00 + vm10 * q10 + vm20 * q20, z0)
            gsy = jnp.where(act, vm01 * q01 + vm11 * q11 + vm21 * q21, z0)
            gsz = jnp.where(act, vm02 * q02 + vm12 * q12 + vm22 * q22, z0)
            gqw, gqx, gqy, gqz = _rot_grad_to_quat(
                q_inv,
                w,
                x,
                y,
                z,
                vm00 * sx,
                vm01 * sy,
                vm02 * sz,
                vm10 * sx,
                vm11 * sy,
                vm12 * sz,
                vm20 * sx,
                vm21 * sy,
                vm22 * sz,
            )
            gqw = jnp.where(act, gqw, z0)
            gqx = jnp.where(act, gqx, z0)
            gqy = jnp.where(act, gqy, z0)
            gqz = jnp.where(act, gqz, z0)
            if single_cam:
                mgpu_store(gs_ref, bn * jnp.int32(3), gsx, mask=in_b)
                mgpu_store(gs_ref, bn * jnp.int32(3) + jnp.int32(1), gsy, mask=in_b)
                mgpu_store(gs_ref, bn * jnp.int32(3) + jnp.int32(2), gsz, mask=in_b)
                mgpu_store(gq_ref, bn * jnp.int32(4), gqw, mask=in_b)
                mgpu_store(gq_ref, bn * jnp.int32(4) + jnp.int32(1), gqx, mask=in_b)
                mgpu_store(gq_ref, bn * jnp.int32(4) + jnp.int32(2), gqy, mask=in_b)
                mgpu_store(gq_ref, bn * jnp.int32(4) + jnp.int32(3), gqz, mask=in_b)
            else:
                mgpu_atomic_add(gs_ref, bn * jnp.int32(3), gsx, mask=act)
                mgpu_atomic_add(gs_ref, bn * jnp.int32(3) + jnp.int32(1), gsy, mask=act)
                mgpu_atomic_add(gs_ref, bn * jnp.int32(3) + jnp.int32(2), gsz, mask=act)
                mgpu_atomic_add(gq_ref, bn * jnp.int32(4), gqw, mask=act)
                mgpu_atomic_add(gq_ref, bn * jnp.int32(4) + jnp.int32(1), gqx, mask=act)
                mgpu_atomic_add(gq_ref, bn * jnp.int32(4) + jnp.int32(2), gqy, mask=act)
                mgpu_atomic_add(gq_ref, bn * jnp.int32(4) + jnp.int32(3), gqz, mask=act)

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for _, sz in out_specs),
        grid=(B * C, pl.cdiv(N, block)),
        input_output_aliases=aliases,
        scratch_types=(plgpu.SMEM((4 * 12,), jnp.float32),) if compute_cam_grad else (),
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
):
    """Pallas Mosaic GPU fused 3DGS projection matching fully_fused_projection_cute."""
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    out_prefix = (*batch_shape, C, N)
    if B * C * N == 0:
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
):
    n_total = B * C * N
    block = 128

    def kernel(m_ref, q_ref, s_ref, vm_ref, k_ref, o_rad, o_m2d, o_dep, o_rt, o_nor):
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
        ms = (M00, M01, M02, M10, M11, M12, M20, M21, M22)
        for j in range(9):
            mgpu_store(
                o_rt, idx * jnp.int32(9) + jnp.int32(j), jnp.where(valid, ms[j], z0), mask=in_b
            )
        mgpu_store(o_nor, idx * jnp.int32(3), jnp.where(valid, nor0, z0), mask=in_b)
        mgpu_store(o_nor, idx * jnp.int32(3) + jnp.int32(1), jnp.where(valid, nor1, z0), mask=in_b)
        mgpu_store(o_nor, idx * jnp.int32(3) + jnp.int32(2), jnp.where(valid, nor2, z0), mask=in_b)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_total * 2,), jnp.int32),
            jax.ShapeDtypeStruct((n_total * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_total,), jnp.float32),
            jax.ShapeDtypeStruct((n_total * 9,), jnp.float32),
            jax.ShapeDtypeStruct((n_total * 3,), jnp.float32),
        ),
        grid=(B * C, pl.cdiv(N, block)),
        compiler_params=_NO_REDUCE,
    )(m_f, q_f, s_f, vm_f, k_f)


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
):
    bn_count = max(B * N, 1)
    bc_count = max(B * C, 1)
    single_cam = C == 1
    block = 128

    out_specs: list[tuple[str, int]] = [
        ("gm", bn_count * 3),
        ("gq", bn_count * 4),
        ("gs", bn_count * 3),
    ]
    if compute_cam_grad:
        out_specs.append(("gvm", bc_count * 16))
    ro_args = (m_f, q_f, s_f, vm_f, k_f, rad_f, rt_f, m2d_f, v_m2d_f, v_dep_f, v_rt_f, v_nor_f)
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
        ) = k_args[:n_ro]
        out_refs = k_args[n_ro + n_zb : n_ro + n_zb + n_out]
        s_cam_ref = k_args[n_ro + n_zb + n_out] if compute_cam_grad else None
        g_refs = {name: ref for (name, _), ref in zip(out_specs, out_refs, strict=True)}
        gm_ref = g_refs["gm"]
        gq_ref = g_refs["gq"]
        gs_ref = g_refs["gs"]
        gvm_ref = g_refs.get("gvm")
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
        grid=(B * C, pl.cdiv(N, block)),
        input_output_aliases=aliases,
        scratch_types=(plgpu.SMEM((4 * 12,), jnp.float32),) if compute_cam_grad else (),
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
) -> tuple[Array, Array, Array, Array, Array]:
    """Pallas Mosaic GPU fused 2DGS projection matching fully_fused_projection_2dgs_cute."""
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    out_prefix = (*batch_shape, C, N)
    if B * C * N == 0:
        return (
            jnp.zeros((*out_prefix, 2), dtype=jnp.int32),
            jnp.zeros((*out_prefix, 2), dtype=jnp.float32),
            jnp.zeros(out_prefix, dtype=jnp.float32),
            jnp.zeros((*out_prefix, 3, 3), dtype=jnp.float32),
            jnp.zeros((*out_prefix, 3), dtype=jnp.float32),
        )

    rad, m2d, dep, rt, nor = _proj_2dgs_pallas_op(
        means.astype(jnp.float32).reshape(-1),
        quats.astype(jnp.float32).reshape(-1),
        scales.astype(jnp.float32).reshape(-1),
        viewmats.astype(jnp.float32).reshape(-1),
        Ks.astype(jnp.float32).reshape(-1),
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
