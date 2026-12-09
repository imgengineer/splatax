# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL GPU fused 2DGS (surfel) projection forward & analytical backward kernels."""

from __future__ import annotations

import functools
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from cutlass.memory import SmemAllocator
from jax import Array

from .._constants import GAUSSIAN_EXTEND
from ..pallas._vma import vary_outputs, vma_bwd, vma_fwd
from ._common import _warp_sum, _zero_vec4
from .isect import _bucket_pairs


@cute.kernel
def _proj_2dgs_fwd_kernel(
    means: cute.Tensor,  # [B * N * 3]
    quats: cute.Tensor,  # [B * N * 4]
    scales: cute.Tensor,  # [B * N * 3]
    viewmats: cute.Tensor,  # [B * C * 16]
    Ks: cute.Tensor,  # [B * C * 9]
    in_vis: cute.Tensor,  # [B * C * N] i8 if packed_mode == 2 else [1]
    in_slots: cute.Tensor,  # [B * C * N] i32 if packed_mode == 2 else [1]
    out_vis: cute.Tensor,  # [B * C * N] i8 if packed_mode == 1 else [1]
    out_b: cute.Tensor,  # [nnz] i32 if packed_mode == 2 else [1]
    out_c: cute.Tensor,  # [nnz] i32 if packed_mode == 2 else [1]
    out_g: cute.Tensor,  # [nnz] i32 if packed_mode == 2 else [1]
    out_radii: cute.Tensor,  # [out_n * 2] i32
    out_means2d: cute.Tensor,  # [out_n * 2] f32
    out_depths: cute.Tensor,  # [out_n] f32
    out_rt: cute.Tensor,  # [out_n * 9] f32
    out_normals: cute.Tensor,  # [out_n * 3] f32
    n_total: int,
    n_cams: int,
    n_gauss: int,
    width: int,
    height: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    packed_mode: cutlass.Constexpr,  # 0: dense, 1: vis-probe, 2: packed emit
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    idx = bidx * 256 + tid
    run_entry = idx < n_total
    if cutlass.const_expr(packed_mode == 2):
        if run_entry:
            run_entry = in_vis[idx] != 0
    if run_entry:
        bc = idx // n_gauss
        b = bc // n_cams
        n = idx - bc * n_gauss
        bn = b * n_gauss + n

        vm_b = bc * 16
        R00 = viewmats[vm_b]
        R01 = viewmats[vm_b + 1]
        R02 = viewmats[vm_b + 2]
        t0 = viewmats[vm_b + 3]
        R10 = viewmats[vm_b + 4]
        R11 = viewmats[vm_b + 5]
        R12 = viewmats[vm_b + 6]
        t1 = viewmats[vm_b + 7]
        R20 = viewmats[vm_b + 8]
        R21 = viewmats[vm_b + 9]
        R22 = viewmats[vm_b + 10]
        t2 = viewmats[vm_b + 11]

        mx = means[bn * 3]
        my = means[bn * 3 + 1]
        mz = means[bn * 3 + 2]
        mc0 = R00 * mx + R01 * my + R02 * mz + t0
        mc1 = R10 * mx + R11 * my + R12 * mz + t1
        mc2 = R20 * mx + R21 * my + R22 * mz + t2

        valid = mc2 > near_plane and mc2 < far_plane
        rx = cutlass.Int32(0)
        ry = cutlass.Int32(0)
        mean_x = cute.Float32(0.0)
        mean_y = cute.Float32(0.0)
        M00 = cute.Float32(0.0)
        M01 = cute.Float32(0.0)
        M02 = cute.Float32(0.0)
        M10 = cute.Float32(0.0)
        M11 = cute.Float32(0.0)
        M12 = cute.Float32(0.0)
        M20 = cute.Float32(0.0)
        M21 = cute.Float32(0.0)
        M22 = cute.Float32(0.0)
        nor0 = cute.Float32(0.0)
        nor1 = cute.Float32(0.0)
        nor2 = cute.Float32(0.0)

        if valid:
            qw = quats[bn * 4]
            qx = quats[bn * 4 + 1]
            qy = quats[bn * 4 + 2]
            qz = quats[bn * 4 + 3]
            q_inv = cute.rsqrt(cute.max(qw * qw + qx * qx + qy * qy + qz * qz, cute.Float32(1e-12)))
            w = qw * q_inv
            x = qx * q_inv
            y = qy * q_inv
            z = qz * q_inv
            sx = scales[bn * 3]
            sy = scales[bn * 3 + 1]

            # RS_w = R(q) * [sx, sy, 1]
            w00 = (cute.Float32(1.0) - cute.Float32(2.0) * (y * y + z * z)) * sx
            w01 = cute.Float32(2.0) * (x * y - w * z) * sy
            w02 = cute.Float32(2.0) * (x * z + w * y)
            w10 = cute.Float32(2.0) * (x * y + w * z) * sx
            w11 = (cute.Float32(1.0) - cute.Float32(2.0) * (x * x + z * z)) * sy
            w12 = cute.Float32(2.0) * (y * z - w * x)
            w20 = cute.Float32(2.0) * (x * z - w * y) * sx
            w21 = cute.Float32(2.0) * (y * z + w * x) * sy
            w22 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + y * y)

            # RS_c = R_cw @ RS_w
            u0 = R00 * w00 + R01 * w10 + R02 * w20
            u1 = R10 * w00 + R11 * w10 + R12 * w20
            u2 = R20 * w00 + R21 * w10 + R22 * w20
            v0 = R00 * w01 + R01 * w11 + R02 * w21
            v1 = R10 * w01 + R11 * w11 + R12 * w21
            v2 = R20 * w01 + R21 * w11 + R22 * w21
            n0 = R00 * w02 + R01 * w12 + R02 * w22
            n1 = R10 * w02 + R11 * w12 + R12 * w22
            n2 = R20 * w02 + R21 * w12 + R22 * w22

            dot_view = -(n0 * mc0 + n1 * mc1 + n2 * mc2)
            sgn = cute.Float32(-1.0) if dot_view <= cute.Float32(0.0) else cute.Float32(1.0)
            nor0 = sgn * n0
            nor1 = sgn * n1
            nor2 = sgn * n2

            # WH = [u, v, mc], M = K @ WH
            kb = bc * 9
            k00 = Ks[kb]
            k01 = Ks[kb + 1]
            k02 = Ks[kb + 2]
            k10 = Ks[kb + 3]
            k11 = Ks[kb + 4]
            k12 = Ks[kb + 5]
            k20 = Ks[kb + 6]
            k21 = Ks[kb + 7]
            k22 = Ks[kb + 8]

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
            if cute.abs(d) > cute.Float32(1e-12):
                inv_d = cute.Float32(1.0) / d
                f0 = inv_d
                f1 = inv_d
                f2 = -inv_d
                mean_x = f0 * M00 * M20 + f1 * M01 * M21 + f2 * M02 * M22
                mean_y = f0 * M10 * M20 + f1 * M11 * M21 + f2 * M12 * M22
                hx = mean_x * mean_x - (f0 * M00 * M00 + f1 * M01 * M01 + f2 * M02 * M02)
                hy = mean_y * mean_y - (f0 * M10 * M10 + f1 * M11 * M11 + f2 * M12 * M12)
                rxf = cute.ceil(
                    cute.Float32(GAUSSIAN_EXTEND) * cute.sqrt(cute.max(cute.Float32(1e-4), hx))
                )
                ryf = cute.ceil(
                    cute.Float32(GAUSSIAN_EXTEND) * cute.sqrt(cute.max(cute.Float32(1e-4), hy))
                )
                if (
                    not (rxf <= radius_clip and ryf <= radius_clip)
                    and (mean_x + rxf > cute.Float32(0.0))
                    and (mean_x - rxf < cute.Float32(width))
                    and (mean_y + ryf > cute.Float32(0.0))
                    and (mean_y - ryf < cute.Float32(height))
                ):
                    rx = cutlass.Int32(rxf)
                    ry = cutlass.Int32(ryf)
                else:
                    valid = False
            else:
                valid = False

        if cutlass.const_expr(packed_mode == 1):
            out_vis[idx] = cutlass.Int8(1) if valid else cutlass.Int8(0)
        elif cutlass.const_expr(packed_mode == 2):
            slot = in_slots[idx] - cutlass.Int32(1)
            out_b[slot] = b
            out_c[slot] = bc - b * n_cams
            out_g[slot] = n
            out_radii[slot * 2] = rx
            out_radii[slot * 2 + 1] = ry
            out_means2d[slot * 2] = mean_x
            out_means2d[slot * 2 + 1] = mean_y
            out_depths[slot] = mc2
            rb = slot * 9
            out_rt[rb] = M00
            out_rt[rb + 1] = M01
            out_rt[rb + 2] = M02
            out_rt[rb + 3] = M10
            out_rt[rb + 4] = M11
            out_rt[rb + 5] = M12
            out_rt[rb + 6] = M20
            out_rt[rb + 7] = M21
            out_rt[rb + 8] = M22
            out_normals[slot * 3] = nor0
            out_normals[slot * 3 + 1] = nor1
            out_normals[slot * 3 + 2] = nor2
        elif valid:
            out_radii[idx * 2] = rx
            out_radii[idx * 2 + 1] = ry
            out_means2d[idx * 2] = mean_x
            out_means2d[idx * 2 + 1] = mean_y
            out_depths[idx] = mc2
            rb = idx * 9
            out_rt[rb] = M00
            out_rt[rb + 1] = M01
            out_rt[rb + 2] = M02
            out_rt[rb + 3] = M10
            out_rt[rb + 4] = M11
            out_rt[rb + 5] = M12
            out_rt[rb + 6] = M20
            out_rt[rb + 7] = M21
            out_rt[rb + 8] = M22
            out_normals[idx * 3] = nor0
            out_normals[idx * 3 + 1] = nor1
            out_normals[idx * 3 + 2] = nor2
        else:
            z0 = cute.Float32(0.0)
            out_radii[idx * 2] = cutlass.Int32(0)
            out_radii[idx * 2 + 1] = cutlass.Int32(0)
            out_means2d[idx * 2] = z0
            out_means2d[idx * 2 + 1] = z0
            out_depths[idx] = z0
            rb = idx * 9
            for j in cutlass.range_constexpr(9):
                out_rt[rb + j] = z0
            out_normals[idx * 3] = z0
            out_normals[idx * 3 + 1] = z0
            out_normals[idx * 3 + 2] = z0


@cute.kernel
def _proj_2dgs_bwd_kernel(
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    viewmats: cute.Tensor,
    Ks: cute.Tensor,
    b_ids: cute.Tensor,
    c_ids: cute.Tensor,
    g_ids: cute.Tensor,
    radii: cute.Tensor,
    ray_transforms: cute.Tensor,
    means2d: cute.Tensor,
    v_means2d: cute.Tensor,
    v_depths: cute.Tensor,
    v_rt: cute.Tensor,
    v_normals: cute.Tensor,
    g_means: cute.Tensor,
    g_quats: cute.Tensor,
    g_scales: cute.Tensor,
    g_viewmats: cute.Tensor,
    n_total: int,
    n_cams: int,
    n_gauss: int,
    single_cam: cutlass.Constexpr,
    compute_cam_grad: cutlass.Constexpr,
    packed: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5
    idx = bidx * 256 + tid

    smem = SmemAllocator()
    s_vm = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(8 * 12 if compute_cam_grad else 1)
    )
    if cutlass.const_expr(not compute_cam_grad):
        if bidx == 0 and tid == 0:
            g_viewmats[0] = cute.Float32(0.0)

    first_idx = bidx * 256
    last_idx = cute.min(bidx * 256 + 255, n_total - 1)
    if cutlass.const_expr(packed):
        first_bc = b_ids[first_idx] * n_cams + c_ids[first_idx]
        last_bc = b_ids[last_idx] * n_cams + c_ids[last_idx]
    else:
        first_bc = first_idx // n_gauss
        last_bc = last_idx // n_gauss
    same_bc = first_bc == last_bc

    vr00 = cute.Float32(0.0)
    vr01 = cute.Float32(0.0)
    vr02 = cute.Float32(0.0)
    vt0 = cute.Float32(0.0)
    vr10 = cute.Float32(0.0)
    vr11 = cute.Float32(0.0)
    vr12 = cute.Float32(0.0)
    vt1 = cute.Float32(0.0)
    vr20 = cute.Float32(0.0)
    vr21 = cute.Float32(0.0)
    vr22 = cute.Float32(0.0)
    vt2 = cute.Float32(0.0)
    active = False
    vm_b = cutlass.Int32(0)

    if idx < n_total:
        if cutlass.const_expr(packed):
            b = b_ids[idx]
            bc = b * n_cams + c_ids[idx]
            n = g_ids[idx]
        else:
            bc = idx // n_gauss
            b = bc // n_cams
            n = idx - bc * n_gauss
        bn = b * n_gauss + n
        has_grad = False
        vmx = cute.Float32(0.0)
        vmy = cute.Float32(0.0)
        vdep = cute.Float32(0.0)
        vM00 = cute.Float32(0.0)
        vM01 = cute.Float32(0.0)
        vM02 = cute.Float32(0.0)
        vM10 = cute.Float32(0.0)
        vM11 = cute.Float32(0.0)
        vM12 = cute.Float32(0.0)
        vM20 = cute.Float32(0.0)
        vM21 = cute.Float32(0.0)
        vM22 = cute.Float32(0.0)
        vn_in0 = cute.Float32(0.0)
        vn_in1 = cute.Float32(0.0)
        vn_in2 = cute.Float32(0.0)
        rb = idx * 9
        if radii[idx * 2] > 0 and radii[idx * 2 + 1] > 0:
            vmx = v_means2d[idx * 2]
            vmy = v_means2d[idx * 2 + 1]
            vdep = v_depths[idx]
            vM00 = v_rt[rb]
            vM01 = v_rt[rb + 1]
            vM02 = v_rt[rb + 2]
            vM10 = v_rt[rb + 3]
            vM11 = v_rt[rb + 4]
            vM12 = v_rt[rb + 5]
            vM20 = v_rt[rb + 6]
            vM21 = v_rt[rb + 7]
            vM22 = v_rt[rb + 8]
            vn_in0 = v_normals[idx * 3]
            vn_in1 = v_normals[idx * 3 + 1]
            vn_in2 = v_normals[idx * 3 + 2]
            grad_mag = (
                cute.abs(vmx)
                + cute.abs(vmy)
                + cute.abs(vdep)
                + cute.abs(vM00)
                + cute.abs(vM01)
                + cute.abs(vM02)
                + cute.abs(vM10)
                + cute.abs(vM11)
                + cute.abs(vM12)
                + cute.abs(vM20)
                + cute.abs(vM21)
                + cute.abs(vM22)
                + cute.abs(vn_in0)
                + cute.abs(vn_in1)
                + cute.abs(vn_in2)
            )
            has_grad = grad_mag != cute.Float32(0.0)
        if has_grad:
            active = True
            vm_b = bc * 16
            R00 = viewmats[vm_b]
            R01 = viewmats[vm_b + 1]
            R02 = viewmats[vm_b + 2]
            t0 = viewmats[vm_b + 3]
            R10 = viewmats[vm_b + 4]
            R11 = viewmats[vm_b + 5]
            R12 = viewmats[vm_b + 6]
            t1 = viewmats[vm_b + 7]
            R20 = viewmats[vm_b + 8]
            R21 = viewmats[vm_b + 9]
            R22 = viewmats[vm_b + 10]
            t2 = viewmats[vm_b + 11]

            mx = means[bn * 3]
            my = means[bn * 3 + 1]
            mz = means[bn * 3 + 2]
            mc0 = R00 * mx + R01 * my + R02 * mz + t0
            mc1 = R10 * mx + R11 * my + R12 * mz + t1
            mc2 = R20 * mx + R21 * my + R22 * mz + t2

            qw = quats[bn * 4]
            qx = quats[bn * 4 + 1]
            qy = quats[bn * 4 + 2]
            qz = quats[bn * 4 + 3]
            q_inv = cute.rsqrt(cute.max(qw * qw + qx * qx + qy * qy + qz * qz, cute.Float32(1e-12)))
            w = qw * q_inv
            x = qx * q_inv
            y = qy * q_inv
            z = qz * q_inv
            sx = scales[bn * 3]
            sy = scales[bn * 3 + 1]

            rq00 = cute.Float32(1.0) - cute.Float32(2.0) * (y * y + z * z)
            rq01 = cute.Float32(2.0) * (x * y - w * z)
            rq02 = cute.Float32(2.0) * (x * z + w * y)
            rq10 = cute.Float32(2.0) * (x * y + w * z)
            rq11 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + z * z)
            rq12 = cute.Float32(2.0) * (y * z - w * x)
            rq20 = cute.Float32(2.0) * (x * z - w * y)
            rq21 = cute.Float32(2.0) * (y * z + w * x)
            rq22 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + y * y)

            w00 = rq00 * sx
            w01 = rq01 * sy
            w02 = rq02
            w10 = rq10 * sx
            w11 = rq11 * sy
            w12 = rq12
            w20 = rq20 * sx
            w21 = rq21 * sy
            w22 = rq22

            n0 = R00 * w02 + R01 * w12 + R02 * w22
            n1 = R10 * w02 + R11 * w12 + R12 * w22
            n2 = R20 * w02 + R21 * w12 + R22 * w22
            dot_view = -(n0 * mc0 + n1 * mc1 + n2 * mc2)
            sgn = cute.Float32(-1.0) if dot_view <= cute.Float32(0.0) else cute.Float32(1.0)

            M00 = ray_transforms[rb]
            M01 = ray_transforms[rb + 1]
            M02 = ray_transforms[rb + 2]
            M10 = ray_transforms[rb + 3]
            M11 = ray_transforms[rb + 4]
            M12 = ray_transforms[rb + 5]
            M20 = ray_transforms[rb + 6]
            M21 = ray_transforms[rb + 7]
            M22 = ray_transforms[rb + 8]

            # 1. v_means2d -> v_M
            mean_x = means2d[idx * 2]
            mean_y = means2d[idx * 2 + 1]
            d = M20 * M20 + M21 * M21 - M22 * M22
            inv_d = (
                cute.Float32(1.0) / d if cute.abs(d) > cute.Float32(1e-12) else cute.Float32(0.0)
            )
            f0 = inv_d
            f1 = inv_d
            f2 = -inv_d
            vM00 += vmx * f0 * M20
            vM01 += vmx * f1 * M21
            vM02 += vmx * f2 * M22
            vM10 += vmy * f0 * M20
            vM11 += vmy * f1 * M21
            vM12 += vmy * f2 * M22
            vM20 += f0 * (
                vmx * (M00 - cute.Float32(2.0) * mean_x * M20)
                + vmy * (M10 - cute.Float32(2.0) * mean_y * M20)
            )
            vM21 += f1 * (
                vmx * (M01 - cute.Float32(2.0) * mean_x * M21)
                + vmy * (M11 - cute.Float32(2.0) * mean_y * M21)
            )
            vM22 += f2 * (
                vmx * (M02 - cute.Float32(2.0) * mean_x * M22)
                + vmy * (M12 - cute.Float32(2.0) * mean_y * M22)
            )

            # 2. v_WH = K^T @ v_M
            kb = bc * 9
            k00 = Ks[kb]
            k01 = Ks[kb + 1]
            k02 = Ks[kb + 2]
            k10 = Ks[kb + 3]
            k11 = Ks[kb + 4]
            k12 = Ks[kb + 5]
            k20 = Ks[kb + 6]
            k21 = Ks[kb + 7]
            k22 = Ks[kb + 8]

            # col 0 -> v_u_c, col 1 -> v_v_c, col 2 -> v_mc
            vu0 = k00 * vM00 + k10 * vM10 + k20 * vM20
            vu1 = k01 * vM00 + k11 * vM10 + k21 * vM20
            vu2 = k02 * vM00 + k12 * vM10 + k22 * vM20

            vv0 = k00 * vM01 + k10 * vM11 + k20 * vM21
            vv1 = k01 * vM01 + k11 * vM11 + k21 * vM21
            vv2 = k02 * vM01 + k12 * vM11 + k22 * vM21

            vmc0 = k00 * vM02 + k10 * vM12 + k20 * vM22
            vmc1 = k01 * vM02 + k11 * vM12 + k21 * vM22
            vmc2 = k02 * vM02 + k12 * vM12 + k22 * vM22 + vdep

            # 3. v_normals -> v_n_raw (col 2 of v_RS_c)
            vn0 = sgn * vn_in0
            vn1 = sgn * vn_in1
            vn2 = sgn * vn_in2

            # 4. v_means, v_viewmats, v_RS_w = R_cw^T @ v_RS_c
            gmx = R00 * vmc0 + R10 * vmc1 + R20 * vmc2
            gmy = R01 * vmc0 + R11 * vmc1 + R21 * vmc2
            gmz = R02 * vmc0 + R12 * vmc1 + R22 * vmc2

            if cutlass.const_expr(compute_cam_grad):
                vt0 = vmc0
                vt1 = vmc1
                vt2 = vmc2
                vr00 = vmc0 * mx + vu0 * w00 + vv0 * w01 + vn0 * w02
                vr01 = vmc0 * my + vu0 * w10 + vv0 * w11 + vn0 * w12
                vr02 = vmc0 * mz + vu0 * w20 + vv0 * w21 + vn0 * w22
                vr10 = vmc1 * mx + vu1 * w00 + vv1 * w01 + vn1 * w02
                vr11 = vmc1 * my + vu1 * w10 + vv1 * w11 + vn1 * w12
                vr12 = vmc1 * mz + vu1 * w20 + vv1 * w21 + vn1 * w22
                vr20 = vmc2 * mx + vu2 * w00 + vv2 * w01 + vn2 * w02
                vr21 = vmc2 * my + vu2 * w10 + vv2 * w11 + vn2 * w12
                vr22 = vmc2 * mz + vu2 * w20 + vv2 * w21 + vn2 * w22

            # v_RS_w = R_cw^T @ [vu, vv, vn]
            vw00 = R00 * vu0 + R10 * vu1 + R20 * vu2
            vw10 = R01 * vu0 + R11 * vu1 + R21 * vu2
            vw20 = R02 * vu0 + R12 * vu1 + R22 * vu2

            vw01 = R00 * vv0 + R10 * vv1 + R20 * vv2
            vw11 = R01 * vv0 + R11 * vv1 + R21 * vv2
            vw21 = R02 * vv0 + R12 * vv1 + R22 * vv2

            vw02 = R00 * vn0 + R10 * vn1 + R20 * vn2
            vw12 = R01 * vn0 + R11 * vn1 + R21 * vn2
            vw22 = R02 * vn0 + R12 * vn1 + R22 * vn2

            # 5. v_scales & v_R_q
            gsx = vw00 * rq00 + vw10 * rq10 + vw20 * rq20
            gsy = vw01 * rq01 + vw11 * rq11 + vw21 * rq21

            gr00 = vw00 * sx
            gr10 = vw10 * sx
            gr20 = vw20 * sx
            gr01 = vw01 * sy
            gr11 = vw11 * sy
            gr21 = vw21 * sy
            gr02 = vw02
            gr12 = vw12
            gr22 = vw22

            # 6. v_R_q -> v_quat (unit-norm Jacobian)
            gw = cute.Float32(2.0) * (
                -z * gr01 + y * gr02 + z * gr10 - x * gr12 - y * gr20 + x * gr21
            )
            gx = cute.Float32(2.0) * (
                y * gr01
                + z * gr02
                + y * gr10
                - cute.Float32(2.0) * x * gr11
                - w * gr12
                + z * gr20
                + w * gr21
                - cute.Float32(2.0) * x * gr22
            )
            gy = cute.Float32(2.0) * (
                -cute.Float32(2.0) * y * gr00
                + x * gr01
                + w * gr02
                + x * gr10
                + z * gr12
                - w * gr20
                + z * gr21
                - cute.Float32(2.0) * y * gr22
            )
            gz = cute.Float32(2.0) * (
                -cute.Float32(2.0) * z * gr00
                - w * gr01
                + x * gr02
                + w * gr10
                - cute.Float32(2.0) * z * gr11
                + y * gr12
                + x * gr20
                + y * gr21
            )
            dot_gq = gw * w + gx * x + gy * y + gz * z
            gqw = (gw - dot_gq * w) * q_inv
            gqx = (gx - dot_gq * x) * q_inv
            gqy = (gy - dot_gq * y) * q_inv
            gqz = (gz - dot_gq * z) * q_inv

            if cutlass.const_expr(single_cam):
                g_means[bn * 3] = gmx
                g_means[bn * 3 + 1] = gmy
                g_means[bn * 3 + 2] = gmz
                g_quats[bn * 4] = gqw
                g_quats[bn * 4 + 1] = gqx
                g_quats[bn * 4 + 2] = gqy
                g_quats[bn * 4 + 3] = gqz
                g_scales[bn * 3] = gsx
                g_scales[bn * 3 + 1] = gsy
                g_scales[bn * 3 + 2] = cute.Float32(0.0)
            else:
                cute.arch.atomic_add(g_means.iterator + bn * 3, gmx)
                cute.arch.atomic_add(g_means.iterator + bn * 3 + 1, gmy)
                cute.arch.atomic_add(g_means.iterator + bn * 3 + 2, gmz)
                cute.arch.atomic_add(g_quats.iterator + bn * 4, gqw)
                cute.arch.atomic_add(g_quats.iterator + bn * 4 + 1, gqx)
                cute.arch.atomic_add(g_quats.iterator + bn * 4 + 2, gqy)
                cute.arch.atomic_add(g_quats.iterator + bn * 4 + 3, gqz)
                cute.arch.atomic_add(g_scales.iterator + bn * 3, gsx)
                cute.arch.atomic_add(g_scales.iterator + bn * 3 + 1, gsy)
        else:
            if cutlass.const_expr((not packed) and single_cam):
                z0 = cute.Float32(0.0)
                g_means[bn * 3] = z0
                g_means[bn * 3 + 1] = z0
                g_means[bn * 3 + 2] = z0
                g_quats[bn * 4] = z0
                g_quats[bn * 4 + 1] = z0
                g_quats[bn * 4 + 2] = z0
                g_quats[bn * 4 + 3] = z0
                g_scales[bn * 3] = z0
                g_scales[bn * 3 + 1] = z0
                g_scales[bn * 3 + 2] = z0

    # 2-level warp + SMEM block reduction for g_viewmats (256x fewer atomics)
    if cutlass.const_expr(compute_cam_grad):
        if same_bc:
            vr00 = _warp_sum(vr00)
            vr01 = _warp_sum(vr01)
            vr02 = _warp_sum(vr02)
            vt0 = _warp_sum(vt0)
            vr10 = _warp_sum(vr10)
            vr11 = _warp_sum(vr11)
            vr12 = _warp_sum(vr12)
            vt1 = _warp_sum(vt1)
            vr20 = _warp_sum(vr20)
            vr21 = _warp_sum(vr21)
            vr22 = _warp_sum(vr22)
            vt2 = _warp_sum(vt2)
            if lane == 0:
                wb = warp * 12
                s_vm[wb] = vr00
                s_vm[wb + 1] = vr01
                s_vm[wb + 2] = vr02
                s_vm[wb + 3] = vt0
                s_vm[wb + 4] = vr10
                s_vm[wb + 5] = vr11
                s_vm[wb + 6] = vr12
                s_vm[wb + 7] = vt1
                s_vm[wb + 8] = vr20
                s_vm[wb + 9] = vr21
                s_vm[wb + 10] = vr22
                s_vm[wb + 11] = vt2
            cute.arch.sync_threads()
            if tid < 12:
                acc = cute.Float32(0.0)
                for w_i in cutlass.range_constexpr(8):
                    acc += s_vm[w_i * 12 + tid]
                if acc != 0.0:
                    cute.arch.atomic_add(g_viewmats.iterator + first_bc * 16 + tid, acc)
        else:
            if active:
                cute.arch.atomic_add(g_viewmats.iterator + vm_b, vr00)
                cute.arch.atomic_add(g_viewmats.iterator + vm_b + 1, vr01)
                cute.arch.atomic_add(g_viewmats.iterator + vm_b + 2, vr02)
                cute.arch.atomic_add(g_viewmats.iterator + vm_b + 3, vt0)
                cute.arch.atomic_add(g_viewmats.iterator + vm_b + 4, vr10)
                cute.arch.atomic_add(g_viewmats.iterator + vm_b + 5, vr11)
                cute.arch.atomic_add(g_viewmats.iterator + vm_b + 6, vr12)
                cute.arch.atomic_add(g_viewmats.iterator + vm_b + 7, vt1)
                cute.arch.atomic_add(g_viewmats.iterator + vm_b + 8, vr20)
                cute.arch.atomic_add(g_viewmats.iterator + vm_b + 9, vr21)
                cute.arch.atomic_add(g_viewmats.iterator + vm_b + 10, vr22)
                cute.arch.atomic_add(g_viewmats.iterator + vm_b + 11, vt2)


@cute.jit
def launch_proj_2dgs_fwd(
    stream: cuda.CUstream,
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    viewmats: cute.Tensor,
    Ks: cute.Tensor,
    in_vis: cute.Tensor,
    in_slots: cute.Tensor,
    out_vis: cute.Tensor,
    out_b: cute.Tensor,
    out_c: cute.Tensor,
    out_g: cute.Tensor,
    out_radii: cute.Tensor,
    out_means2d: cute.Tensor,
    out_depths: cute.Tensor,
    out_rt: cute.Tensor,
    out_normals: cute.Tensor,
    *,
    n_total: int,
    n_cams: int,
    n_gauss: int,
    width: int,
    height: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    packed_mode: cutlass.Constexpr,
):
    if n_total > 0:
        _proj_2dgs_fwd_kernel(
            means,
            quats,
            scales,
            viewmats,
            Ks,
            in_vis,
            in_slots,
            out_vis,
            out_b,
            out_c,
            out_g,
            out_radii,
            out_means2d,
            out_depths,
            out_rt,
            out_normals,
            n_total,
            n_cams,
            n_gauss,
            width,
            height,
            near_plane,
            far_plane,
            radius_clip,
            packed_mode,
        ).launch(grid=[(n_total + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@cute.kernel
def _zero_proj2d_grads_kernel(
    g_means: cute.Tensor,
    g_quats: cute.Tensor,
    g_scales: cute.Tensor,
    g_viewmats: cute.Tensor,
    bn_count: int,
    bc_count: int,
    zero_geom: cutlass.Constexpr,
    compute_cam_grad: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    z = cute.Float32(0.0)
    if cutlass.const_expr(zero_geom):
        _zero_vec4(g_means, bn_count * 3, i, z)
        _zero_vec4(g_quats, bn_count * 4, i, z)
        _zero_vec4(g_scales, bn_count * 3, i, z)
    if cutlass.const_expr(compute_cam_grad):
        _zero_vec4(g_viewmats, bc_count * 16, i, z)
    elif i == 0:
        g_viewmats[0] = z


@cute.jit
def launch_proj_2dgs_bwd(
    stream: cuda.CUstream,
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    viewmats: cute.Tensor,
    Ks: cute.Tensor,
    b_ids: cute.Tensor,
    c_ids: cute.Tensor,
    g_ids: cute.Tensor,
    radii: cute.Tensor,
    ray_transforms: cute.Tensor,
    means2d: cute.Tensor,
    v_means2d: cute.Tensor,
    v_depths: cute.Tensor,
    v_rt: cute.Tensor,
    v_normals: cute.Tensor,
    g_means: cute.Tensor,
    g_quats: cute.Tensor,
    g_scales: cute.Tensor,
    g_viewmats: cute.Tensor,
    *,
    n_total: int,
    bn_count: int,
    bc_count: int,
    n_cams: int,
    n_gauss: int,
    single_cam: cutlass.Constexpr,
    compute_cam_grad: cutlass.Constexpr,
    packed: cutlass.Constexpr,
):
    zero_geom: cutlass.Constexpr = packed or not single_cam
    if cutlass.const_expr(zero_geom or compute_cam_grad) or n_total == 0:
        max_z = 1
        if cutlass.const_expr(zero_geom):
            max_z = max(max_z, bn_count * 4)
        if cutlass.const_expr(compute_cam_grad):
            max_z = max(max_z, bc_count * 16)
        z_vec4 = (max_z + 3) // 4
        _zero_proj2d_grads_kernel(
            g_means,
            g_quats,
            g_scales,
            g_viewmats,
            bn_count,
            bc_count,
            zero_geom,
            compute_cam_grad,
        ).launch(grid=[(z_vec4 + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
    if n_total > 0:
        _proj_2dgs_bwd_kernel(
            means,
            quats,
            scales,
            viewmats,
            Ks,
            b_ids,
            c_ids,
            g_ids,
            radii,
            ray_transforms,
            means2d,
            v_means2d,
            v_depths,
            v_rt,
            v_normals,
            g_means,
            g_quats,
            g_scales,
            g_viewmats,
            n_total,
            n_cams,
            n_gauss,
            single_cam,
            compute_cam_grad,
            packed,
        ).launch(grid=[(n_total + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_proj_2dgs_fwd_call(
    n_total: int,
    n_cams: int,
    n_gauss: int,
    width: int,
    height: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    packed_mode: int = 0,
    out_n: int = 0,
):
    from cutlass.jax import cutlass_call

    n_o = n_total if packed_mode == 0 else max(out_n, 1)
    vis_n = n_total if packed_mode == 1 else 1
    bcg_n = n_o if packed_mode == 2 else 1
    geom_n = 1 if packed_mode == 1 else n_o
    return cutlass_call(
        launch_proj_2dgs_fwd,
        compile_key=launch_proj_2dgs_fwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((vis_n,), jnp.int8),
            jax.ShapeDtypeStruct((bcg_n,), jnp.int32),
            jax.ShapeDtypeStruct((bcg_n,), jnp.int32),
            jax.ShapeDtypeStruct((bcg_n,), jnp.int32),
            jax.ShapeDtypeStruct((geom_n * 2,), jnp.int32),
            jax.ShapeDtypeStruct((geom_n * 2,), jnp.float32),
            jax.ShapeDtypeStruct((geom_n,), jnp.float32),
            jax.ShapeDtypeStruct((geom_n * 9,), jnp.float32),
            jax.ShapeDtypeStruct((geom_n * 3,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_total=n_total,
        n_cams=n_cams,
        n_gauss=n_gauss,
        width=width,
        height=height,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        packed_mode=packed_mode,
    )


@functools.lru_cache(maxsize=256)
def _get_proj_2dgs_bwd_call(
    n_total: int,
    bn_count: int,
    bc_count: int,
    n_cams: int,
    n_gauss: int,
    single_cam: bool,
    compute_cam_grad: bool,
    packed: bool = False,
):
    from cutlass.jax import cutlass_call

    gvm_alloc = bc_count * 16 if compute_cam_grad else 1
    return cutlass_call(
        launch_proj_2dgs_bwd,
        compile_key=launch_proj_2dgs_bwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((bn_count * 3,), jnp.float32),
            jax.ShapeDtypeStruct((bn_count * 4,), jnp.float32),
            jax.ShapeDtypeStruct((bn_count * 3,), jnp.float32),
            jax.ShapeDtypeStruct((gvm_alloc,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_total=n_total,
        bn_count=bn_count,
        bc_count=bc_count,
        n_cams=n_cams,
        n_gauss=n_gauss,
        single_cam=single_cam,
        compute_cam_grad=compute_cam_grad,
        packed=packed,
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=(5, 6, 7, 8, 9, 10, 11, 12, 13))
@vary_outputs
def _proj_2dgs_cute_op(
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
    n_total = B * C * N
    fwd = _get_proj_2dgs_fwd_call(
        n_total, C, N, width, height, near_plane, far_plane, radius_clip, 0, n_total
    )
    d_i8 = jnp.zeros((1,), dtype=jnp.int8)
    d_i32 = jnp.zeros((1,), dtype=jnp.int32)
    _, _, _, _, radii, m2d, depths, rt, normals = fwd(m_f, q_f, s_f, vm_f, k_f, d_i8, d_i32)
    return radii, m2d, depths, rt, normals


def _proj_2dgs_cute_fwd(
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
    out = _proj_2dgs_cute_op(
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
    )
    radii, m2d, _, rt, _ = out
    return out, (m_f, q_f, s_f, vm_f, k_f, radii, rt, m2d)


def _proj_2dgs_cute_bwd(
    B, C, N, width, height, near_plane, far_plane, radius_clip, compute_cam_grad, res, g_out
):
    del width, height, near_plane, far_plane, radius_clip
    m_f, q_f, s_f, vm_f, k_f, radii, rt, m2d = res
    _, v_m2d, v_dep, v_rt, v_nor = g_out
    n_total = B * C * N
    bwd = _get_proj_2dgs_bwd_call(
        n_total, max(B * N, 1), max(B * C, 1), C, N, C == 1, compute_cam_grad, False
    )
    d_i32 = jnp.zeros((1,), dtype=jnp.int32)
    gm, gq, gs, gvm = bwd(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        d_i32,
        d_i32,
        d_i32,
        radii,
        rt,
        m2d,
        v_m2d.astype(jnp.float32).reshape(-1),
        v_dep.astype(jnp.float32).reshape(-1),
        v_rt.astype(jnp.float32).reshape(-1),
        v_nor.astype(jnp.float32).reshape(-1),
    )
    gvm_ret = gvm if compute_cam_grad else jnp.zeros_like(vm_f)
    return gm, gq, gs, gvm_ret, jnp.zeros_like(k_f)


_proj_2dgs_cute_op.defvjp(vma_fwd(_proj_2dgs_cute_fwd), vma_bwd(_proj_2dgs_cute_bwd))


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(7, 17)))
@vary_outputs
def _proj_2dgs_packed_op(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    vis_a,
    slots_a,
    B: int,
    C: int,
    N: int,
    width: int,
    height: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    nnz: int,
    compute_cam_grad: bool,
):
    del compute_cam_grad
    n_total = B * C * N
    alloc_nnz = _bucket_pairs(nnz)
    fwd = _get_proj_2dgs_fwd_call(
        n_total, C, N, width, height, near_plane, far_plane, radius_clip, 2, alloc_nnz
    )
    _, b_ids, c_ids, g_ids, radii, m2d, depths, rt, normals = fwd(
        m_f, q_f, s_f, vm_f, k_f, vis_a, slots_a
    )
    return (
        b_ids[:nnz],
        c_ids[:nnz],
        g_ids[:nnz],
        radii[: nnz * 2],
        m2d[: nnz * 2],
        depths[:nnz],
        rt[: nnz * 9],
        normals[: nnz * 3],
    )


def _proj_2dgs_packed_fwd(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    vis_a,
    slots_a,
    B,
    C,
    N,
    width,
    height,
    near_plane,
    far_plane,
    radius_clip,
    nnz,
    compute_cam_grad,
):
    out = _proj_2dgs_packed_op(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        vis_a,
        slots_a,
        B,
        C,
        N,
        width,
        height,
        near_plane,
        far_plane,
        radius_clip,
        nnz,
        compute_cam_grad,
    )
    b_ids, c_ids, g_ids, radii, m2d, _, rt, _ = out
    return out, (m_f, q_f, s_f, vm_f, k_f, b_ids, c_ids, g_ids, radii, rt, m2d)


def _proj_2dgs_packed_bwd(
    B, C, N, width, height, near_plane, far_plane, radius_clip, nnz, compute_cam_grad, res, g_out
):
    del width, height, near_plane, far_plane, radius_clip
    m_f, q_f, s_f, vm_f, k_f, b_ids, c_ids, g_ids, radii, rt, m2d = res
    _, _, _, _, v_m2d, v_dep, v_rt, v_nor = g_out
    alloc_nnz = _bucket_pairs(nnz)
    pad = alloc_nnz - nnz
    vm2d_f = v_m2d.astype(jnp.float32).reshape(-1)
    vdep_f = v_dep.astype(jnp.float32).reshape(-1)
    vrt_f = v_rt.astype(jnp.float32).reshape(-1)
    vnor_f = v_nor.astype(jnp.float32).reshape(-1)
    if pad > 0:
        id_pad_mode = "edge" if nnz > 0 else "constant"
        b_ids = jnp.pad(b_ids, (0, pad), mode=id_pad_mode)
        c_ids = jnp.pad(c_ids, (0, pad), mode=id_pad_mode)
        g_ids = jnp.pad(g_ids, (0, pad))
        radii = jnp.pad(radii, (0, pad * 2))
        rt = jnp.pad(rt, (0, pad * 9))
        m2d = jnp.pad(m2d, (0, pad * 2))
        vm2d_f = jnp.pad(vm2d_f, (0, pad * 2))
        vdep_f = jnp.pad(vdep_f, (0, pad))
        vrt_f = jnp.pad(vrt_f, (0, pad * 9))
        vnor_f = jnp.pad(vnor_f, (0, pad * 3))
    bwd = _get_proj_2dgs_bwd_call(
        alloc_nnz, max(B * N, 1), max(B * C, 1), C, N, C == 1, compute_cam_grad, True
    )
    gm, gq, gs, gvm = bwd(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        b_ids,
        c_ids,
        g_ids,
        radii,
        rt,
        m2d,
        vm2d_f,
        vdep_f,
        vrt_f,
        vnor_f,
    )
    gvm_ret = gvm if compute_cam_grad else jnp.zeros_like(vm_f)
    return gm, gq, gs, gvm_ret, jnp.zeros_like(k_f), None, None


_proj_2dgs_packed_op.defvjp(vma_fwd(_proj_2dgs_packed_fwd), vma_bwd(_proj_2dgs_packed_bwd))


def fully_fused_projection_2dgs_cute(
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
    """CuTe GPU fused 2DGS dense or packed projection with exact analytical custom_vjp."""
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
    k_f = jax.lax.stop_gradient(
        jnp.broadcast_to(Ks, (*batch_shape, C, 3, 3)).astype(jnp.float32).reshape(-1)
    )

    if packed:
        n_total = B * C * N
        vis_call = _get_proj_2dgs_fwd_call(
            n_total,
            C,
            N,
            int(width),
            int(height),
            float(near_plane),
            float(far_plane),
            float(radius_clip),
            1,
            1,
        )
        d_i8 = jnp.zeros((1,), dtype=jnp.int8)
        d_i32 = jnp.zeros((1,), dtype=jnp.int32)
        vis_u8 = vis_call(
            jax.lax.stop_gradient(m_f),
            jax.lax.stop_gradient(q_f),
            jax.lax.stop_gradient(s_f),
            jax.lax.stop_gradient(vm_f),
            k_f,
            d_i8,
            d_i32,
        )[0]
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
        b_ids, c_ids, g_ids, radii, m2d, depths, rt, normals = _proj_2dgs_packed_op(
            m_f,
            q_f,
            s_f,
            vm_f,
            k_f,
            vis_u8,
            slots,
            B,
            C,
            N,
            int(width),
            int(height),
            float(near_plane),
            float(far_plane),
            float(radius_clip),
            nnz,
            bool(compute_cam_grad),
        )
        return (
            b_ids,
            c_ids,
            g_ids,
            indptr,
            radii.reshape(nnz, 2),
            m2d.reshape(nnz, 2),
            depths.reshape(nnz),
            rt.reshape(nnz, 3, 3),
            normals.reshape(nnz, 3),
        )

    radii, m2d, depths, rt, normals = _proj_2dgs_cute_op(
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
        radii.reshape(*out_prefix, 2),
        m2d.reshape(*out_prefix, 2),
        depths.reshape(*out_prefix),
        rt.reshape(*out_prefix, 3, 3),
        normals.reshape(*out_prefix, 3),
    )


__all__ = ["fully_fused_projection_2dgs_cute"]
