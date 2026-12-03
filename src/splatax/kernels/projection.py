"""CuTe DSL GPU Fused 3DGS Projection (pinhole & ortho) forward & backward kernels."""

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

from .._constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND, MIN_COMPENSATION
from ._common import _warp_sum, _zero_vec4
from .isect import _bucket_pairs


@cute.kernel
def _proj_3dgs_fwd_kernel(
    means: cute.Tensor,  # [B * N * 3] f32
    quats: cute.Tensor,  # [B * N * 4] f32 (or [1])
    scales: cute.Tensor,  # [B * N * 3] f32 (or [1])
    covars: cute.Tensor,  # [B * N * 6] f32 (or [1])
    viewmats: cute.Tensor,  # [B * C * 16] f32
    Ks: cute.Tensor,  # [B * C * 9] f32
    opacities: cute.Tensor,  # [B * N] f32 (or [1])
    in_vis: cute.Tensor,  # [B * C * N] i8 if packed_mode == 2 else [1]
    in_slots: cute.Tensor,  # [B * C * N] i32 if packed_mode == 2 else [1]
    out_vis: cute.Tensor,  # [B * C * N] i8 if packed_mode == 1 else [1]
    out_b: cute.Tensor,  # [nnz] i32 if packed_mode == 2 else [1]
    out_c: cute.Tensor,  # [nnz] i32 if packed_mode == 2 else [1]
    out_g: cute.Tensor,  # [nnz] i32 if packed_mode == 2 else [1]
    out_radii: cute.Tensor,  # [out_n * 2] i32
    out_means2d: cute.Tensor,  # [out_n * 2] f32
    out_depths: cute.Tensor,  # [out_n] f32
    out_conics: cute.Tensor,  # [out_n * 3] f32
    out_comps: cute.Tensor,  # [out_n] f32 (or [1])
    n_total: int,
    n_cams: int,
    n_gauss: int,
    width: int,
    height: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    use_covars: cutlass.Constexpr,
    calc_comp: cutlass.Constexpr,
    has_opa: cutlass.Constexpr,
    is_ortho: cutlass.Constexpr,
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

        # Load viewmat [4, 4]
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

        tx = R00 * mx + R01 * my + R02 * mz + t0
        ty = R10 * mx + R11 * my + R12 * mz + t1
        tz = R20 * mx + R21 * my + R22 * mz + t2

        # Early depth & raw opacity culling BEFORE loading quats/scales/covars & 90-FLOP cov math
        valid = tz >= near_plane and tz <= far_plane
        raw_opac = cute.Float32(1.0)
        if cutlass.const_expr(has_opa):
            if valid:
                raw_opac = opacities[bn]
                # Since comp <= 1.0 whenever eps2d >= 0, raw_opac < ALPHA_THRESHOLD is always culled
                if eps2d >= cute.Float32(0.0) and not (raw_opac >= cute.Float32(ALPHA_THRESHOLD)):
                    valid = False

        u2d = cute.Float32(0.0)
        v2d = cute.Float32(0.0)
        c00 = cute.Float32(0.0)
        c01 = cute.Float32(0.0)
        c11 = cute.Float32(0.0)
        inv_det = cute.Float32(0.0)
        comp = cute.Float32(1.0)
        rx = cute.Float32(0.0)
        ry = cute.Float32(0.0)

        if valid:
            # Compute symmetric world covariance (s00, s01, s02, s11, s12, s22)
            s00 = cute.Float32(0.0)
            s01 = cute.Float32(0.0)
            s02 = cute.Float32(0.0)
            s11 = cute.Float32(0.0)
            s12 = cute.Float32(0.0)
            s22 = cute.Float32(0.0)
            if cutlass.const_expr(use_covars):
                s00 = covars[bn * 6]
                s01 = covars[bn * 6 + 1]
                s02 = covars[bn * 6 + 2]
                s11 = covars[bn * 6 + 3]
                s12 = covars[bn * 6 + 4]
                s22 = covars[bn * 6 + 5]
            else:
                qw = quats[bn * 4]
                qx = quats[bn * 4 + 1]
                qy = quats[bn * 4 + 2]
                qz = quats[bn * 4 + 3]
                q_inv = cute.rsqrt(
                    cute.max(qw * qw + qx * qx + qy * qy + qz * qz, cute.Float32(1e-12))
                )
                w = qw * q_inv
                x = qx * q_inv
                y = qy * q_inv
                z = qz * q_inv
                sx = scales[bn * 3]
                sy = scales[bn * 3 + 1]
                sz = scales[bn * 3 + 2]
                m00 = (cute.Float32(1.0) - cute.Float32(2.0) * (y * y + z * z)) * sx
                m01 = cute.Float32(2.0) * (x * y - w * z) * sy
                m02 = cute.Float32(2.0) * (x * z + w * y) * sz
                m10 = cute.Float32(2.0) * (x * y + w * z) * sx
                m11 = (cute.Float32(1.0) - cute.Float32(2.0) * (x * x + z * z)) * sy
                m12 = cute.Float32(2.0) * (y * z - w * x) * sz
                m20 = cute.Float32(2.0) * (x * z - w * y) * sx
                m21 = cute.Float32(2.0) * (y * z + w * x) * sy
                m22 = (cute.Float32(1.0) - cute.Float32(2.0) * (x * x + y * y)) * sz
                s00 = m00 * m00 + m01 * m01 + m02 * m02
                s01 = m00 * m10 + m01 * m11 + m02 * m12
                s02 = m00 * m20 + m01 * m21 + m02 * m22
                s11 = m10 * m10 + m11 * m11 + m12 * m12
                s12 = m10 * m20 + m11 * m21 + m12 * m22
                s22 = m20 * m20 + m21 * m21 + m22 * m22

            # cov_c = R @ Sigma_w @ R^T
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

            k_b = bc * 9
            fx = Ks[k_b]
            fy = Ks[k_b + 4]
            cx = Ks[k_b + 2]
            cy = Ks[k_b + 5]

            j00 = cute.Float32(0.0)
            j02 = cute.Float32(0.0)
            j11 = cute.Float32(0.0)
            j12 = cute.Float32(0.0)
            if cutlass.const_expr(is_ortho):
                u2d = fx * tx + cx
                v2d = fy * ty + cy
                j00 = fx
                j11 = fy
            else:
                safe_tz = tz if cute.abs(tz) > cute.Float32(1e-8) else cute.Float32(1.0)
                rz = cute.Float32(1.0) / safe_tz
                rz2 = rz * rz
                tan_fovx = cute.Float32(0.5) * cute.Float32(width) / fx
                tan_fovy = cute.Float32(0.5) * cute.Float32(height) / fy
                lim_xp = (cute.Float32(width) - cx) / fx + cute.Float32(0.3) * tan_fovx
                lim_xn = cx / fx + cute.Float32(0.3) * tan_fovx
                lim_yp = (cute.Float32(height) - cy) / fy + cute.Float32(0.3) * tan_fovy
                lim_yn = cy / fy + cute.Float32(0.3) * tan_fovy
                tx_c = tz * cute.min(cute.max(tx * rz, -lim_xn), lim_xp)
                ty_c = tz * cute.min(cute.max(ty * rz, -lim_yn), lim_yp)
                u2d = fx * tx * rz + cx
                v2d = fy * ty * rz + cy
                j00 = fx * rz
                j02 = -fx * tx_c * rz2
                j11 = fy * rz
                j12 = -fy * ty_c * rz2

            # cov2d = J @ cov_c @ J^T
            b00 = j00 * cc00 + j02 * cc02
            b01 = j00 * cc01 + j02 * cc12
            b02 = j00 * cc02 + j02 * cc22
            b11 = j11 * cc11 + j12 * cc12
            b12 = j11 * cc12 + j12 * cc22

            v00 = b00 * j00 + b02 * j02
            v01 = b01 * j11 + b02 * j12
            v11 = b11 * j11 + b12 * j12

            det_orig = v00 * v11 - v01 * v01
            c00 = v00 + eps2d
            c01 = v01
            c11 = v11 + eps2d
            det_blur = c00 * c11 - c01 * c01

            valid = det_blur > cute.Float32(0.0)
            inv_det = cute.Float32(1.0) / det_blur if valid else cute.Float32(0.0)
            if cutlass.const_expr(calc_comp):
                ratio = det_orig * inv_det if valid else cute.Float32(0.0)
                comp = cute.sqrt(cute.max(cute.Float32(MIN_COMPENSATION * MIN_COMPENSATION), ratio))

            ext = cute.Float32(GAUSSIAN_EXTEND)
            if cutlass.const_expr(has_opa):
                opac = raw_opac
                if cutlass.const_expr(calc_comp):
                    opac = opac * comp
                if not (opac >= cute.Float32(ALPHA_THRESHOLD)):
                    valid = False
                safe_op = cute.max(opac, cute.Float32(ALPHA_THRESHOLD))
                ext = cute.min(
                    cute.Float32(GAUSSIAN_EXTEND),
                    cute.sqrt(
                        cute.Float32(2.0) * cute.log(safe_op / cute.Float32(ALPHA_THRESHOLD))
                    ),
                )

            rx = cute.ceil(ext * cute.sqrt(cute.max(c00, cute.Float32(0.0))))
            ry = cute.ceil(ext * cute.sqrt(cute.max(c11, cute.Float32(0.0))))
            if (
                (rx <= radius_clip and ry <= radius_clip)
                or (u2d + rx <= cute.Float32(0.0))
                or (u2d - rx >= cute.Float32(width))
                or (v2d + ry <= cute.Float32(0.0))
                or (v2d - ry >= cute.Float32(height))
            ):
                valid = False

        if cutlass.const_expr(packed_mode == 1):
            out_vis[idx] = cutlass.Int8(1) if valid else cutlass.Int8(0)
        elif cutlass.const_expr(packed_mode == 2):
            slot = in_slots[idx] - cutlass.Int32(1)
            out_b[slot] = b
            out_c[slot] = bc - b * n_cams
            out_g[slot] = n
            out_radii[slot * 2] = cutlass.Int32(rx)
            out_radii[slot * 2 + 1] = cutlass.Int32(ry)
            out_means2d[slot * 2] = u2d
            out_means2d[slot * 2 + 1] = v2d
            out_depths[slot] = tz
            out_conics[slot * 3] = c11 * inv_det
            out_conics[slot * 3 + 1] = -c01 * inv_det
            out_conics[slot * 3 + 2] = c00 * inv_det
            if cutlass.const_expr(calc_comp):
                out_comps[slot] = comp
        elif valid:
            out_radii[idx * 2] = cutlass.Int32(rx)
            out_radii[idx * 2 + 1] = cutlass.Int32(ry)
            out_means2d[idx * 2] = u2d
            out_means2d[idx * 2 + 1] = v2d
            out_depths[idx] = tz
            out_conics[idx * 3] = c11 * inv_det
            out_conics[idx * 3 + 1] = -c01 * inv_det
            out_conics[idx * 3 + 2] = c00 * inv_det
            if cutlass.const_expr(calc_comp):
                out_comps[idx] = comp
        else:
            out_radii[idx * 2] = cutlass.Int32(0)
            out_radii[idx * 2 + 1] = cutlass.Int32(0)
            out_means2d[idx * 2] = cute.Float32(0.0)
            out_means2d[idx * 2 + 1] = cute.Float32(0.0)
            out_depths[idx] = cute.Float32(0.0)
            out_conics[idx * 3] = cute.Float32(0.0)
            out_conics[idx * 3 + 1] = cute.Float32(0.0)
            out_conics[idx * 3 + 2] = cute.Float32(0.0)
            if cutlass.const_expr(calc_comp):
                out_comps[idx] = cute.Float32(0.0)


@cute.kernel
def _proj_3dgs_bwd_kernel(
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    covars: cute.Tensor,
    viewmats: cute.Tensor,
    Ks: cute.Tensor,
    b_ids: cute.Tensor,
    c_ids: cute.Tensor,
    g_ids: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    comps: cute.Tensor,
    v_means2d: cute.Tensor,
    v_depths: cute.Tensor,
    v_conics: cute.Tensor,
    v_comps: cute.Tensor,
    g_means: cute.Tensor,
    g_quats: cute.Tensor,
    g_scales: cute.Tensor,
    g_covars: cute.Tensor,
    g_viewmats: cute.Tensor,
    n_total: int,
    n_cams: int,
    n_gauss: int,
    width: int,
    height: int,
    eps2d: float,
    use_covars: cutlass.Constexpr,
    calc_comp: cutlass.Constexpr,
    is_ortho: cutlass.Constexpr,
    single_cam: cutlass.Constexpr,
    compute_cam_grad: cutlass.Constexpr,
    packed: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    idx = bidx * 256 + tid
    lane = tid & 31
    warp = tid >> 5

    vm_smem = SmemAllocator().allocate_tensor(
        cutlass.Float32, cute.make_layout(8 * 12 if compute_cam_grad else 1)
    )
    first_idx = bidx * 256
    last_idx = cute.min(bidx * 256 + 255, n_total - 1)
    if cutlass.const_expr(packed):
        first_bc = b_ids[first_idx] * n_cams + c_ids[first_idx]
        last_bc = b_ids[last_idx] * n_cams + c_ids[last_idx]
    else:
        first_bc = first_idx // n_gauss
        last_bc = last_idx // n_gauss
    same_bc = first_bc == last_bc

    if cutlass.const_expr(not compute_cam_grad):
        if bidx == 0 and tid == 0:
            g_viewmats[0] = cute.Float32(0.0)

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
        has_grad = False
        vu = cute.Float32(0.0)
        vv = cute.Float32(0.0)
        vtz_in = cute.Float32(0.0)
        vc0 = cute.Float32(0.0)
        vc1_in = cute.Float32(0.0)
        vc2 = cute.Float32(0.0)
        v_comp_in = cute.Float32(0.0)
        if radii[idx * 2] > 0 and radii[idx * 2 + 1] > 0:
            vu = v_means2d[idx * 2]
            vv = v_means2d[idx * 2 + 1]
            vtz_in = v_depths[idx]
            vc0 = v_conics[idx * 3]
            vc1_in = v_conics[idx * 3 + 1]
            vc2 = v_conics[idx * 3 + 2]
            if cutlass.const_expr(calc_comp):
                v_comp_in = v_comps[idx]
            grad_mag = (
                cute.abs(vu)
                + cute.abs(vv)
                + cute.abs(vtz_in)
                + cute.abs(vc0)
                + cute.abs(vc1_in)
                + cute.abs(vc2)
            )
            if cutlass.const_expr(calc_comp):
                grad_mag = grad_mag + cute.abs(v_comp_in)
            has_grad = grad_mag != cute.Float32(0.0)
        if has_grad:
            active = True
            if cutlass.const_expr(packed):
                b = b_ids[idx]
                bc = b * n_cams + c_ids[idx]
                n = g_ids[idx]
            else:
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

            tx = R00 * mx + R01 * my + R02 * mz + t0
            ty = R10 * mx + R11 * my + R12 * mz + t1
            tz = R20 * mx + R21 * my + R22 * mz + t2

            w = cute.Float32(1.0)
            x = cute.Float32(0.0)
            y = cute.Float32(0.0)
            z = cute.Float32(0.0)
            q_inv = cute.Float32(1.0)
            sx = cute.Float32(1.0)
            sy = cute.Float32(1.0)
            sz = cute.Float32(1.0)
            m00 = cute.Float32(0.0)
            m01 = cute.Float32(0.0)
            m02 = cute.Float32(0.0)
            m10 = cute.Float32(0.0)
            m11 = cute.Float32(0.0)
            m12 = cute.Float32(0.0)
            m20 = cute.Float32(0.0)
            m21 = cute.Float32(0.0)
            m22 = cute.Float32(0.0)
            s00 = cute.Float32(0.0)
            s01 = cute.Float32(0.0)
            s02 = cute.Float32(0.0)
            s11 = cute.Float32(0.0)
            s12 = cute.Float32(0.0)
            s22 = cute.Float32(0.0)

            if cutlass.const_expr(use_covars):
                s00 = covars[bn * 6]
                s01 = covars[bn * 6 + 1]
                s02 = covars[bn * 6 + 2]
                s11 = covars[bn * 6 + 3]
                s12 = covars[bn * 6 + 4]
                s22 = covars[bn * 6 + 5]
            else:
                qw = quats[bn * 4]
                qx = quats[bn * 4 + 1]
                qy = quats[bn * 4 + 2]
                qz = quats[bn * 4 + 3]
                q_inv = cute.rsqrt(
                    cute.max(qw * qw + qx * qx + qy * qy + qz * qz, cute.Float32(1e-12))
                )
                w = qw * q_inv
                x = qx * q_inv
                y = qy * q_inv
                z = qz * q_inv
                sx = scales[bn * 3]
                sy = scales[bn * 3 + 1]
                sz = scales[bn * 3 + 2]
                m00 = (cute.Float32(1.0) - cute.Float32(2.0) * (y * y + z * z)) * sx
                m01 = cute.Float32(2.0) * (x * y - w * z) * sy
                m02 = cute.Float32(2.0) * (x * z + w * y) * sz
                m10 = cute.Float32(2.0) * (x * y + w * z) * sx
                m11 = (cute.Float32(1.0) - cute.Float32(2.0) * (x * x + z * z)) * sy
                m12 = cute.Float32(2.0) * (y * z - w * x) * sz
                m20 = cute.Float32(2.0) * (x * z - w * y) * sx
                m21 = cute.Float32(2.0) * (y * z + w * x) * sy
                m22 = (cute.Float32(1.0) - cute.Float32(2.0) * (x * x + y * y)) * sz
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

            k_b = bc * 9
            fx = Ks[k_b]
            fy = Ks[k_b + 4]
            cx = Ks[k_b + 2]
            cy = Ks[k_b + 5]

            j00 = cute.Float32(0.0)
            j02 = cute.Float32(0.0)
            j11 = cute.Float32(0.0)
            j12 = cute.Float32(0.0)
            rz = cute.Float32(1.0)
            rz2 = cute.Float32(1.0)
            tx_c = tx
            ty_c = ty
            tx_in = True
            ty_in = True
            lim_xp = cute.Float32(0.0)
            lim_xn = cute.Float32(0.0)
            lim_yp = cute.Float32(0.0)
            lim_yn = cute.Float32(0.0)

            if cutlass.const_expr(is_ortho):
                j00 = fx
                j11 = fy
            else:
                safe_tz = tz if cute.abs(tz) > cute.Float32(1e-8) else cute.Float32(1.0)
                rz = cute.Float32(1.0) / safe_tz
                rz2 = rz * rz
                tan_fovx = cute.Float32(0.5) * cute.Float32(width) / fx
                tan_fovy = cute.Float32(0.5) * cute.Float32(height) / fy
                lim_xp = (cute.Float32(width) - cx) / fx + cute.Float32(0.3) * tan_fovx
                lim_xn = cx / fx + cute.Float32(0.3) * tan_fovx
                lim_yp = (cute.Float32(height) - cy) / fy + cute.Float32(0.3) * tan_fovy
                lim_yn = cy / fy + cute.Float32(0.3) * tan_fovy
                rx_ratio = tx * rz
                ry_ratio = ty * rz
                tx_in = rx_ratio >= -lim_xn and rx_ratio <= lim_xp
                ty_in = ry_ratio >= -lim_yn and ry_ratio <= lim_yp
                tx_c = tz * cute.min(cute.max(rx_ratio, -lim_xn), lim_xp)
                ty_c = tz * cute.min(cute.max(ry_ratio, -lim_yn), lim_yp)
                j00 = fx * rz
                j02 = -fx * tx_c * rz2
                j11 = fy * rz
                j12 = -fy * ty_c * rz2

            b00 = j00 * cc00 + j02 * cc02
            b01 = j00 * cc01 + j02 * cc12
            b02 = j00 * cc02 + j02 * cc22
            b11 = j11 * cc11 + j12 * cc12
            b12 = j11 * cc12 + j12 * cc22
            v00 = b00 * j00 + b02 * j02
            v01 = b01 * j11 + b02 * j12
            v11 = b11 * j11 + b12 * j12

            # 1. Backward through conics = inv(cov2d + eps2d * I)
            # For symmetric 2x2 S = cov2d + eps2d I, C = S^{-1}: dS = -C @ dC_sym @ C
            c0 = conics[idx * 3]
            c1 = conics[idx * 3 + 1]
            c2 = conics[idx * 3 + 2]
            vc1 = cute.Float32(0.5) * vc1_in
            # -C @ [[vc0, vc1], [vc1, vc2]] @ C
            t00 = c0 * vc0 + c1 * vc1
            t01 = c0 * vc1 + c1 * vc2
            t10 = c1 * vc0 + c2 * vc1
            t11 = c1 * vc1 + c2 * vc2
            v_cov2d_00 = -(t00 * c0 + t01 * c1)
            v_cov2d_01 = -(
                t00 * c1 + t01 * c2
            )  # off-diag of symmetric grad (total off-diag = 2 * v_cov2d_01)
            v_cov2d_11 = -(t10 * c1 + t11 * c2)

            if cutlass.const_expr(calc_comp):
                comp_v = comps[idx]
                v_comp = v_comp_in
                c00_b = v00 + eps2d
                c11_b = v11 + eps2d
                det_b = c00_b * c11_b - v01 * v01
                det_o = v00 * v11 - v01 * v01
                ratio = det_o / cute.max(det_b, cute.Float32(1e-12))
                if ratio > cute.Float32(
                    MIN_COMPENSATION * MIN_COMPENSATION
                ) and comp_v > cute.Float32(0.0):
                    v_ratio = cute.Float32(0.5) * v_comp / comp_v
                    inv_db = cute.Float32(1.0) / det_b
                    v_do = v_ratio * inv_db
                    v_db = -v_ratio * det_o * inv_db * inv_db
                    v_cov2d_00 += v_do * v11 + v_db * c11_b
                    v_cov2d_11 += v_do * v00 + v_db * c00_b
                    v_cov2d_01 += -(v_do + v_db) * v01

            # 2. Backward through cov2d = J @ cov_c @ J^T
            # v_cov_c = J^T @ v_cov2d @ J (symmetric)
            # v_J = 2 * v_cov2d @ J @ cov_c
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

            # v_J entries needed: vj00, vj02, vj11, vj12
            # B = J @ cov_c -> row 0 = (b00, b01, b02), row 1 = (b10, b11, b12)
            b10 = j11 * cc01 + j12 * cc02
            vj00 = cute.Float32(2.0) * (v_cov2d_00 * b00 + v_cov2d_01 * b10)
            vj02 = cute.Float32(2.0) * (v_cov2d_00 * b02 + v_cov2d_01 * b12)
            vj11 = cute.Float32(2.0) * (v_cov2d_01 * b01 + v_cov2d_11 * b11)
            vj12 = cute.Float32(2.0) * (v_cov2d_01 * b02 + v_cov2d_11 * b12)

            # 3. Backward through means2d, depths, and J -> v_mean_c = (vtx, vty, vtz)
            vtx = cute.Float32(0.0)
            vty = cute.Float32(0.0)
            vtz = vtz_in

            if cutlass.const_expr(is_ortho):
                vtx += fx * vu
                vty += fy * vv
            else:
                vtx += fx * rz * vu
                vty += fy * rz * vv
                vtz += -(fx * tx * vu + fy * ty * vv) * rz2
                # From j00 = fx*rz, j11 = fy*rz
                vtz += -(fx * vj00 + fy * vj11) * rz2
                # From j02 = -fx * tx_c * rz2, j12 = -fy * ty_c * rz2
                vtz += cute.Float32(2.0) * (fx * tx_c * vj02 + fy * ty_c * vj12) * rz2 * rz
                v_txc = -fx * rz2 * vj02
                v_tyc = -fy * rz2 * vj12
                if tx_in:
                    vtx += v_txc
                else:
                    vtz += v_txc * (tx_c * rz)
                if ty_in:
                    vty += v_tyc
                else:
                    vtz += v_tyc * (ty_c * rz)

            # 4. Backward through world_to_cam:
            # mean_c = R @ mean_w + t, cov_c = R @ cov_w @ R^T
            vmx = R00 * vtx + R10 * vty + R20 * vtz
            vmy = R01 * vtx + R11 * vty + R21 * vtz
            vmz = R02 * vtx + R12 * vty + R22 * vtz
            if cutlass.const_expr(single_cam):
                g_means[bn * 3] = vmx
                g_means[bn * 3 + 1] = vmy
                g_means[bn * 3 + 2] = vmz
            else:
                cute.arch.atomic_add(g_means.iterator + bn * 3, vmx)
                cute.arch.atomic_add(g_means.iterator + bn * 3 + 1, vmy)
                cute.arch.atomic_add(g_means.iterator + bn * 3 + 2, vmz)

            if cutlass.const_expr(compute_cam_grad):
                # v_R from mean_c + cov_c: 2 * v_cov_c @ R @ cov_w = 2 * v_cov_c @ A
                vr00 = vtx * mx + cute.Float32(2.0) * (vcc00 * a00 + vcc01 * a10 + vcc02 * a20)
                vr01 = vtx * my + cute.Float32(2.0) * (vcc00 * a01 + vcc01 * a11 + vcc02 * a21)
                vr02 = vtx * mz + cute.Float32(2.0) * (vcc00 * a02 + vcc01 * a12 + vcc02 * a22)
                vt0 = vtx
                vr10 = vty * mx + cute.Float32(2.0) * (vcc01 * a00 + vcc11 * a10 + vcc12 * a20)
                vr11 = vty * my + cute.Float32(2.0) * (vcc01 * a01 + vcc11 * a11 + vcc12 * a21)
                vr12 = vty * mz + cute.Float32(2.0) * (vcc01 * a02 + vcc11 * a12 + vcc12 * a22)
                vt1 = vty
                vr20 = vtz * mx + cute.Float32(2.0) * (vcc02 * a00 + vcc12 * a10 + vcc22 * a20)
                vr21 = vtz * my + cute.Float32(2.0) * (vcc02 * a01 + vcc12 * a11 + vcc22 * a21)
                vr22 = vtz * mz + cute.Float32(2.0) * (vcc02 * a02 + vcc12 * a12 + vcc22 * a22)
                vt2 = vtz

            # v_cov_w = R^T @ v_cov_c @ R (symmetric)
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

            if cutlass.const_expr(use_covars):
                if cutlass.const_expr(single_cam):
                    g_covars[bn * 6] = vs00
                    g_covars[bn * 6 + 1] = cute.Float32(2.0) * vs01
                    g_covars[bn * 6 + 2] = cute.Float32(2.0) * vs02
                    g_covars[bn * 6 + 3] = vs11
                    g_covars[bn * 6 + 4] = cute.Float32(2.0) * vs12
                    g_covars[bn * 6 + 5] = vs22
                else:
                    cute.arch.atomic_add(g_covars.iterator + bn * 6, vs00)
                    cute.arch.atomic_add(g_covars.iterator + bn * 6 + 1, cute.Float32(2.0) * vs01)
                    cute.arch.atomic_add(g_covars.iterator + bn * 6 + 2, cute.Float32(2.0) * vs02)
                    cute.arch.atomic_add(g_covars.iterator + bn * 6 + 3, vs11)
                    cute.arch.atomic_add(g_covars.iterator + bn * 6 + 4, cute.Float32(2.0) * vs12)
                    cute.arch.atomic_add(g_covars.iterator + bn * 6 + 5, vs22)
            else:
                # Sigma_w = M @ M^T => v_M = 2 * v_Sigma_w @ M
                vm00 = cute.Float32(2.0) * (vs00 * m00 + vs01 * m10 + vs02 * m20)
                vm01 = cute.Float32(2.0) * (vs00 * m01 + vs01 * m11 + vs02 * m21)
                vm02 = cute.Float32(2.0) * (vs00 * m02 + vs01 * m12 + vs02 * m22)
                vm10 = cute.Float32(2.0) * (vs01 * m00 + vs11 * m10 + vs12 * m20)
                vm11 = cute.Float32(2.0) * (vs01 * m01 + vs11 * m11 + vs12 * m21)
                vm12 = cute.Float32(2.0) * (vs01 * m02 + vs11 * m12 + vs12 * m22)
                vm20 = cute.Float32(2.0) * (vs02 * m00 + vs12 * m10 + vs22 * m20)
                vm21 = cute.Float32(2.0) * (vs02 * m01 + vs12 * m11 + vs22 * m21)
                vm22 = cute.Float32(2.0) * (vs02 * m02 + vs12 * m12 + vs22 * m22)

                # M = R(q) @ diag(s)
                q00 = cute.Float32(1.0) - cute.Float32(2.0) * (y * y + z * z)
                q01 = cute.Float32(2.0) * (x * y - w * z)
                q02 = cute.Float32(2.0) * (x * z + w * y)
                q10 = cute.Float32(2.0) * (x * y + w * z)
                q11 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + z * z)
                q12 = cute.Float32(2.0) * (y * z - w * x)
                q20 = cute.Float32(2.0) * (x * z - w * y)
                q21 = cute.Float32(2.0) * (y * z + w * x)
                q22 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + y * y)

                gsx = vm00 * q00 + vm10 * q10 + vm20 * q20
                gsy = vm01 * q01 + vm11 * q11 + vm21 * q21
                gsz = vm02 * q02 + vm12 * q12 + vm22 * q22

                vq00 = vm00 * sx
                vq01 = vm01 * sy
                vq02 = vm02 * sz
                vq10 = vm10 * sx
                vq11 = vm11 * sy
                vq12 = vm12 * sz
                vq20 = vm20 * sx
                vq21 = vm21 * sy
                vq22 = vm22 * sz

                vw = cute.Float32(2.0) * (
                    -z * vq01 + y * vq02 + z * vq10 - x * vq12 - y * vq20 + x * vq21
                )
                vx = cute.Float32(2.0) * (
                    y * vq01
                    + z * vq02
                    + y * vq10
                    - cute.Float32(2.0) * x * vq11
                    - w * vq12
                    + z * vq20
                    + w * vq21
                    - cute.Float32(2.0) * x * vq22
                )
                vy = cute.Float32(2.0) * (
                    -cute.Float32(2.0) * y * vq00
                    + x * vq01
                    + w * vq02
                    + x * vq10
                    + z * vq12
                    - w * vq20
                    + z * vq21
                    - cute.Float32(2.0) * y * vq22
                )
                vz = cute.Float32(2.0) * (
                    -cute.Float32(2.0) * z * vq00
                    - w * vq01
                    + x * vq02
                    + w * vq10
                    - cute.Float32(2.0) * z * vq11
                    + y * vq12
                    + x * vq20
                    + y * vq21
                )
                dot_vq = vw * w + vx * x + vy * y + vz * z
                gqw = (vw - dot_vq * w) * q_inv
                gqx = (vx - dot_vq * x) * q_inv
                gqy = (vy - dot_vq * y) * q_inv
                gqz = (vz - dot_vq * z) * q_inv

                if cutlass.const_expr(single_cam):
                    g_scales[bn * 3] = gsx
                    g_scales[bn * 3 + 1] = gsy
                    g_scales[bn * 3 + 2] = gsz
                    g_quats[bn * 4] = gqw
                    g_quats[bn * 4 + 1] = gqx
                    g_quats[bn * 4 + 2] = gqy
                    g_quats[bn * 4 + 3] = gqz
                else:
                    cute.arch.atomic_add(g_scales.iterator + bn * 3, gsx)
                    cute.arch.atomic_add(g_scales.iterator + bn * 3 + 1, gsy)
                    cute.arch.atomic_add(g_scales.iterator + bn * 3 + 2, gsz)
                    cute.arch.atomic_add(g_quats.iterator + bn * 4, gqw)
                    cute.arch.atomic_add(g_quats.iterator + bn * 4 + 1, gqx)
                    cute.arch.atomic_add(g_quats.iterator + bn * 4 + 2, gqy)
                    cute.arch.atomic_add(g_quats.iterator + bn * 4 + 3, gqz)
        elif cutlass.const_expr((not packed) and single_cam):
            g_means[idx * 3] = cute.Float32(0.0)
            g_means[idx * 3 + 1] = cute.Float32(0.0)
            g_means[idx * 3 + 2] = cute.Float32(0.0)
            if cutlass.const_expr(use_covars):
                for k in cutlass.range_constexpr(6):
                    g_covars[idx * 6 + k] = cute.Float32(0.0)
            else:
                g_scales[idx * 3] = cute.Float32(0.0)
                g_scales[idx * 3 + 1] = cute.Float32(0.0)
                g_scales[idx * 3 + 2] = cute.Float32(0.0)
                g_quats[idx * 4] = cute.Float32(0.0)
                g_quats[idx * 4 + 1] = cute.Float32(0.0)
                g_quats[idx * 4 + 2] = cute.Float32(0.0)
                g_quats[idx * 4 + 3] = cute.Float32(0.0)

    # Block-reduced g_viewmats accumulation (256x fewer global atomics!)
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
                w_off = warp * 12
                vm_smem[w_off] = vr00
                vm_smem[w_off + 1] = vr01
                vm_smem[w_off + 2] = vr02
                vm_smem[w_off + 3] = vt0
                vm_smem[w_off + 4] = vr10
                vm_smem[w_off + 5] = vr11
                vm_smem[w_off + 6] = vr12
                vm_smem[w_off + 7] = vt1
                vm_smem[w_off + 8] = vr20
                vm_smem[w_off + 9] = vr21
                vm_smem[w_off + 10] = vr22
                vm_smem[w_off + 11] = vt2
            cute.arch.sync_threads()
            if tid < 12:
                acc = cute.Float32(0.0)
                for w_i in cutlass.range_constexpr(8):
                    acc = acc + vm_smem[w_i * 12 + tid]
                if acc != 0.0:
                    cute.arch.atomic_add(g_viewmats.iterator + first_bc * 16 + tid, acc)
        elif active:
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
def launch_proj_3dgs_fwd(
    stream: cuda.CUstream,
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    covars: cute.Tensor,
    viewmats: cute.Tensor,
    Ks: cute.Tensor,
    opacities: cute.Tensor,
    in_vis: cute.Tensor,
    in_slots: cute.Tensor,
    out_vis: cute.Tensor,
    out_b: cute.Tensor,
    out_c: cute.Tensor,
    out_g: cute.Tensor,
    out_radii: cute.Tensor,
    out_means2d: cute.Tensor,
    out_depths: cute.Tensor,
    out_conics: cute.Tensor,
    out_comps: cute.Tensor,
    *,
    n_total: int,
    n_cams: int,
    n_gauss: int,
    width: int,
    height: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    use_covars: cutlass.Constexpr,
    calc_comp: cutlass.Constexpr,
    has_opa: cutlass.Constexpr,
    is_ortho: cutlass.Constexpr,
    packed_mode: cutlass.Constexpr,
):
    if n_total > 0:
        _proj_3dgs_fwd_kernel(
            means,
            quats,
            scales,
            covars,
            viewmats,
            Ks,
            opacities,
            in_vis,
            in_slots,
            out_vis,
            out_b,
            out_c,
            out_g,
            out_radii,
            out_means2d,
            out_depths,
            out_conics,
            out_comps,
            n_total,
            n_cams,
            n_gauss,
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
            packed_mode,
        ).launch(grid=[(n_total + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@cute.kernel
def _zero_proj3d_grads_kernel(
    g_means: cute.Tensor,
    g_quats: cute.Tensor,
    g_scales: cute.Tensor,
    g_covars: cute.Tensor,
    g_viewmats: cute.Tensor,
    bn_count: int,
    bc_count: int,
    zero_geom: cutlass.Constexpr,
    use_covars: cutlass.Constexpr,
    compute_cam_grad: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    z = cute.Float32(0.0)
    if cutlass.const_expr(zero_geom):
        _zero_vec4(g_means, bn_count * 3, i, z)
        if cutlass.const_expr(use_covars):
            _zero_vec4(g_covars, bn_count * 6, i, z)
            if i == 0:
                g_quats[0] = z
                g_scales[0] = z
        else:
            _zero_vec4(g_quats, bn_count * 4, i, z)
            _zero_vec4(g_scales, bn_count * 3, i, z)
            if i == 0:
                g_covars[0] = z
    else:
        if i == 0:
            if cutlass.const_expr(use_covars):
                g_quats[0] = z
                g_scales[0] = z
            else:
                g_covars[0] = z
    if cutlass.const_expr(compute_cam_grad):
        _zero_vec4(g_viewmats, bc_count * 16, i, z)
    elif i == 0:
        g_viewmats[0] = z


@cute.jit
def launch_proj_3dgs_bwd(
    stream: cuda.CUstream,
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    covars: cute.Tensor,
    viewmats: cute.Tensor,
    Ks: cute.Tensor,
    b_ids: cute.Tensor,
    c_ids: cute.Tensor,
    g_ids: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    comps: cute.Tensor,
    v_means2d: cute.Tensor,
    v_depths: cute.Tensor,
    v_conics: cute.Tensor,
    v_comps: cute.Tensor,
    g_means: cute.Tensor,
    g_quats: cute.Tensor,
    g_scales: cute.Tensor,
    g_covars: cute.Tensor,
    g_viewmats: cute.Tensor,
    *,
    bn_count: int,
    bc_count: int,
    n_total: int,
    n_cams: int,
    n_gauss: int,
    width: int,
    height: int,
    eps2d: float,
    use_covars: cutlass.Constexpr,
    calc_comp: cutlass.Constexpr,
    is_ortho: cutlass.Constexpr,
    single_cam: cutlass.Constexpr,
    compute_cam_grad: cutlass.Constexpr,
    packed: cutlass.Constexpr,
):
    bn_z = max(bn_count, 1)
    bc_z = max(bc_count, 1)
    zero_geom: cutlass.Constexpr = packed or not single_cam
    max_z = 1
    if cutlass.const_expr(zero_geom):
        max_z = max(max_z, bn_z * (6 if use_covars else 4))
    if cutlass.const_expr(compute_cam_grad):
        max_z = max(max_z, bc_z * 16)
    z_vec4 = (max_z + 3) // 4
    _zero_proj3d_grads_kernel(
        g_means,
        g_quats,
        g_scales,
        g_covars,
        g_viewmats,
        bn_z,
        bc_z,
        zero_geom,
        use_covars,
        compute_cam_grad,
    ).launch(grid=[(z_vec4 + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
    if n_total > 0:
        _proj_3dgs_bwd_kernel(
            means,
            quats,
            scales,
            covars,
            viewmats,
            Ks,
            b_ids,
            c_ids,
            g_ids,
            radii,
            conics,
            comps,
            v_means2d,
            v_depths,
            v_conics,
            v_comps,
            g_means,
            g_quats,
            g_scales,
            g_covars,
            g_viewmats,
            n_total,
            n_cams,
            n_gauss,
            width,
            height,
            eps2d,
            use_covars,
            calc_comp,
            is_ortho,
            single_cam,
            compute_cam_grad,
            packed,
        ).launch(grid=[(n_total + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_proj_fwd_call(
    n_total: int,
    n_cams: int,
    n_gauss: int,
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
    out_n: int = 0,
):
    from cutlass.jax import cutlass_call

    n_o = n_total if packed_mode == 0 else max(out_n, 1)
    vis_n = n_total if packed_mode == 1 else 1
    bcg_n = n_o if packed_mode == 2 else 1
    geom_n = 1 if packed_mode == 1 else n_o
    return cutlass_call(
        launch_proj_3dgs_fwd,
        compile_key=launch_proj_3dgs_fwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((vis_n,), jnp.int8),
            jax.ShapeDtypeStruct((bcg_n,), jnp.int32),
            jax.ShapeDtypeStruct((bcg_n,), jnp.int32),
            jax.ShapeDtypeStruct((bcg_n,), jnp.int32),
            jax.ShapeDtypeStruct((geom_n * 2,), jnp.int32),
            jax.ShapeDtypeStruct((geom_n * 2,), jnp.float32),
            jax.ShapeDtypeStruct((geom_n,), jnp.float32),
            jax.ShapeDtypeStruct((geom_n * 3,), jnp.float32),
            jax.ShapeDtypeStruct((geom_n if (calc_comp and packed_mode != 1) else 1,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_total=n_total,
        n_cams=n_cams,
        n_gauss=n_gauss,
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
        packed_mode=packed_mode,
    )


@functools.lru_cache(maxsize=256)
def _get_proj_bwd_call(
    bn_count: int,
    bc_count: int,
    n_total: int,
    n_cams: int,
    n_gauss: int,
    width: int,
    height: int,
    eps2d: float,
    use_covars: bool,
    calc_comp: bool,
    is_ortho: bool,
    single_cam: bool,
    compute_cam_grad: bool,
    packed: bool = False,
):
    from cutlass.jax import cutlass_call

    bn_alloc = max(bn_count, 1)
    bc_alloc = max(bc_count, 1)
    gvm_alloc = bc_alloc * 16 if compute_cam_grad else 1
    return cutlass_call(
        launch_proj_3dgs_bwd,
        compile_key=launch_proj_3dgs_bwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((bn_alloc * 3,), jnp.float32),
            jax.ShapeDtypeStruct((bn_alloc * 4 if not use_covars else 1,), jnp.float32),
            jax.ShapeDtypeStruct((bn_alloc * 3 if not use_covars else 1,), jnp.float32),
            jax.ShapeDtypeStruct((bn_alloc * 6 if use_covars else 1,), jnp.float32),
            jax.ShapeDtypeStruct((gvm_alloc,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        bn_count=bn_count,
        bc_count=bc_count,
        n_total=n_total,
        n_cams=n_cams,
        n_gauss=n_gauss,
        width=width,
        height=height,
        eps2d=eps2d,
        use_covars=use_covars,
        calc_comp=calc_comp,
        is_ortho=is_ortho,
        single_cam=single_cam,
        compute_cam_grad=compute_cam_grad,
        packed=packed,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22),
)
def _proj_3dgs_op(
    m_a,
    q_a,
    s_a,
    cov_a,
    vm_a,
    ks_a,
    opa_a,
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
    single_cam: bool,
    n_total: int,
    compute_cam_grad: bool,
):
    del B, single_cam, compute_cam_grad
    fwd = _get_proj_fwd_call(
        n_total,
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
        0,
        n_total,
    )
    d_i8 = jnp.zeros((1,), dtype=jnp.int8)
    d_i32 = jnp.zeros((1,), dtype=jnp.int32)
    _, _, _, _, r, m2d, d, con, comp = fwd(m_a, q_a, s_a, cov_a, vm_a, ks_a, opa_a, d_i8, d_i32)
    return r, m2d, d, con, comp


def _proj_3dgs_fwd(
    m_a,
    q_a,
    s_a,
    cov_a,
    vm_a,
    ks_a,
    opa_a,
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
    single_cam,
    n_total,
    compute_cam_grad,
):
    r, m2d, d, con, comp = _proj_3dgs_op(
        m_a,
        q_a,
        s_a,
        cov_a,
        vm_a,
        ks_a,
        opa_a,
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
        single_cam,
        n_total,
        compute_cam_grad,
    )
    return (r, m2d, d, con, comp), (m_a, q_a, s_a, cov_a, vm_a, ks_a, opa_a, r, con, comp)


def _proj_3dgs_bwd(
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
    single_cam,
    n_total,
    compute_cam_grad,
    res,
    cotangents,
):
    del near_plane, far_plane, radius_clip, has_opa
    m_a, q_a, s_a, cov_a, vm_a, ks_a, opa_a, r, con, comp = res
    _vr, vm2d, vd, vcon, vcomp = cotangents
    bwd = _get_proj_bwd_call(
        B * N,
        B * C,
        n_total,
        C,
        N,
        width,
        height,
        eps2d,
        use_covars,
        calc_comp,
        is_ortho,
        single_cam,
        compute_cam_grad,
        False,
    )
    d_i32 = jnp.zeros((1,), dtype=jnp.int32)
    gm, gq, gs, gcov, gvm = bwd(
        m_a,
        q_a,
        s_a,
        cov_a,
        vm_a,
        ks_a,
        d_i32,
        d_i32,
        d_i32,
        r,
        con,
        comp,
        vm2d.astype(jnp.float32),
        vd.astype(jnp.float32),
        vcon.astype(jnp.float32),
        vcomp.astype(jnp.float32),
    )
    gq_ret = jnp.zeros_like(q_a) if use_covars else gq
    gs_ret = jnp.zeros_like(s_a) if use_covars else gs
    gcov_ret = gcov if use_covars else jnp.zeros_like(cov_a)
    gvm_ret = gvm if compute_cam_grad else jnp.zeros_like(vm_a)
    return gm, gq_ret, gs_ret, gcov_ret, gvm_ret, jnp.zeros_like(ks_a), jnp.zeros_like(opa_a)


_proj_3dgs_op.defvjp(_proj_3dgs_fwd, _proj_3dgs_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(9, 26)))
def _proj_3dgs_packed_op(
    m_a,
    q_a,
    s_a,
    cov_a,
    vm_a,
    ks_a,
    opa_a,
    vis_a,
    slots_a,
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
    single_cam: bool,
    n_total: int,
    nnz: int,
    compute_cam_grad: bool,
):
    del B, single_cam, compute_cam_grad
    alloc_nnz = _bucket_pairs(nnz)
    fwd = _get_proj_fwd_call(
        n_total,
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
        2,
        alloc_nnz,
    )
    _, b_ids, c_ids, g_ids, r, m2d, d, con, comp = fwd(
        m_a, q_a, s_a, cov_a, vm_a, ks_a, opa_a, vis_a, slots_a
    )
    return (
        b_ids[:nnz],
        c_ids[:nnz],
        g_ids[:nnz],
        r[: nnz * 2],
        m2d[: nnz * 2],
        d[:nnz],
        con[: nnz * 3],
        comp[:nnz] if calc_comp else comp,
    )


def _proj_3dgs_packed_fwd(
    m_a,
    q_a,
    s_a,
    cov_a,
    vm_a,
    ks_a,
    opa_a,
    vis_a,
    slots_a,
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
    single_cam,
    n_total,
    nnz,
    compute_cam_grad,
):
    b_ids, c_ids, g_ids, r, m2d, d, con, comp = _proj_3dgs_packed_op(
        m_a,
        q_a,
        s_a,
        cov_a,
        vm_a,
        ks_a,
        opa_a,
        vis_a,
        slots_a,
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
        single_cam,
        n_total,
        nnz,
        compute_cam_grad,
    )
    return (b_ids, c_ids, g_ids, r, m2d, d, con, comp), (
        m_a,
        q_a,
        s_a,
        cov_a,
        vm_a,
        ks_a,
        opa_a,
        b_ids,
        c_ids,
        g_ids,
        r,
        con,
        comp,
    )


def _proj_3dgs_packed_bwd(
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
    single_cam,
    n_total,
    nnz,
    compute_cam_grad,
    res,
    cotangents,
):
    del near_plane, far_plane, radius_clip, has_opa, n_total
    m_a, q_a, s_a, cov_a, vm_a, ks_a, opa_a, b_ids, c_ids, g_ids, r, con, comp = res
    _vb, _vc, _vg, _vr, vm2d, vd, vcon, vcomp = cotangents
    alloc_nnz = _bucket_pairs(nnz)
    pad = alloc_nnz - nnz
    if pad > 0:
        id_pad_mode = "edge" if nnz > 0 else "constant"
        b_ids = jnp.pad(b_ids, (0, pad), mode=id_pad_mode)
        c_ids = jnp.pad(c_ids, (0, pad), mode=id_pad_mode)
        g_ids = jnp.pad(g_ids, (0, pad))
        r = jnp.pad(r, (0, pad * 2))
        con = jnp.pad(con, (0, pad * 3))
        if calc_comp:
            comp = jnp.pad(comp, (0, pad))
            vcomp = jnp.pad(vcomp.astype(jnp.float32), (0, pad))
        vm2d = jnp.pad(vm2d.astype(jnp.float32), (0, pad * 2))
        vd = jnp.pad(vd.astype(jnp.float32), (0, pad))
        vcon = jnp.pad(vcon.astype(jnp.float32), (0, pad * 3))
    else:
        vm2d = vm2d.astype(jnp.float32)
        vd = vd.astype(jnp.float32)
        vcon = vcon.astype(jnp.float32)
        vcomp = vcomp.astype(jnp.float32)
    bwd = _get_proj_bwd_call(
        B * N,
        B * C,
        alloc_nnz,
        C,
        N,
        width,
        height,
        eps2d,
        use_covars,
        calc_comp,
        is_ortho,
        single_cam,
        compute_cam_grad,
        True,
    )
    gm, gq, gs, gcov, gvm = bwd(
        m_a,
        q_a,
        s_a,
        cov_a,
        vm_a,
        ks_a,
        b_ids,
        c_ids,
        g_ids,
        r,
        con,
        comp,
        vm2d,
        vd,
        vcon,
        vcomp,
    )
    gq_ret = jnp.zeros_like(q_a) if use_covars else gq
    gs_ret = jnp.zeros_like(s_a) if use_covars else gs
    gcov_ret = gcov if use_covars else jnp.zeros_like(cov_a)
    gvm_ret = gvm if compute_cam_grad else jnp.zeros_like(vm_a)
    return (
        gm,
        gq_ret,
        gs_ret,
        gcov_ret,
        gvm_ret,
        jnp.zeros_like(ks_a),
        jnp.zeros_like(opa_a),
        None,
        None,
    )


_proj_3dgs_packed_op.defvjp(_proj_3dgs_packed_fwd, _proj_3dgs_packed_bwd)


def fully_fused_projection_cute(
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
    """CuTe GPU fused 3DGS dense or packed projection with exact analytical custom_vjp."""
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    n_total = B * C * N
    is_ortho = camera_model == "ortho"
    use_covars = covars is not None
    has_opa = opacities is not None
    single_cam = C == 1

    if n_total == 0:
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
        out_b = (*batch_shape, C, N)
        return (
            jnp.zeros((*out_b, 2), dtype=jnp.int32),
            jnp.zeros((*out_b, 2), dtype=jnp.float32),
            jnp.zeros(out_b, dtype=jnp.float32),
            jnp.zeros((*out_b, 3), dtype=jnp.float32),
            jnp.zeros(out_b, dtype=jnp.float32) if calc_compensations else None,
        )

    means_1d = means.astype(jnp.float32).reshape(-1)
    vm_1d = viewmats.astype(jnp.float32).reshape(-1)
    ks_1d = jax.lax.stop_gradient(
        jnp.broadcast_to(Ks, (*batch_shape, C, 3, 3)).astype(jnp.float32).reshape(-1)
    )
    opa_1d = jax.lax.stop_gradient(
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_opa
        else jnp.broadcast_to(opacities, (*batch_shape, N)).astype(jnp.float32).reshape(-1)
    )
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
        cov_1d = cov6.astype(jnp.float32).reshape(-1)
        q_1d = jnp.zeros((1,), dtype=jnp.float32)
        s_1d = jnp.zeros((1,), dtype=jnp.float32)
    else:
        assert quats is not None and scales is not None
        cov_1d = jnp.zeros((1,), dtype=jnp.float32)
        q_1d = quats.astype(jnp.float32).reshape(-1)
        s_1d = scales.astype(jnp.float32).reshape(-1)

    if packed:
        vis_call = _get_proj_fwd_call(
            n_total,
            C,
            N,
            width,
            height,
            float(eps2d),
            float(near_plane),
            float(far_plane),
            float(radius_clip),
            use_covars,
            calc_compensations,
            has_opa,
            is_ortho,
            1,
            1,
        )
        d_i8 = jnp.zeros((1,), dtype=jnp.int8)
        d_i32 = jnp.zeros((1,), dtype=jnp.int32)
        vis_u8 = vis_call(
            jax.lax.stop_gradient(means_1d),
            jax.lax.stop_gradient(q_1d),
            jax.lax.stop_gradient(s_1d),
            jax.lax.stop_gradient(cov_1d),
            jax.lax.stop_gradient(vm_1d),
            ks_1d,
            opa_1d,
            d_i8,
            d_i32,
        )[0]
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
        b_ids, c_ids, g_ids, r, m2d, d, con, comp = _proj_3dgs_packed_op(
            means_1d,
            q_1d,
            s_1d,
            cov_1d,
            vm_1d,
            ks_1d,
            opa_1d,
            vis_u8,
            slots,
            B,
            C,
            N,
            width,
            height,
            float(eps2d),
            float(near_plane),
            float(far_plane),
            float(radius_clip),
            use_covars,
            calc_compensations,
            has_opa,
            is_ortho,
            single_cam,
            n_total,
            nnz,
            bool(compute_cam_grad),
        )
        return (
            b_ids,
            c_ids,
            g_ids,
            indptr,
            r.reshape(nnz, 2),
            m2d.reshape(nnz, 2),
            d.reshape(nnz),
            con.reshape(nnz, 3),
            comp.reshape(nnz) if calc_compensations else None,
        )

    r, m2d, d, con, comp = _proj_3dgs_op(
        means_1d,
        q_1d,
        s_1d,
        cov_1d,
        vm_1d,
        ks_1d,
        opa_1d,
        B,
        C,
        N,
        width,
        height,
        float(eps2d),
        float(near_plane),
        float(far_plane),
        float(radius_clip),
        use_covars,
        calc_compensations,
        has_opa,
        is_ortho,
        single_cam,
        n_total,
        bool(compute_cam_grad),
    )
    out_b = (*batch_shape, C, N)
    return (
        r.reshape(*out_b, 2),
        m2d.reshape(*out_b, 2),
        d.reshape(*out_b),
        con.reshape(*out_b, 3),
        comp.reshape(*out_b) if calc_compensations else None,
    )


__all__ = ["fully_fused_projection_cute"]
