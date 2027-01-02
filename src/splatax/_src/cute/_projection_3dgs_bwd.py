# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL 3DGS backward projection and fused Adam kernels."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.memory import SmemAllocator

from ..constants import MIN_COMPENSATION
from . import half2
from ._adam_common import _adam_update_elem
from ._common import (
    _ld_global_v2_f32,
    _ld_global_v2_i32,
    _ld_global_v4_f32,
    _load_v4_as_f32,
    _rcp_rn,
    _sigmoid,
    _st_global_v4_f32,
    _store_v4_f32,
    _warp_sum,
    _zero_vec4,
)
from ._projection_3dgs_fwd import _conic_dot, _cov_from_rot_scale, _quat_to_rot_unit


@cute.kernel
def _proj_3dgs_bwd_kernel(
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    covars: cute.Tensor,
    viewmats: cute.Tensor,
    Ks: cute.Tensor,
    opa_in: cute.Tensor,
    radii: cute.Tensor,  # [n_total * 2] i32 or vis_words [B * C * n_vis_words] i32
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
    g_opa: cute.Tensor,
    n_cams: int,
    n_gauss: int,
    n_vis_words: int,
    width: int,
    height: int,
    eps2d: float,
    use_covars: cutlass.Constexpr,
    calc_comp: cutlass.Constexpr,
    is_ortho: cutlass.Constexpr,
    single_cam: cutlass.Constexpr,
    compute_cam_grad: cutlass.Constexpr,
    has_m2d_grad: cutlass.Constexpr,
    has_dep_grad: cutlass.Constexpr,
    has_con_grad: cutlass.Constexpr,
    has_cmp_grad: cutlass.Constexpr,
    visible_only: cutlass.Constexpr,
    fuse_activations: cutlass.Constexpr,
    fuse_comp_opa: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5

    vm_smem = SmemAllocator().allocate_tensor(
        cutlass.Float32, cute.make_layout(8 * 12 if compute_cam_grad else 1)
    )
    n = bidx * 256 + tid

    if bidx == 0 and bidy == 0 and tid == 0:
        z0_init = cute.Float32(0.0)
        if cutlass.const_expr(not compute_cam_grad):
            g_viewmats[0] = z0_init
        if cutlass.const_expr(not fuse_comp_opa):
            g_opa[0] = z0_init
        if cutlass.const_expr(single_cam):
            if cutlass.const_expr(use_covars):
                g_quats[0] = z0_init
                g_scales[0] = z0_init
            else:
                g_covars[0] = z0_init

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

    if n < n_gauss:
        bc = bidy
        b = bc // n_cams
        idx = bc * n_gauss + n
        bn = b * n_gauss + n

        if cutlass.const_expr(has_vis_words):
            word = cutlass.Uint32(radii[bc * n_vis_words + (n >> 5)])
            vis = ((word >> cutlass.Uint32(n & 31)) & cutlass.Uint32(1)) != cutlass.Uint32(0)
        else:
            rx_r, ry_r = _ld_global_v2_i32(radii.iterator + idx * 2)
            vis = rx_r > 0 and ry_r > 0

        has_grad = False
        vu = cute.Float32(0.0)
        vv = cute.Float32(0.0)
        vtz_in = cute.Float32(0.0)
        vc0 = cute.Float32(0.0)
        vc1_in = cute.Float32(0.0)
        vc2 = cute.Float32(0.0)
        v_comp_in = cute.Float32(0.0)
        eff_cmp: cutlass.Constexpr = calc_comp and has_cmp_grad
        if vis:
            grad_mag = cute.Float32(0.0)
            if cutlass.const_expr(has_m2d_grad):
                vu, vv = _ld_global_v2_f32(v_means2d.iterator + idx * 2)
                grad_mag = grad_mag + cute.abs(vu) + cute.abs(vv)
            if cutlass.const_expr(has_dep_grad):
                vtz_in = v_depths[idx]
                grad_mag = grad_mag + cute.abs(vtz_in)
            if cutlass.const_expr(has_con_grad):
                vc0 = v_conics[idx * 3]
                vc1_in = v_conics[idx * 3 + 1]
                vc2 = v_conics[idx * 3 + 2]
                grad_mag = grad_mag + cute.abs(vc0) + cute.abs(vc1_in) + cute.abs(vc2)
            if cutlass.const_expr(eff_cmp):
                v_comp_in = v_comps[idx]
                grad_mag = grad_mag + cute.abs(v_comp_in)
            has_grad = grad_mag != cute.Float32(0.0)

        if has_grad:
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
                qw, qx, qy, qz = _ld_global_v4_f32(quats.iterator + bn * 4)
                q_inv = cute.rsqrt(
                    cute.max(qw * qw + qx * qx + qy * qy + qz * qz, cute.Float32(1e-12))
                )
                w, x, y, z = qw * q_inv, qx * q_inv, qy * q_inv, qz * q_inv
                sx = scales[bn * 3]
                sy = scales[bn * 3 + 1]
                sz = scales[bn * 3 + 2]
                if cutlass.const_expr(fuse_activations):
                    sx = cute.exp(sx)
                    sy = cute.exp(sy)
                    sz = cute.exp(sz)
                q00, q01, q02, q10, q11, q12, q20, q21, q22 = _quat_to_rot_unit(w, x, y, z)
                s00, s01, s02, s11, s12, s22 = _cov_from_rot_scale(
                    q00, q01, q02, q10, q11, q12, q20, q21, q22, sx, sy, sz
                )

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

            if cutlass.const_expr(is_ortho):
                j00 = fx
                j11 = fy
            else:
                safe_tz = tz if cute.abs(tz) > cute.Float32(1e-8) else cute.Float32(1.0)
                rz = _rcp_rn(safe_tz)
                rz2 = rz * rz
                inv_fx = _rcp_rn(fx)
                inv_fy = _rcp_rn(fy)
                tan_fovx = cute.Float32(0.5) * cute.Float32(width) * inv_fx
                tan_fovy = cute.Float32(0.5) * cute.Float32(height) * inv_fy
                lim_xp = (cute.Float32(width) - cx) * inv_fx + cute.Float32(0.3) * tan_fovx
                lim_xn = cx * inv_fx + cute.Float32(0.3) * tan_fovx
                lim_yp = (cute.Float32(height) - cy) * inv_fy + cute.Float32(0.3) * tan_fovy
                lim_yn = cy * inv_fy + cute.Float32(0.3) * tan_fovy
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
            b10 = j11 * cc01 + j12 * cc02
            b11 = j11 * cc11 + j12 * cc12
            b12 = j11 * cc12 + j12 * cc22

            # 1. Backward through conics = inv(cov2d + eps2d * I)
            c0 = conics[idx * 3]
            c1 = conics[idx * 3 + 1]
            c2 = conics[idx * 3 + 2]
            vc1 = cute.Float32(0.5) * vc1_in
            t00 = _conic_dot(c0, vc0, c1, vc1, True)
            t01 = _conic_dot(c0, vc1, c1, vc2, True)
            t10 = _conic_dot(c1, vc0, c2, vc1, True)
            t11 = _conic_dot(c1, vc1, c2, vc2, True)
            v_cov2d_00 = -_conic_dot(t00, c0, t01, c1, True)
            v_cov2d_01 = -_conic_dot(t00, c1, t01, c2, True)
            v_cov2d_11 = -_conic_dot(t10, c1, t11, c2, True)

            if cutlass.const_expr(eff_cmp):
                v00 = b00 * j00 + b02 * j02
                v01 = b01 * j11 + b02 * j12
                v11 = b11 * j11 + b12 * j12
                c00_b = v00 + eps2d
                c11_b = v11 + eps2d
                det_b = c00_b * c11_b - v01 * v01
                det_o = v00 * v11 - v01 * v01
                ratio = det_o / cute.max(det_b, cute.Float32(1e-12))
                c_mc2 = cute.Float32(MIN_COMPENSATION * MIN_COMPENSATION)
                if cutlass.const_expr(fuse_comp_opa):
                    comp_v = cute.sqrt(cute.max(ratio, c_mc2))
                    sig_op = _sigmoid(opa_in[bn])
                    v_comp_eff = v_comp_in * sig_op
                    if cutlass.const_expr(single_cam):
                        g_opa[bn] = v_comp_in * comp_v
                    else:
                        cute.arch.atomic_add(g_opa.iterator + bn, v_comp_in * comp_v)
                else:
                    comp_v = comps[idx]
                    v_comp_eff = v_comp_in
                if ratio > c_mc2 and comp_v > cute.Float32(0.0):
                    v_ratio = cute.Float32(0.5) * v_comp_eff / comp_v
                    inv_db = cute.Float32(1.0) / det_b
                    v_do = v_ratio * inv_db
                    v_db = -v_ratio * det_o * inv_db * inv_db
                    v_cov2d_00 += v_do * v11 + v_db * c11_b
                    v_cov2d_11 += v_do * v00 + v_db * c00_b
                    v_cov2d_01 += -(v_do + v_db) * v01

            # 2. Backward through cov2d = J @ cov_c @ J^T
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
                vtz += -(fx * vj00 + fy * vj11) * rz2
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

            # 4. Backward through world_to_cam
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
                q00, q01, q02, q10, q11, q12, q20, q21, q22 = _quat_to_rot_unit(w, x, y, z)
                # Column-wise wq = vs @ Q avoids holding M (9 regs) alongside Q (9 regs).
                wq00 = vs00 * q00 + vs01 * q10 + vs02 * q20
                wq10 = vs01 * q00 + vs11 * q10 + vs12 * q20
                wq20 = vs02 * q00 + vs12 * q10 + vs22 * q20
                s2x = cute.Float32(2.0) * sx
                gsx = s2x * (wq00 * q00 + wq10 * q10 + wq20 * q20)
                s2x2 = s2x * sx
                vq00, vq10, vq20 = s2x2 * wq00, s2x2 * wq10, s2x2 * wq20

                wq01 = vs00 * q01 + vs01 * q11 + vs02 * q21
                wq11 = vs01 * q01 + vs11 * q11 + vs12 * q21
                wq21 = vs02 * q01 + vs12 * q11 + vs22 * q21
                s2y = cute.Float32(2.0) * sy
                gsy = s2y * (wq01 * q01 + wq11 * q11 + wq21 * q21)
                s2y2 = s2y * sy
                vq01, vq11, vq21 = s2y2 * wq01, s2y2 * wq11, s2y2 * wq21

                wq02 = vs00 * q02 + vs01 * q12 + vs02 * q22
                wq12 = vs01 * q02 + vs11 * q12 + vs12 * q22
                wq22 = vs02 * q02 + vs12 * q12 + vs22 * q22
                s2z = cute.Float32(2.0) * sz
                gsz = s2z * (wq02 * q02 + wq12 * q12 + wq22 * q22)
                s2z2 = s2z * sz
                vq02, vq12, vq22 = s2z2 * wq02, s2z2 * wq12, s2z2 * wq22

                vw = cute.Float32(2.0) * (x * (vq21 - vq12) + y * (vq02 - vq20) + z * (vq10 - vq01))
                vx = cute.Float32(2.0) * (
                    cute.Float32(-2.0) * x * (vq11 + vq22)
                    + y * (vq01 + vq10)
                    + z * (vq02 + vq20)
                    + w * (vq21 - vq12)
                )
                vy = cute.Float32(2.0) * (
                    cute.Float32(-2.0) * y * (vq00 + vq22)
                    + x * (vq01 + vq10)
                    + z * (vq12 + vq21)
                    + w * (vq02 - vq20)
                )
                vz = cute.Float32(2.0) * (
                    cute.Float32(-2.0) * z * (vq00 + vq11)
                    + x * (vq02 + vq20)
                    + y * (vq12 + vq21)
                    + w * (vq10 - vq01)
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
                    _st_global_v4_f32(g_quats.iterator + bn * 4, gqw, gqx, gqy, gqz)
                else:
                    cute.arch.atomic_add(g_scales.iterator + bn * 3, gsx)
                    cute.arch.atomic_add(g_scales.iterator + bn * 3 + 1, gsy)
                    cute.arch.atomic_add(g_scales.iterator + bn * 3 + 2, gsz)
                    cute.arch.atomic_add(g_quats.iterator + bn * 4, gqw)
                    cute.arch.atomic_add(g_quats.iterator + bn * 4 + 1, gqx)
                    cute.arch.atomic_add(g_quats.iterator + bn * 4 + 2, gqy)
                    cute.arch.atomic_add(g_quats.iterator + bn * 4 + 3, gqz)

            if cutlass.const_expr(compute_cam_grad):
                # vcc @ (R @ Sigma) = P^T @ Sigma (avoids keeping A = R @ Sigma live).
                vr00 = vtx * mx + cute.Float32(2.0) * (p00 * s00 + p10 * s01 + p20 * s02)
                vr01 = vtx * my + cute.Float32(2.0) * (p00 * s01 + p10 * s11 + p20 * s12)
                vr02 = vtx * mz + cute.Float32(2.0) * (p00 * s02 + p10 * s12 + p20 * s22)
                vt0 = vtx
                vr10 = vty * mx + cute.Float32(2.0) * (p01 * s00 + p11 * s01 + p21 * s02)
                vr11 = vty * my + cute.Float32(2.0) * (p01 * s01 + p11 * s11 + p21 * s12)
                vr12 = vty * mz + cute.Float32(2.0) * (p01 * s02 + p11 * s12 + p21 * s22)
                vt1 = vty
                vr20 = vtz * mx + cute.Float32(2.0) * (p02 * s00 + p12 * s01 + p22 * s02)
                vr21 = vtz * my + cute.Float32(2.0) * (p02 * s01 + p12 * s11 + p22 * s12)
                vr22 = vtz * mz + cute.Float32(2.0) * (p02 * s02 + p12 * s12 + p22 * s22)
                vt2 = vtz
        elif cutlass.const_expr(single_cam):
            z0 = cute.Float32(0.0)
            if cutlass.const_expr(fuse_comp_opa):
                # Always zero unaliased opacity grad (even invisible rows for opacity_reg).
                g_opa[bn] = z0
            if cutlass.const_expr(not visible_only) or vis:
                g_means[bn * 3] = z0
                g_means[bn * 3 + 1] = z0
                g_means[bn * 3 + 2] = z0
                if cutlass.const_expr(use_covars):
                    for k in cutlass.range_constexpr(6):
                        g_covars[bn * 6 + k] = z0
                else:
                    g_scales[bn * 3] = z0
                    g_scales[bn * 3 + 1] = z0
                    g_scales[bn * 3 + 2] = z0
                    _st_global_v4_f32(g_quats.iterator + bn * 4, z0, z0, z0, z0)

    # Block-reduced g_viewmats accumulation (256x fewer global atomics!)
    if cutlass.const_expr(compute_cam_grad):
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
                cute.arch.atomic_add(g_viewmats.iterator + bidy * 16 + tid, acc)


@cute.kernel
def _zero_proj3d_grads_kernel(
    g_means: cute.Tensor,
    g_quats: cute.Tensor,
    g_scales: cute.Tensor,
    g_covars: cute.Tensor,
    g_viewmats: cute.Tensor,
    g_opa: cute.Tensor,
    bn_count: int,
    bc_count: int,
    zero_geom: cutlass.Constexpr,
    use_covars: cutlass.Constexpr,
    compute_cam_grad: cutlass.Constexpr,
    fuse_comp_opa: cutlass.Constexpr,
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
        if cutlass.const_expr(fuse_comp_opa):
            _zero_vec4(g_opa, bn_count, i, z)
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
    if cutlass.const_expr(not fuse_comp_opa) and i == 0:
        g_opa[0] = z


@cute.jit
def launch_proj_3dgs_bwd(
    stream: cuda.CUstream,
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    covars: cute.Tensor,
    viewmats: cute.Tensor,
    Ks: cute.Tensor,
    opa_in: cute.Tensor,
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
    g_opa: cute.Tensor,
    *,
    bn_count: int,
    bc_count: int,
    n_total: int,
    n_cams: int,
    n_gauss: int,
    n_vis_words: int,
    width: int,
    height: int,
    eps2d: float,
    use_covars: cutlass.Constexpr,
    calc_comp: cutlass.Constexpr,
    is_ortho: cutlass.Constexpr,
    single_cam: cutlass.Constexpr,
    compute_cam_grad: cutlass.Constexpr,
    has_m2d_grad: cutlass.Constexpr,
    has_dep_grad: cutlass.Constexpr,
    has_con_grad: cutlass.Constexpr,
    has_cmp_grad: cutlass.Constexpr,
    visible_only: cutlass.Constexpr,
    fuse_activations: cutlass.Constexpr,
    fuse_comp_opa: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
):
    bn_z = max(bn_count, 1)
    bc_z = max(bc_count, 1)
    zero_geom: cutlass.Constexpr = not single_cam
    if cutlass.const_expr(zero_geom or compute_cam_grad):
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
            g_opa,
            bn_z,
            bc_z,
            zero_geom,
            use_covars,
            compute_cam_grad,
            fuse_comp_opa,
        ).launch(grid=[(z_vec4 + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
    if n_total > 0:
        _proj_3dgs_bwd_kernel(
            means,
            quats,
            scales,
            covars,
            viewmats,
            Ks,
            opa_in,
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
            g_opa,
            n_cams,
            n_gauss,
            n_vis_words,
            width,
            height,
            eps2d,
            use_covars,
            calc_comp,
            is_ortho,
            single_cam,
            compute_cam_grad,
            has_m2d_grad,
            has_dep_grad,
            has_con_grad,
            has_cmp_grad,
            visible_only,
            fuse_activations,
            fuse_comp_opa,
            has_vis_words,
        ).launch(grid=[(n_gauss + 255) // 256, bc_count, 1], block=[256, 1, 1], stream=stream)


@cute.kernel
def _proj_3dgs_adam_kernel(
    means: cute.Tensor,
    p_quats: cute.Tensor,
    p_scales: cute.Tensor,
    m_quats: cute.Tensor,
    v_quats: cute.Tensor,
    m_scales: cute.Tensor,
    v_scales: cute.Tensor,
    viewmat: cute.Tensor,
    K: cute.Tensor,
    opa_in: cute.Tensor,
    radii: cute.Tensor,  # [C*N*2] i32 or vis_words [C*n_vis_words] i32
    conics: cute.Tensor,
    v_means2d: cute.Tensor,
    v_conics: cute.Tensor,
    v_opacities: cute.Tensor,
    lrs: cute.Tensor,
    n_active: cute.Tensor,  # and the seed of the rounding
    g_means: cute.Tensor,
    g_opa: cute.Tensor,
    n_cams: int,
    n_gauss: int,
    n_vis_words: int,
    width: int,
    height: int,
    eps2d: float,
    calc_comp: cutlass.Constexpr,
    reduce_opa: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
    has_scale_reg: cutlass.Constexpr,
    scale_reg: float,
    b1: float,
    one_m_b1: float,
    b2: float,
    one_m_b2: float,
    eps: float,
):
    """Fused multi-camera pinhole 3DGS projection backward + in-place quats/scales Adam."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    n_act = cute.min(cute.max(n_active[0], cutlass.Int32(0)), cutlass.Int32(n_gauss))
    seed = n_active[1]
    if i < n_act:
        any_vis = False
        c_v = cutlass.Int32(0)
        while c_v < n_cams and not any_vis:
            if cutlass.const_expr(has_vis_words):
                w_vis = cutlass.Uint32(radii[c_v * n_vis_words + (i >> 5)])
                any_vis = ((w_vis >> cutlass.Uint32(i & 31)) & cutlass.Uint32(1)) != cutlass.Uint32(
                    0
                )
            else:
                rx_v, ry_v = _ld_global_v2_i32(radii.iterator + (c_v * n_gauss + i) * 2)
                any_vis = rx_v > 0 and ry_v > 0
            c_v += 1

        z0 = cute.Float32(0.0)
        gqw = z0
        gqx = z0
        gqy = z0
        gqz = z0
        gsx = z0
        gsy = z0
        gsz = z0
        g_op_acc = z0

        if any_vis:
            i3 = i * 3
            mx = means[i3]
            my = means[i3 + 1]
            mz = means[i3 + 2]
            qw, qx, qy, qz = _ld_global_v4_f32(p_quats.iterator + i * 4)
            q_n2 = half2.ffma(qw, qw, half2.ffma(qx, qx, half2.ffma(qy, qy, half2.fmul(qz, qz))))
            q_inv = cute.rsqrt(cute.max(q_n2, cute.Float32(1e-12)))
            w = qw * q_inv
            x = qx * q_inv
            y = qy * q_inv
            z = qz * q_inv
            sx = cute.exp(p_scales[i3])
            sy = cute.exp(p_scales[i3 + 1])
            sz = cute.exp(p_scales[i3 + 2])
            q00, q01, q02, q10, q11, q12, q20, q21, q22 = _quat_to_rot_unit(w, x, y, z)
            s00, s01, s02, s11, s12, s22 = _cov_from_rot_scale(
                q00, q01, q02, q10, q11, q12, q20, q21, q22, sx, sy, sz
            )
            sig_op = _sigmoid(opa_in[i]) if cutlass.const_expr(calc_comp) else z0

            gm0 = z0
            gm1 = z0
            gm2 = z0
            vs00 = z0
            vs01 = z0
            vs02 = z0
            vs11 = z0
            vs12 = z0
            vs22 = z0
            any_grad = False

            c = cutlass.Int32(0)
            while c < n_cams:
                vis_c = False
                if cutlass.const_expr(has_vis_words):
                    w_vis_c = cutlass.Uint32(radii[c * n_vis_words + (i >> 5)])
                    vis_c = (
                        (w_vis_c >> cutlass.Uint32(i & 31)) & cutlass.Uint32(1)
                    ) != cutlass.Uint32(0)
                else:
                    rx_c, ry_c = _ld_global_v2_i32(radii.iterator + (c * n_gauss + i) * 2)
                    vis_c = rx_c > 0 and ry_c > 0
                if vis_c:
                    ci = c * n_gauss + i
                    ci2 = ci * 2
                    ci3 = ci * 3
                    vu, vv = _ld_global_v2_f32(v_means2d.iterator + ci2)
                    vc0 = v_conics[ci3]
                    vc1_in = v_conics[ci3 + 1]
                    vc2 = v_conics[ci3 + 2]
                    v_comp_in = (
                        v_opacities[ci] if cutlass.const_expr(calc_comp or reduce_opa) else z0
                    )
                    if cutlass.const_expr(reduce_opa and not calc_comp):
                        g_op_acc = g_op_acc + v_comp_in
                    has_any = (
                        vu != z0
                        or vv != z0
                        or vc0 != z0
                        or vc1_in != z0
                        or vc2 != z0
                        or (cutlass.const_expr(calc_comp) and v_comp_in != z0)
                    )
                    if has_any:
                        any_grad = True
                        vm_b = c * 16
                        R00 = viewmat[vm_b]
                        R01 = viewmat[vm_b + 1]
                        R02 = viewmat[vm_b + 2]
                        t0 = viewmat[vm_b + 3]
                        R10 = viewmat[vm_b + 4]
                        R11 = viewmat[vm_b + 5]
                        R12 = viewmat[vm_b + 6]
                        t1 = viewmat[vm_b + 7]
                        R20 = viewmat[vm_b + 8]
                        R21 = viewmat[vm_b + 9]
                        R22 = viewmat[vm_b + 10]
                        t2 = viewmat[vm_b + 11]

                        tx = R00 * mx + R01 * my + R02 * mz + t0
                        ty = R10 * mx + R11 * my + R12 * mz + t1
                        tz = R20 * mx + R21 * my + R22 * mz + t2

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

                        k_b = c * 9
                        fx = K[k_b]
                        fy = K[k_b + 4]
                        cx = K[k_b + 2]
                        cy = K[k_b + 5]
                        safe_tz = tz if cute.abs(tz) > cute.Float32(1e-8) else cute.Float32(1.0)
                        rz = _rcp_rn(safe_tz)
                        rz2 = rz * rz
                        inv_fx = _rcp_rn(fx)
                        inv_fy = _rcp_rn(fy)
                        tan_fovx = cute.Float32(0.5) * cute.Float32(width) * inv_fx
                        tan_fovy = cute.Float32(0.5) * cute.Float32(height) * inv_fy
                        lim_xp = (cute.Float32(width) - cx) * inv_fx + cute.Float32(0.3) * tan_fovx
                        lim_xn = cx * inv_fx + cute.Float32(0.3) * tan_fovx
                        lim_yp = (cute.Float32(height) - cy) * inv_fy + cute.Float32(0.3) * tan_fovy
                        lim_yn = cy * inv_fy + cute.Float32(0.3) * tan_fovy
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
                        b10 = j11 * cc01 + j12 * cc02
                        b11 = j11 * cc11 + j12 * cc12
                        b12 = j11 * cc12 + j12 * cc22

                        # 1. Backward through conics = inv(cov2d + eps2d * I)
                        c0 = conics[ci3]
                        c1 = conics[ci3 + 1]
                        c2 = conics[ci3 + 2]
                        vc1 = cute.Float32(0.5) * vc1_in
                        t00 = _conic_dot(c0, vc0, c1, vc1, True)
                        t01 = _conic_dot(c0, vc1, c1, vc2, True)
                        t10 = _conic_dot(c1, vc0, c2, vc1, True)
                        t11 = _conic_dot(c1, vc1, c2, vc2, True)
                        v_cov2d_00 = -_conic_dot(t00, c0, t01, c1, True)
                        v_cov2d_01 = -_conic_dot(t00, c1, t01, c2, True)
                        v_cov2d_11 = -_conic_dot(t10, c1, t11, c2, True)

                        if cutlass.const_expr(calc_comp):
                            v00 = b00 * j00 + b02 * j02
                            v01 = b01 * j11 + b02 * j12
                            v11 = b11 * j11 + b12 * j12
                            c00_b = v00 + eps2d
                            c11_b = v11 + eps2d
                            det_b = c00_b * c11_b - v01 * v01
                            det_o = v00 * v11 - v01 * v01
                            ratio = det_o / cute.max(det_b, cute.Float32(1e-12))
                            c_mc2 = cute.Float32(MIN_COMPENSATION * MIN_COMPENSATION)
                            comp_v = cute.sqrt(cute.max(ratio, c_mc2))
                            v_comp_eff = v_comp_in * sig_op
                            g_op_acc = g_op_acc + v_comp_in * comp_v
                            if ratio > c_mc2 and comp_v > z0:
                                v_ratio = cute.Float32(0.5) * v_comp_eff / comp_v
                                inv_db = _rcp_rn(det_b)
                                v_do = v_ratio * inv_db
                                v_db = -v_ratio * det_o * inv_db * inv_db
                                v_cov2d_00 += v_do * v11 + v_db * c11_b
                                v_cov2d_11 += v_do * v00 + v_db * c00_b
                                v_cov2d_01 += -(v_do + v_db) * v01

                        # 2. Backward through cov2d = J @ cov_c @ J^T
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

                        vj00 = cute.Float32(2.0) * (v_cov2d_00 * b00 + v_cov2d_01 * b10)
                        vj02 = cute.Float32(2.0) * (v_cov2d_00 * b02 + v_cov2d_01 * b12)
                        vj11 = cute.Float32(2.0) * (v_cov2d_01 * b01 + v_cov2d_11 * b11)
                        vj12 = cute.Float32(2.0) * (v_cov2d_01 * b02 + v_cov2d_11 * b12)

                        # 3. Backward through means2d and J -> v_mean_c
                        vtx = fx * rz * vu
                        vty = fy * rz * vv
                        vtz = -(fx * tx * vu + fy * ty * vv) * rz2
                        vtz += -(fx * vj00 + fy * vj11) * rz2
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

                        # 4. Accumulate world-space means & covariance gradients across cameras
                        gm0 = gm0 + (R00 * vtx + R10 * vty + R20 * vtz)
                        gm1 = gm1 + (R01 * vtx + R11 * vty + R21 * vtz)
                        gm2 = gm2 + (R02 * vtx + R12 * vty + R22 * vtz)

                        p00 = R00 * vcc00 + R10 * vcc01 + R20 * vcc02
                        p01 = R00 * vcc01 + R10 * vcc11 + R20 * vcc12
                        p02 = R00 * vcc02 + R10 * vcc12 + R20 * vcc22
                        p10 = R01 * vcc00 + R11 * vcc01 + R21 * vcc02
                        p11 = R01 * vcc01 + R11 * vcc11 + R21 * vcc12
                        p12 = R01 * vcc02 + R11 * vcc12 + R21 * vcc22
                        p20 = R02 * vcc00 + R12 * vcc01 + R22 * vcc02
                        p21 = R02 * vcc01 + R12 * vcc11 + R22 * vcc12
                        p22 = R02 * vcc02 + R12 * vcc12 + R22 * vcc22

                        vs00 = vs00 + (p00 * R00 + p01 * R10 + p02 * R20)
                        vs01 = vs01 + (p00 * R01 + p01 * R11 + p02 * R21)
                        vs02 = vs02 + (p00 * R02 + p01 * R12 + p02 * R22)
                        vs11 = vs11 + (p10 * R01 + p11 * R11 + p12 * R21)
                        vs12 = vs12 + (p10 * R02 + p11 * R12 + p12 * R22)
                        vs22 = vs22 + (p20 * R02 + p21 * R12 + p22 * R22)
                c += 1

            g_means[i3] = gm0
            g_means[i3 + 1] = gm1
            g_means[i3 + 2] = gm2
            if cutlass.const_expr(calc_comp or reduce_opa):
                g_opa[i] = g_op_acc

            if any_grad:
                wq00 = vs00 * q00 + vs01 * q10 + vs02 * q20
                wq10 = vs01 * q00 + vs11 * q10 + vs12 * q20
                wq20 = vs02 * q00 + vs12 * q10 + vs22 * q20
                s2x = cute.Float32(2.0) * sx
                gsx = s2x * (wq00 * q00 + wq10 * q10 + wq20 * q20)
                s2x2 = s2x * sx
                vq00, vq10, vq20 = s2x2 * wq00, s2x2 * wq10, s2x2 * wq20

                wq01 = vs00 * q01 + vs01 * q11 + vs02 * q21
                wq11 = vs01 * q01 + vs11 * q11 + vs12 * q21
                wq21 = vs02 * q01 + vs12 * q11 + vs22 * q21
                s2y = cute.Float32(2.0) * sy
                gsy = s2y * (wq01 * q01 + wq11 * q11 + wq21 * q21)
                s2y2 = s2y * sy
                vq01, vq11, vq21 = s2y2 * wq01, s2y2 * wq11, s2y2 * wq21

                wq02 = vs00 * q02 + vs01 * q12 + vs02 * q22
                wq12 = vs01 * q02 + vs11 * q12 + vs12 * q22
                wq22 = vs02 * q02 + vs12 * q12 + vs22 * q22
                s2z = cute.Float32(2.0) * sz
                gsz = s2z * (wq02 * q02 + wq12 * q12 + wq22 * q22)
                s2z2 = s2z * sz
                vq02, vq12, vq22 = s2z2 * wq02, s2z2 * wq12, s2z2 * wq22

                vw = cute.Float32(2.0) * (x * (vq21 - vq12) + y * (vq02 - vq20) + z * (vq10 - vq01))
                vx = cute.Float32(2.0) * (
                    cute.Float32(-2.0) * x * (vq11 + vq22)
                    + y * (vq01 + vq10)
                    + z * (vq02 + vq20)
                    + w * (vq21 - vq12)
                )
                vy = cute.Float32(2.0) * (
                    cute.Float32(-2.0) * y * (vq00 + vq22)
                    + x * (vq01 + vq10)
                    + z * (vq12 + vq21)
                    + w * (vq02 - vq20)
                )
                vz = cute.Float32(2.0) * (
                    cute.Float32(-2.0) * z * (vq00 + vq11)
                    + x * (vq02 + vq20)
                    + y * (vq12 + vq21)
                    + w * (vq10 - vq01)
                )
                dot_vq = vw * w + vx * x + vy * y + vz * z
                gqw = (vw - dot_vq * w) * q_inv
                gqx = (vx - dot_vq * x) * q_inv
                gqy = (vy - dot_vq * y) * q_inv
                gqz = (vz - dot_vq * z) * q_inv

            # 5. In-place vectorized Adam update for quats on visible rows
            i4 = i * 4
            pq0, pq1, pq2, pq3 = _ld_global_v4_f32(p_quats.iterator + i4)
            mq0, mq1, mq2, mq3 = _load_v4_as_f32(m_quats, i4)
            vq0, vq1, vq2, vq3 = _load_v4_as_f32(v_quats, i4)
            lr_q = lrs[2]
            mq0 = b1 * mq0 + one_m_b1 * gqw
            mq1 = b1 * mq1 + one_m_b1 * gqx
            mq2 = b1 * mq2 + one_m_b1 * gqy
            mq3 = b1 * mq3 + one_m_b1 * gqz
            vq0 = b2 * vq0 + one_m_b2 * gqw * gqw
            vq1 = b2 * vq1 + one_m_b2 * gqx * gqx
            vq2 = b2 * vq2 + one_m_b2 * gqy * gqy
            vq3 = b2 * vq3 + one_m_b2 * gqz * gqz
            pq0 = pq0 - lr_q * mq0 * cute.arch.rcp_approx(cute.sqrt(vq0) + eps)
            pq1 = pq1 - lr_q * mq1 * cute.arch.rcp_approx(cute.sqrt(vq1) + eps)
            pq2 = pq2 - lr_q * mq2 * cute.arch.rcp_approx(cute.sqrt(vq2) + eps)
            pq3 = pq3 - lr_q * mq3 * cute.arch.rcp_approx(cute.sqrt(vq3) + eps)
            _st_global_v4_f32(p_quats.iterator + i4, pq0, pq1, pq2, pq3)
            _store_v4_f32(m_quats, i4, mq0, mq1, mq2, mq3, seed, False)
            _store_v4_f32(v_quats, i4, vq0, vq1, vq2, vq3, seed, True)

            if cutlass.const_expr(not has_scale_reg):
                lr_s = lrs[1]
                for k_s, g_sk in ((0, gsx), (1, gsy), (2, gsz)):
                    idx_s = i3 + k_s
                    ls = p_scales[idx_s]
                    _adam_update_elem(
                        p_scales,
                        m_scales,
                        v_scales,
                        idx_s,
                        ls,
                        g_sk * cute.exp(ls),
                        lr_s,
                        b1,
                        b2,
                        one_m_b1,
                        one_m_b2,
                        eps,
                        seed,
                    )
        elif cutlass.const_expr(calc_comp or reduce_opa):
            g_opa[i] = z0

        if cutlass.const_expr(has_scale_reg):
            lr_s = lrs[1]
            s_reg_v = cute.Float32(scale_reg) * cute.arch.rcp_approx(
                cute.max(cute.Float32(3.0) * cute.Float32(n_act), cute.Float32(1.0))
            )
            i3_s = i * 3
            for k_s, g_sk in ((0, gsx), (1, gsy), (2, gsz)):
                idx_s = i3_s + k_s
                ls = p_scales[idx_s]
                _adam_update_elem(
                    p_scales,
                    m_scales,
                    v_scales,
                    idx_s,
                    ls,
                    (g_sk + s_reg_v) * cute.exp(ls),
                    lr_s,
                    b1,
                    b2,
                    one_m_b1,
                    one_m_b2,
                    eps,
                    seed,
                )


@cute.jit
def launch_proj_3dgs_adam(
    stream: cuda.CUstream,
    means: cute.Tensor,
    p_quats: cute.Tensor,
    p_scales: cute.Tensor,
    m_quats: cute.Tensor,
    v_quats: cute.Tensor,
    m_scales: cute.Tensor,
    v_scales: cute.Tensor,
    viewmat: cute.Tensor,
    K: cute.Tensor,
    opa_in: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    v_means2d: cute.Tensor,
    v_conics: cute.Tensor,
    v_opacities: cute.Tensor,
    lrs: cute.Tensor,
    n_active: cute.Tensor,
    g_means: cute.Tensor,
    g_opa: cute.Tensor,
    *,
    n_cams: int,
    n_gauss: int,
    n_vis_words: int,
    width: int,
    height: int,
    eps2d: float,
    calc_comp: cutlass.Constexpr,
    reduce_opa: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
    has_scale_reg: cutlass.Constexpr,
    scale_reg: float,
    b1: float,
    one_m_b1: float,
    b2: float,
    one_m_b2: float,
    eps: float,
):
    if n_gauss > 0 and n_cams > 0:
        _proj_3dgs_adam_kernel(
            means,
            p_quats,
            p_scales,
            m_quats,
            v_quats,
            m_scales,
            v_scales,
            viewmat,
            K,
            opa_in,
            radii,
            conics,
            v_means2d,
            v_conics,
            v_opacities,
            lrs,
            n_active,
            g_means,
            g_opa,
            n_cams,
            n_gauss,
            n_vis_words,
            width,
            height,
            eps2d,
            calc_comp,
            reduce_opa,
            has_vis_words,
            has_scale_reg,
            scale_reg,
            b1,
            one_m_b1,
            b2,
            one_m_b2,
            eps,
        ).launch(grid=[(n_gauss + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
