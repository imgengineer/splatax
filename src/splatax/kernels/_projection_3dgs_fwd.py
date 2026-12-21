# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL 3DGS forward projection kernel and geometry helpers."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from .._constants import (
    ALPHA_THRESHOLD,
    GAUSSIAN_EXTEND,
    MIN_COMPENSATION,
)
from . import half2
from ._common import (
    _ld_global_v4_f32,
    _rcp_rn,
    _sigmoid,
    _st_global_v2_f32,
    _st_global_v2_i32,
)
from .isect import _accutile_process

_LN2: float = 0.6931471805599453


@cute.jit
def _rot_spec2_bound(R00, R01, R02, R10, R11, R12, R20, R21, R22):
    """Conservative upper bound on the squared spectral norm of a 3x3 matrix."""
    rn0 = R00 * R00 + R01 * R01 + R02 * R02
    rn1 = R10 * R10 + R11 * R11 + R12 * R12
    rn2 = R20 * R20 + R21 * R21 + R22 * R22
    rd01 = R00 * R10 + R01 * R11 + R02 * R12
    rd02 = R00 * R20 + R01 * R21 + R02 * R22
    rd12 = R10 * R20 + R11 * R21 + R12 * R22
    otol = cute.Float32(1e-3)
    c1 = cute.Float32(1.0)
    is_orth = (
        cute.abs(rn0 - c1) < otol
        and cute.abs(rn1 - c1) < otol
        and cute.abs(rn2 - c1) < otol
        and cute.abs(rd01) < otol
        and cute.abs(rd02) < otol
        and cute.abs(rd12) < otol
    )
    return cutlass.select_(is_orth, cute.Float32(1.005), rn0 + rn1 + rn2)


@cute.jit
def _quat_to_rot_unit(w, x, y, z):
    """Unit quaternion (w, x, y, z) to 3x3 rotation matrix entries."""
    xx = half2.fmul(x, x)
    yy = half2.fmul(y, y)
    zz = half2.fmul(z, z)
    xy = half2.fmul(x, y)
    xz = half2.fmul(x, z)
    yz = half2.fmul(y, z)
    wx = half2.fmul(w, x)
    wy = half2.fmul(w, y)
    wz = half2.fmul(w, z)
    c1 = cute.Float32(1.0)
    c2 = cute.Float32(2.0)
    cm2 = cute.Float32(-2.0)
    return (
        half2.ffma(cm2, half2.fadd(yy, zz), c1),
        half2.fmul(c2, half2.fsub(xy, wz)),
        half2.fmul(c2, half2.fadd(xz, wy)),
        half2.fmul(c2, half2.fadd(xy, wz)),
        half2.ffma(cm2, half2.fadd(xx, zz), c1),
        half2.fmul(c2, half2.fsub(yz, wx)),
        half2.fmul(c2, half2.fsub(xz, wy)),
        half2.fmul(c2, half2.fadd(yz, wx)),
        half2.ffma(cm2, half2.fadd(xx, yy), c1),
    )


@cute.jit
def _cov_from_rot_scale(q00, q01, q02, q10, q11, q12, q20, q21, q22, sx, sy, sz):
    """Symmetric 3D covariance (s00, s01, s02, s11, s12, s22) from rotation Q and scales s."""
    m00, m01, m02 = q00 * sx, q01 * sy, q02 * sz
    m10, m11, m12 = q10 * sx, q11 * sy, q12 * sz
    m20, m21, m22 = q20 * sx, q21 * sy, q22 * sz
    return (
        m00 * m00 + m01 * m01 + m02 * m02,
        m00 * m10 + m01 * m11 + m02 * m12,
        m00 * m20 + m01 * m21 + m02 * m22,
        m10 * m10 + m11 * m11 + m12 * m12,
        m10 * m20 + m11 * m21 + m12 * m22,
        m20 * m20 + m21 * m21 + m22 * m22,
    )


@cute.jit
def _conic_dot(a, b, c, d, compensated: cutlass.Constexpr):
    """Compute a*b + c*d, recovering the low bits of c*d when ``compensated``."""
    cd = half2.fmul(c, d)
    dot = half2.ffma(a, b, cd)
    if cutlass.const_expr(compensated):
        dot = dot + half2.ffma(c, d, -cd)
    return dot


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
    out_counts: cute.Tensor,  # [n_total] i32 if has_tc else [1]
    out_vis_words: cute.Tensor,  # [B * C * n_vis_words] i32 if has_tc else [1]
    n_cams: int,
    n_gauss: int,
    n_vis_words: int,
    width: int,
    height: int,
    tc_ts: int,
    tc_tw: int,
    tc_th: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    use_covars: cutlass.Constexpr,
    calc_comp: cutlass.Constexpr,
    has_opa: cutlass.Constexpr,
    is_ortho: cutlass.Constexpr,
    packed_mode: cutlass.Constexpr,  # 0: dense, 1: vis-probe, 2: packed emit
    visible_only: cutlass.Constexpr,
    fuse_activations: cutlass.Constexpr,
    has_tc: cutlass.Constexpr,
    tc_inl: cutlass.Constexpr = False,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    bc = bidy
    n = bidx * 128 + tid
    idx = bc * n_gauss + n
    run_entry = n < n_gauss
    if cutlass.const_expr(packed_mode == 2):
        if run_entry:
            run_entry = in_vis[idx] != 0

    bit_v = False
    if run_entry:
        b = bc // n_cams
        bn = b * n_gauss + n

        # Load row 2 of viewmat first so behind-camera Gaussians exit before R0*/R1*/K/quats.
        vm_b = bc * 16
        R20 = viewmats[vm_b + 8]
        R21 = viewmats[vm_b + 9]
        R22 = viewmats[vm_b + 10]
        t2 = viewmats[vm_b + 11]

        mx = means[bn * 3]
        my = means[bn * 3 + 1]
        mz = means[bn * 3 + 2]
        tz = R20 * mx + R21 * my + R22 * mz + t2

        valid = tz >= near_plane and tz <= far_plane
        raw_opac = cute.Float32(1.0)
        if cutlass.const_expr(has_opa):
            if valid:
                raw_opac = opacities[bn]
                if cutlass.const_expr(fuse_activations):
                    raw_opac = _sigmoid(raw_opac)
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
            R00 = viewmats[vm_b]
            R01 = viewmats[vm_b + 1]
            R02 = viewmats[vm_b + 2]
            t0 = viewmats[vm_b + 3]
            R10 = viewmats[vm_b + 4]
            R11 = viewmats[vm_b + 5]
            R12 = viewmats[vm_b + 6]
            t1 = viewmats[vm_b + 7]

            tx = R00 * mx + R01 * my + R02 * mz + t0
            ty = R10 * mx + R11 * my + R12 * mz + t1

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
                rx_r = tx * rz
                ry_r = ty * rz
                tx_c = tz * cute.min(cute.max(rx_r, -lim_xn), lim_xp)
                ty_c = tz * cute.min(cute.max(ry_r, -lim_yn), lim_yp)
                u2d = fx * rx_r + cx
                v2d = fy * ry_r + cy
                j00 = fx * rz
                j02 = -fx * tx_c * rz2
                j11 = fy * rz
                j12 = -fy * ty_c * rz2

            sx = cute.Float32(0.0)
            sy = cute.Float32(0.0)
            sz = cute.Float32(0.0)
            # Conservative isotropic bounding-sphere frustum check BEFORE loading quats.
            if cutlass.const_expr(not use_covars):
                sx = scales[bn * 3]
                sy = scales[bn * 3 + 1]
                sz = scales[bn * 3 + 2]
                if cutlass.const_expr(fuse_activations):
                    sx = cute.exp(sx)
                    sy = cute.exp(sy)
                    sz = cute.exp(sz)
                s_max = cute.max(cute.max(cute.abs(sx), cute.abs(sy)), cute.abs(sz))
                spec2 = _rot_spec2_bound(R00, R01, R02, R10, R11, R12, R20, R21, R22)
                sig2 = s_max * s_max * spec2
                eps_pos = cute.max(eps2d, cute.Float32(0.0))
                c00_ub = sig2 * (j00 * j00 + j02 * j02) + eps_pos
                c11_ub = sig2 * (j11 * j11 + j12 * j12) + eps_pos
                ext_hi = cute.Float32(GAUSSIAN_EXTEND * 1.005)
                if cutlass.const_expr(has_opa):
                    if eps2d >= cute.Float32(0.0):
                        safe_raw = cute.max(raw_opac, cute.Float32(ALPHA_THRESHOLD))
                        lg_raw = cute.Float32(2.0 * _LN2) * cute.log2(
                            safe_raw * cute.Float32(1.0 / ALPHA_THRESHOLD)
                        ) + cute.Float32(1.0e-3)
                        ext_raw = cute.sqrt(cute.max(lg_raw, cute.Float32(0.0)))
                        ext_hi = cute.min(ext_raw, cute.Float32(GAUSSIAN_EXTEND)) * cute.Float32(
                            1.005
                        )
                rx_ub = ext_hi * cute.sqrt(c00_ub) + cute.Float32(1.0)
                ry_ub = ext_hi * cute.sqrt(c11_ub) + cute.Float32(1.0)
                if (
                    (rx_ub <= radius_clip and ry_ub <= radius_clip)
                    or (u2d + rx_ub <= cute.Float32(0.0))
                    or (u2d - rx_ub >= cute.Float32(width))
                    or (v2d + ry_ub <= cute.Float32(0.0))
                    or (v2d - ry_ub >= cute.Float32(height))
                ):
                    valid = False

            if valid:
                # Collapse K = J @ R (2x3) to halve covariance projection FLOPs.
                k00 = j00 * R00 + j02 * R20
                k01 = j00 * R01 + j02 * R21
                k02 = j00 * R02 + j02 * R22
                k10 = j11 * R10 + j12 * R20
                k11 = j11 * R11 + j12 * R21
                k12 = j11 * R12 + j12 * R22

                v00 = cute.Float32(0.0)
                v01 = cute.Float32(0.0)
                v11 = cute.Float32(0.0)
                if cutlass.const_expr(use_covars):
                    s00 = covars[bn * 6]
                    s01 = covars[bn * 6 + 1]
                    s02 = covars[bn * 6 + 2]
                    s11 = covars[bn * 6 + 3]
                    s12 = covars[bn * 6 + 4]
                    s22 = covars[bn * 6 + 5]
                    b00 = k00 * s00 + k01 * s01 + k02 * s02
                    b01 = k00 * s01 + k01 * s11 + k02 * s12
                    b02 = k00 * s02 + k01 * s12 + k02 * s22
                    b10 = k10 * s00 + k11 * s01 + k12 * s02
                    b11 = k10 * s01 + k11 * s11 + k12 * s12
                    b12 = k10 * s02 + k11 * s12 + k12 * s22
                    v00 = b00 * k00 + b01 * k01 + b02 * k02
                    v01 = b00 * k10 + b01 * k11 + b02 * k12
                    v11 = b10 * k10 + b11 * k11 + b12 * k12
                else:
                    qw, qx, qy, qz = _ld_global_v4_f32(quats.iterator + bn * 4)
                    q_n2 = half2.ffma(
                        qw, qw, half2.ffma(qx, qx, half2.ffma(qy, qy, half2.fmul(qz, qz)))
                    )
                    q_inv = cute.rsqrt(cute.max(q_n2, cute.Float32(1e-12)))
                    w, x, y, z = qw * q_inv, qx * q_inv, qy * q_inv, qz * q_inv
                    r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_rot_unit(w, x, y, z)
                    t00 = (k00 * r00 + k01 * r10 + k02 * r20) * sx
                    t01 = (k00 * r01 + k01 * r11 + k02 * r21) * sy
                    t02 = (k00 * r02 + k01 * r12 + k02 * r22) * sz
                    t10 = (k10 * r00 + k11 * r10 + k12 * r20) * sx
                    t11 = (k10 * r01 + k11 * r11 + k12 * r21) * sy
                    t12 = (k10 * r02 + k11 * r12 + k12 * r22) * sz
                    v00 = t00 * t00 + t01 * t01 + t02 * t02
                    v01 = t00 * t10 + t01 * t11 + t02 * t12
                    v11 = t10 * t10 + t11 * t11 + t12 * t12

                det_orig = v00 * v11 - v01 * v01
                c00 = v00 + eps2d
                c01 = v01
                c11 = v11 + eps2d
                det_blur = c00 * c11 - c01 * c01

                valid = det_blur > cute.Float32(0.0)
                inv_det = _rcp_rn(det_blur) if valid else cute.Float32(0.0)
                if cutlass.const_expr(calc_comp):
                    ratio = det_orig * inv_det if valid else cute.Float32(0.0)
                    comp = cute.sqrt(
                        cute.max(cute.Float32(MIN_COMPENSATION * MIN_COMPENSATION), ratio)
                    )

                ext = cute.Float32(GAUSSIAN_EXTEND)
                if cutlass.const_expr(has_opa):
                    opac = raw_opac * comp if cutlass.const_expr(calc_comp) else raw_opac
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
            _st_global_v2_i32(out_radii.iterator + slot * 2, cutlass.Int32(rx), cutlass.Int32(ry))
            _st_global_v2_f32(out_means2d.iterator + slot * 2, u2d, v2d)
            out_depths[slot] = tz
            out_conics[slot * 3] = c11 * inv_det
            out_conics[slot * 3 + 1] = -c01 * inv_det
            out_conics[slot * 3 + 2] = c00 * inv_det
            if cutlass.const_expr(calc_comp):
                out_comps[slot] = comp
        else:
            z0 = cute.Float32(0.0)
            iz0 = cutlass.Int32(0)
            rx_i = cutlass.Int32(rx) if valid else iz0
            ry_i = cutlass.Int32(ry) if valid else iz0
            _st_global_v2_i32(out_radii.iterator + idx * 2, rx_i, ry_i)
            bit_v = valid and rx_i > iz0 and ry_i > iz0
            if cutlass.const_expr(not visible_only) or valid:
                con0 = (c11 * inv_det) if valid else z0
                con1 = (-c01 * inv_det) if valid else z0
                con2 = (c00 * inv_det) if valid else z0
                _st_global_v2_f32(
                    out_means2d.iterator + idx * 2, u2d if valid else z0, v2d if valid else z0
                )
                out_depths[idx] = tz if valid else z0
                out_conics[idx * 3] = con0
                out_conics[idx * 3 + 1] = con1
                out_conics[idx * 3 + 2] = con2
                out_opac = (raw_opac * comp) if cutlass.const_expr(calc_comp) else raw_opac
                if cutlass.const_expr(fuse_activations):
                    out_comps[idx] = out_opac if valid else z0
                elif cutlass.const_expr(calc_comp):
                    out_comps[idx] = comp if valid else z0
                if cutlass.const_expr(has_tc):
                    cnt_v = iz0
                    if bit_v:
                        cnt_v = _accutile_process(
                            u2d,
                            v2d,
                            con0,
                            con1,
                            con2,
                            out_opac,
                            iz0,
                            iz0,
                            iz0,
                            tc_ts,
                            tc_tw,
                            tc_th,
                            iz0,
                            iz0,
                            out_counts,
                            out_counts,
                            False,
                            tc_inl,
                        )
                    out_counts[idx] = cnt_v
            elif cutlass.const_expr(has_tc):
                out_counts[idx] = iz0

    if cutlass.const_expr(has_tc):
        # All 32 lanes in each warp converge here (out-of-bounds lanes have bit_v=False).
        word = cute.arch.vote_ballot_sync(bit_v)
        if (tid & 31) == 0 and n < n_gauss:
            out_vis_words[bc * n_vis_words + (n >> 5)] = cutlass.Int32(word)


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
    out_counts: cute.Tensor,
    out_vis_words: cute.Tensor,
    *,
    n_bc: int,
    n_cams: int,
    n_gauss: int,
    n_vis_words: int,
    width: int,
    height: int,
    tc_ts: int,
    tc_tw: int,
    tc_th: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    use_covars: cutlass.Constexpr,
    calc_comp: cutlass.Constexpr,
    has_opa: cutlass.Constexpr,
    is_ortho: cutlass.Constexpr,
    packed_mode: cutlass.Constexpr,
    visible_only: cutlass.Constexpr,
    fuse_activations: cutlass.Constexpr,
    has_tc: cutlass.Constexpr,
    tc_inl: cutlass.Constexpr = False,
):
    if n_bc > 0 and n_gauss > 0:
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
            out_counts,
            out_vis_words,
            n_cams,
            n_gauss,
            n_vis_words,
            width,
            height,
            tc_ts,
            tc_tw,
            tc_th,
            eps2d,
            near_plane,
            far_plane,
            radius_clip,
            use_covars,
            calc_comp,
            has_opa,
            is_ortho,
            packed_mode,
            visible_only,
            fuse_activations,
            has_tc,
            tc_inl,
        ).launch(grid=[(n_gauss + 127) // 128, n_bc, 1], block=[128, 1, 1], stream=stream)
