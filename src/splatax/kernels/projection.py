# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL GPU Fused 3DGS Projection (pinhole & ortho) forward & backward kernels."""

from __future__ import annotations

import functools
import math
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from cutlass.memory import SmemAllocator
from jax import Array

from .._constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND, MIN_COMPENSATION
from ..pallas._vma import vary_outputs, vma_bwd, vma_fwd
from . import half2
from ._common import (
    _ld_global_v2_f32,
    _ld_global_v2_i32,
    _ld_global_v4_f32,
    _rcp_rn,
    _sigmoid,
    _st_global_v2_f32,
    _st_global_v2_i32,
    _st_global_v4_f32,
    _warp_sum,
    _zero_vec4,
)
from .isect import _accutile_process, _bucket_pairs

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


@cute.kernel
def _proj_3dgs_bwd_kernel(
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    covars: cute.Tensor,
    viewmats: cute.Tensor,
    Ks: cute.Tensor,
    opa_in: cute.Tensor,
    b_ids: cute.Tensor,
    c_ids: cute.Tensor,
    g_ids: cute.Tensor,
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
    packed: cutlass.Constexpr,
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
    if cutlass.const_expr(packed):
        elem = bidx * 256 + tid
        in_b = elem < n_total
        first_idx = bidx * 256
        last_idx = cute.min(bidx * 256 + 255, n_total - 1)
        first_bc = b_ids[first_idx] * n_cams + c_ids[first_idx]
        last_bc = b_ids[last_idx] * n_cams + c_ids[last_idx]
        same_bc = first_bc == last_bc
    else:
        bc_grid = bidy
        elem = bidx * 256 + tid
        in_b = elem < n_gauss
        first_bc = bc_grid
        same_bc = True

    if bidx == 0 and bidy == 0 and tid == 0:
        z0_init = cute.Float32(0.0)
        if cutlass.const_expr(not compute_cam_grad):
            g_viewmats[0] = z0_init
        if cutlass.const_expr(not fuse_comp_opa):
            g_opa[0] = z0_init
        if cutlass.const_expr(single_cam and not packed):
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
    active = False
    vm_b = cutlass.Int32(0)

    if in_b:
        if cutlass.const_expr(packed):
            idx = elem
            b = b_ids[idx]
            bc = b * n_cams + c_ids[idx]
            n = g_ids[idx]
        else:
            bc = bidy
            b = bc // n_cams
            n = elem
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
                    g_opa[bn] = v_comp_in * comp_v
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
        elif cutlass.const_expr((not packed) and single_cam):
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
    packed: cutlass.Constexpr,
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
    zero_geom: cutlass.Constexpr = packed or not single_cam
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
        grid_x = (n_total + 255) // 256 if cutlass.const_expr(packed) else (n_gauss + 255) // 256
        grid_y = 1 if cutlass.const_expr(packed) else bc_count
        _proj_3dgs_bwd_kernel(
            means,
            quats,
            scales,
            covars,
            viewmats,
            Ks,
            opa_in,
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
            g_opa,
            n_total,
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
            packed,
            has_m2d_grad,
            has_dep_grad,
            has_con_grad,
            has_cmp_grad,
            visible_only,
            fuse_activations,
            fuse_comp_opa,
            has_vis_words,
        ).launch(grid=[grid_x, grid_y, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_proj_fwd_call(
    n_bc: int,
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
    visible_only: bool = False,
    fuse_activations: bool = False,
    tc_ts: int = 0,
    tc_tw: int = 0,
    tc_th: int = 0,
    tc_inl: bool = False,
):
    from cutlass.jax import cutlass_call

    n_total = n_bc * n_gauss
    n_o = n_total if packed_mode == 0 else max(out_n, 1)
    vis_n = n_total if packed_mode == 1 else 1
    bcg_n = n_o if packed_mode == 2 else 1
    geom_n = 1 if packed_mode == 1 else n_o
    has_tc = bool(packed_mode == 0 and has_opa and tc_ts > 0)
    n_vis_words = (n_gauss + 31) // 32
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
            jax.ShapeDtypeStruct(
                (geom_n if ((calc_comp or fuse_activations) and packed_mode != 1) else 1,),
                jnp.float32,
            ),
            jax.ShapeDtypeStruct((n_total if has_tc else 1,), jnp.int32),
            jax.ShapeDtypeStruct((n_bc * n_vis_words if has_tc else 1,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_bc=n_bc,
        n_cams=n_cams,
        n_gauss=n_gauss,
        n_vis_words=n_vis_words,
        width=width,
        height=height,
        tc_ts=tc_ts,
        tc_tw=tc_tw,
        tc_th=tc_th,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        use_covars=use_covars,
        calc_comp=calc_comp,
        has_opa=has_opa,
        is_ortho=is_ortho,
        packed_mode=packed_mode,
        visible_only=visible_only and packed_mode == 0,
        fuse_activations=fuse_activations and packed_mode == 0,
        has_tc=has_tc,
        tc_inl=bool(tc_inl and has_tc),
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
    has_m2d_grad: bool = True,
    has_dep_grad: bool = True,
    has_con_grad: bool = True,
    has_cmp_grad: bool = True,
    visible_only: bool = False,
    fuse_activations: bool = False,
    fuse_comp_opa: bool = False,
    has_vis_words: bool = False,
):
    from cutlass.jax import cutlass_call

    bn_alloc = max(bn_count, 1)
    bc_alloc = max(bc_count, 1)
    gvm_alloc = bc_alloc * 16 if compute_cam_grad else 1
    gopa_alloc = bn_alloc if fuse_comp_opa else 1
    n_vis_words = (n_gauss + 31) // 32
    return cutlass_call(
        launch_proj_3dgs_bwd,
        compile_key=launch_proj_3dgs_bwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((bn_alloc * 3,), jnp.float32),
            jax.ShapeDtypeStruct((bn_alloc * 4 if not use_covars else 1,), jnp.float32),
            jax.ShapeDtypeStruct((bn_alloc * 3 if not use_covars else 1,), jnp.float32),
            jax.ShapeDtypeStruct((bn_alloc * 6 if use_covars else 1,), jnp.float32),
            jax.ShapeDtypeStruct((gvm_alloc,), jnp.float32),
            jax.ShapeDtypeStruct((gopa_alloc,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        bn_count=bn_count,
        bc_count=bc_count,
        n_total=n_total,
        n_cams=n_cams,
        n_gauss=n_gauss,
        n_vis_words=n_vis_words,
        width=width,
        height=height,
        eps2d=eps2d,
        use_covars=use_covars,
        calc_comp=calc_comp,
        is_ortho=is_ortho,
        single_cam=single_cam,
        compute_cam_grad=compute_cam_grad,
        packed=packed,
        has_m2d_grad=has_m2d_grad,
        has_dep_grad=has_dep_grad,
        has_con_grad=has_con_grad,
        has_cmp_grad=has_cmp_grad,
        visible_only=visible_only and single_cam and not packed,
        fuse_activations=fuse_activations,
        fuse_comp_opa=fuse_comp_opa,
        has_vis_words=has_vis_words and not packed,
    )


def _unpack_cot_f32(val: Any) -> tuple[bool, Array]:
    if isinstance(val, jax.custom_derivatives.SymbolicZero):
        return False, jnp.zeros((1,), dtype=jnp.float32)
    return True, val.astype(jnp.float32).reshape(-1)


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=tuple(range(7, 26)),
)
@vary_outputs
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
    visible_only: bool,
    defer_activation_bwd: bool,
    tile_count_spec: tuple[int, int, int, bool] | None,
):
    del single_cam, compute_cam_grad, visible_only
    tc_ts, tc_tw, tc_th, tc_inl = (
        (
            int(tile_count_spec[0]),
            int(tile_count_spec[1]),
            int(tile_count_spec[2]),
            bool(tile_count_spec[3]),
        )
        if (tile_count_spec is not None and has_opa)
        else (0, 0, 0, False)
    )
    fwd = _get_proj_fwd_call(
        B * C,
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
        False,
        defer_activation_bwd,
        tc_ts,
        tc_tw,
        tc_th,
        tc_inl,
    )
    d_i8 = jnp.zeros((1,), dtype=jnp.int8)
    d_i32 = jnp.zeros((1,), dtype=jnp.int32)
    _, _, _, _, r, m2d, d, con, comp, counts, vwords = fwd(
        m_a, q_a, s_a, cov_a, vm_a, ks_a, opa_a, d_i8, d_i32
    )
    if tc_ts > 0:
        return r, m2d, d, con, comp, counts, vwords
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
    visible_only,
    defer_activation_bwd,
    tile_count_spec,
):
    del single_cam, compute_cam_grad
    m_a, q_a, s_a, cov_a, vm_a, ks_a, opa_a = (
        m_a.value,
        q_a.value,
        s_a.value,
        cov_a.value,
        vm_a.value,
        ks_a.value,
        opa_a.value,
    )
    tc_ts, tc_tw, tc_th, tc_inl = (
        (
            int(tile_count_spec[0]),
            int(tile_count_spec[1]),
            int(tile_count_spec[2]),
            bool(tile_count_spec[3]),
        )
        if (tile_count_spec is not None and has_opa)
        else (0, 0, 0, False)
    )
    fwd = _get_proj_fwd_call(
        B * C,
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
        visible_only,
        defer_activation_bwd,
        tc_ts,
        tc_tw,
        tc_th,
        tc_inl,
    )
    d_i8 = jnp.zeros((1,), dtype=jnp.int8)
    d_i32 = jnp.zeros((1,), dtype=jnp.int32)
    _, _, _, _, r, m2d, d, con, comp, counts, vwords = fwd(
        m_a, q_a, s_a, cov_a, vm_a, ks_a, opa_a, d_i8, d_i32
    )
    out = (r, m2d, d, con, comp, counts, vwords) if tc_ts > 0 else (r, m2d, d, con, comp)
    rad_or_words = vwords if tc_ts > 0 else r
    return out, (m_a, q_a, s_a, cov_a, vm_a, ks_a, opa_a, rad_or_words, con, comp)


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
    visible_only,
    defer_activation_bwd,
    tile_count_spec,
    res,
    cotangents,
):
    del near_plane, far_plane, radius_clip
    m_a, q_a, s_a, cov_a, vm_a, ks_a, opa_a, rad_or_words, con, comp = res
    _vr, vm2d, vd, vcon, vcomp = cotangents[:5]
    hm2d, vm2d_a = _unpack_cot_f32(vm2d)
    hdep, vd_a = _unpack_cot_f32(vd)
    hcon, vcon_a = _unpack_cot_f32(vcon)
    hcmp, vcomp_a = _unpack_cot_f32(vcomp)
    fuse_comp_opa = bool(defer_activation_bwd and calc_comp and hcmp)
    g_op_pass = vcomp_a if (defer_activation_bwd and not calc_comp and hcmp) else None
    if defer_activation_bwd:
        comp = jnp.zeros((1,), dtype=jnp.float32)
        if not calc_comp:
            hcmp = False
            vcomp_a = comp
    has_vis_words = bool(tile_count_spec is not None and has_opa)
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
        hm2d,
        hdep,
        hcon,
        hcmp,
        visible_only,
        defer_activation_bwd,
        fuse_comp_opa,
        has_vis_words,
    )
    d_i32 = jnp.zeros((1,), dtype=jnp.int32)
    gm, gq, gs, gcov, gvm, gopa = bwd(
        m_a,
        q_a,
        s_a,
        cov_a,
        vm_a,
        ks_a,
        opa_a if fuse_comp_opa else jnp.zeros((1,), dtype=jnp.float32),
        d_i32,
        d_i32,
        d_i32,
        rad_or_words,
        con,
        comp,
        vm2d_a,
        vd_a,
        vcon_a,
        vcomp_a,
    )
    gq_ret = jnp.zeros_like(q_a) if use_covars else gq
    gs_ret = jnp.zeros_like(s_a) if use_covars else gs
    gcov_ret = gcov if use_covars else jnp.zeros_like(cov_a)
    gvm_ret = gvm if compute_cam_grad else jnp.zeros_like(vm_a)
    if fuse_comp_opa:
        gopa_ret = gopa
    elif g_op_pass is not None:
        gopa_ret = g_op_pass
    else:
        gopa_ret = jnp.zeros_like(opa_a)
    return gm, gq_ret, gs_ret, gcov_ret, gvm_ret, jnp.zeros_like(ks_a), gopa_ret


_proj_3dgs_op.defvjp(vma_fwd(_proj_3dgs_fwd), vma_bwd(_proj_3dgs_bwd), symbolic_zeros=True)


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(9, 26)))
@vary_outputs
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
    del single_cam, compute_cam_grad, n_total
    alloc_nnz = _bucket_pairs(nnz)
    fwd = _get_proj_fwd_call(
        B * C,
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
    _, b_ids, c_ids, g_ids, r, m2d, d, con, comp, _, _ = fwd(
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
    m_a, q_a, s_a, cov_a, vm_a, ks_a, opa_a, vis_a, slots_a = (
        m_a.value,
        q_a.value,
        s_a.value,
        cov_a.value,
        vm_a.value,
        ks_a.value,
        opa_a.value,
        vis_a.value,
        slots_a.value,
    )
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
    hm2d, vm2d_a = _unpack_cot_f32(vm2d)
    hdep, vd_a = _unpack_cot_f32(vd)
    hcon, vcon_a = _unpack_cot_f32(vcon)
    hcmp, vcomp_a = _unpack_cot_f32(vcomp)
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
            if hcmp:
                vcomp_a = jnp.pad(vcomp_a, (0, pad))
        if hm2d:
            vm2d_a = jnp.pad(vm2d_a, (0, pad * 2))
        if hdep:
            vd_a = jnp.pad(vd_a, (0, pad))
        if hcon:
            vcon_a = jnp.pad(vcon_a, (0, pad * 3))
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
        hm2d,
        hdep,
        hcon,
        hcmp,
    )
    gm, gq, gs, gcov, gvm, _ = bwd(
        m_a,
        q_a,
        s_a,
        cov_a,
        vm_a,
        ks_a,
        jnp.zeros((1,), dtype=jnp.float32),
        b_ids,
        c_ids,
        g_ids,
        r,
        con,
        comp,
        vm2d_a,
        vd_a,
        vcon_a,
        vcomp_a,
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


_proj_3dgs_packed_op.defvjp(
    vma_fwd(_proj_3dgs_packed_fwd), vma_bwd(_proj_3dgs_packed_bwd), symbolic_zeros=True
)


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
    visible_only: bool = False,
    defer_activation_bwd: bool = False,
    tile_count_spec: tuple[int, int, int, bool] | None = None,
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
    if tile_count_spec is not None and (packed or not has_opa):
        raise ValueError("tile_count_spec requires dense projection with opacities")
    if defer_activation_bwd and (
        packed
        or use_covars
        or opacities is None
        or C != 1
        or B * N == 0
        or opacities.shape != (*batch_shape, N)
    ):
        raise ValueError("defer_activation_bwd requires dense single-camera scales and opacities")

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
        empty_dense = (
            jnp.zeros((*out_b, 2), dtype=jnp.int32),
            jnp.zeros((*out_b, 2), dtype=jnp.float32),
            jnp.zeros(out_b, dtype=jnp.float32),
            jnp.zeros((*out_b, 3), dtype=jnp.float32),
            jnp.zeros(out_b, dtype=jnp.float32) if calc_compensations else None,
        )
        if tile_count_spec is not None:
            return (
                *empty_dense,
                jnp.zeros(out_b, dtype=jnp.int32),
                jnp.zeros((*out_b[:-1], (N + 31) // 32), dtype=jnp.int32),
            )
        return empty_dense

    means_1d = means.astype(jnp.float32).reshape(-1)
    vm_1d = viewmats.astype(jnp.float32).reshape(-1)
    ks_1d = jax.lax.stop_gradient(
        jnp.broadcast_to(Ks, (*batch_shape, C, 3, 3)).astype(jnp.float32).reshape(-1)
    )
    if not has_opa:
        opa_1d = jax.lax.stop_gradient(jnp.zeros((1,), dtype=jnp.float32))
    else:
        assert opacities is not None
        opa_1d = jnp.broadcast_to(opacities, (*batch_shape, N)).astype(jnp.float32).reshape(-1)
        if not defer_activation_bwd:
            opa_1d = jax.lax.stop_gradient(opa_1d)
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
            B * C,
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

    op_out = _proj_3dgs_op(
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
        bool(visible_only),
        bool(defer_activation_bwd),
        tile_count_spec,
    )
    r, m2d, d, con, comp = op_out[:5]
    out_b = (*batch_shape, C, N)
    dense_out = (
        r.reshape(*out_b, 2),
        m2d.reshape(*out_b, 2),
        d.reshape(*out_b),
        con.reshape(*out_b, 3),
        comp.reshape(*out_b) if (calc_compensations or defer_activation_bwd) else None,
    )
    if tile_count_spec is not None:
        return (
            *dense_out,
            op_out[5].reshape(*out_b),
            op_out[6].reshape(*batch_shape, C, (N + 31) // 32),
        )
    return dense_out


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
    radii: cute.Tensor,  # [N*2] i32 or vis_words [cdiv(N,32)] i32
    conics: cute.Tensor,
    v_means2d: cute.Tensor,
    v_conics: cute.Tensor,
    v_opacities: cute.Tensor,
    lrs: cute.Tensor,
    n_active: cute.Tensor,
    g_means: cute.Tensor,
    g_opa: cute.Tensor,
    n_gauss: int,
    width: int,
    height: int,
    eps2d: float,
    calc_comp: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
    has_scale_reg: cutlass.Constexpr,
    scale_reg: float,
    b1: float,
    one_m_b1: float,
    b2: float,
    one_m_b2: float,
    eps: float,
):
    """Fused single-camera pinhole 3DGS projection backward + in-place quats/scales Adam."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    n_act = cute.min(cute.max(n_active[0], cutlass.Int32(0)), cutlass.Int32(n_gauss))
    if i < n_act:
        vis = False
        if cutlass.const_expr(has_vis_words):
            w_vis = cutlass.Uint32(radii[i >> 5])
            vis = ((w_vis >> cutlass.Uint32(i & 31)) & cutlass.Uint32(1)) != cutlass.Uint32(0)
        else:
            rx, ry = _ld_global_v2_i32(radii.iterator + i * 2)
            vis = rx > 0 and ry > 0

        z0 = cute.Float32(0.0)
        gqw = z0
        gqx = z0
        gqy = z0
        gqz = z0
        gsx = z0
        gsy = z0
        gsz = z0

        if vis:
            vu, vv = _ld_global_v2_f32(v_means2d.iterator + i * 2)
            i3 = i * 3
            vc0 = v_conics[i3]
            vc1_in = v_conics[i3 + 1]
            vc2 = v_conics[i3 + 2]
            v_comp_in = v_opacities[i] if cutlass.const_expr(calc_comp) else z0
            has_any = (
                vu != z0
                or vv != z0
                or vc0 != z0
                or vc1_in != z0
                or vc2 != z0
                or (cutlass.const_expr(calc_comp) and v_comp_in != z0)
            )
            if not has_any:
                g_means[i3] = z0
                g_means[i3 + 1] = z0
                g_means[i3 + 2] = z0
                if cutlass.const_expr(calc_comp):
                    g_opa[i] = z0
            else:
                R00 = viewmat[0]
                R01 = viewmat[1]
                R02 = viewmat[2]
                t0 = viewmat[3]
                R10 = viewmat[4]
                R11 = viewmat[5]
                R12 = viewmat[6]
                t1 = viewmat[7]
                R20 = viewmat[8]
                R21 = viewmat[9]
                R22 = viewmat[10]
                t2 = viewmat[11]

                mx = means[i3]
                my = means[i3 + 1]
                mz = means[i3 + 2]
                tx = R00 * mx + R01 * my + R02 * mz + t0
                ty = R10 * mx + R11 * my + R12 * mz + t1
                tz = R20 * mx + R21 * my + R22 * mz + t2

                qw, qx, qy, qz = _ld_global_v4_f32(p_quats.iterator + i * 4)
                q_n2 = half2.ffma(
                    qw, qw, half2.ffma(qx, qx, half2.ffma(qy, qy, half2.fmul(qz, qz)))
                )
                q_inv = cute.rsqrt(cute.max(q_n2, cute.Float32(1e-12)))
                w = qw * q_inv
                x = qx * q_inv
                y = qy * q_inv
                z = qz * q_inv
                sx = cute.exp(p_scales[i3])
                sy = cute.exp(p_scales[i3 + 1])
                sz = cute.exp(p_scales[i3 + 2])
                r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_rot_unit(w, x, y, z)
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

                fx = K[0]
                fy = K[4]
                cx = K[2]
                cy = K[5]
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
                c0 = conics[i3]
                c1 = conics[i3 + 1]
                c2 = conics[i3 + 2]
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
                    sig_op = _sigmoid(opa_in[i])
                    v_comp_eff = v_comp_in * sig_op
                    g_opa[i] = v_comp_in * comp_v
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

                # 4. Backward through world_to_cam -> g_means
                g_means[i3] = R00 * vtx + R10 * vty + R20 * vtz
                g_means[i3 + 1] = R01 * vtx + R11 * vty + R21 * vtz
                g_means[i3 + 2] = R02 * vtx + R12 * vty + R22 * vtz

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

                q00, q01, q02, q10, q11, q12, q20, q21, q22 = _quat_to_rot_unit(w, x, y, z)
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
            mq0, mq1, mq2, mq3 = _ld_global_v4_f32(m_quats.iterator + i4)
            vq0, vq1, vq2, vq3 = _ld_global_v4_f32(v_quats.iterator + i4)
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
            _st_global_v4_f32(m_quats.iterator + i4, mq0, mq1, mq2, mq3)
            _st_global_v4_f32(v_quats.iterator + i4, vq0, vq1, vq2, vq3)

            if cutlass.const_expr(not has_scale_reg):
                lr_s = lrs[1]
                for k_s, g_sk in ((0, gsx), (1, gsy), (2, gsz)):
                    idx_s = i3 + k_s
                    ls = p_scales[idx_s]
                    gv_s = g_sk * cute.exp(ls)
                    mv_s = b1 * m_scales[idx_s] + one_m_b1 * gv_s
                    vv_s = b2 * v_scales[idx_s] + one_m_b2 * gv_s * gv_s
                    p_scales[idx_s] = ls - lr_s * mv_s * cute.arch.rcp_approx(cute.sqrt(vv_s) + eps)
                    m_scales[idx_s] = mv_s
                    v_scales[idx_s] = vv_s

        if cutlass.const_expr(has_scale_reg):
            lr_s = lrs[1]
            s_reg_v = cute.Float32(scale_reg) * cute.arch.rcp_approx(
                cute.max(cute.Float32(3.0) * cute.Float32(n_act), cute.Float32(1.0))
            )
            i3_s = i * 3
            for k_s, g_sk in ((0, gsx), (1, gsy), (2, gsz)):
                idx_s = i3_s + k_s
                ls = p_scales[idx_s]
                gv_s = (g_sk + s_reg_v) * cute.exp(ls)
                mv_s = b1 * m_scales[idx_s] + one_m_b1 * gv_s
                vv_s = b2 * v_scales[idx_s] + one_m_b2 * gv_s * gv_s
                p_scales[idx_s] = ls - lr_s * mv_s * cute.arch.rcp_approx(cute.sqrt(vv_s) + eps)
                m_scales[idx_s] = mv_s
                v_scales[idx_s] = vv_s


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
    n_gauss: int,
    width: int,
    height: int,
    eps2d: float,
    calc_comp: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
    has_scale_reg: cutlass.Constexpr,
    scale_reg: float,
    b1: float,
    one_m_b1: float,
    b2: float,
    one_m_b2: float,
    eps: float,
):
    if n_gauss > 0:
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
            n_gauss,
            width,
            height,
            eps2d,
            calc_comp,
            has_vis_words,
            has_scale_reg,
            scale_reg,
            b1,
            one_m_b1,
            b2,
            one_m_b2,
            eps,
        ).launch(grid=[(n_gauss + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_proj_3dgs_adam_call(
    n_gauss: int,
    width: int,
    height: int,
    eps2d: float,
    calc_comp: bool,
    has_vis_words: bool,
    scale_reg: float,
    b1: float,
    b2: float,
    eps: float,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_proj_3dgs_adam,
        compile_key=launch_proj_3dgs_adam,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((n_gauss * 3,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss if calc_comp else 1,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss * 4,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss * 3,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss * 4,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss * 4,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss * 3,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss * 3,), jnp.float32),
        ),
        input_output_aliases={1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7},
        use_static_tensors=True,
        vmap_method="sequential",
        n_gauss=n_gauss,
        width=width,
        height=height,
        eps2d=float(eps2d),
        calc_comp=calc_comp,
        has_vis_words=has_vis_words,
        has_scale_reg=scale_reg > 0.0,
        scale_reg=float(scale_reg),
        b1=float(b1),
        one_m_b1=float(1.0 - b1),
        b2=float(b2),
        one_m_b2=float(1.0 - b2),
        eps=float(eps),
    )


def _projection_adam_cute(
    params: dict[str, Array],
    exp_avgs: dict[str, Array],
    exp_avg_sqs: dict[str, Array],
    viewmats: Array,
    Ks: Array,
    radii: Array,
    conics: Array,
    g_means2d: Array,
    g_conics: Array,
    *,
    g_opacities: Array | None = None,
    width: int,
    height: int,
    n_active: Array,
    lrs: Array,
    b1: float,
    b2: float,
    eps: float,
    calc_comp: bool = False,
    eps2d: float = 0.3,
    scale_reg: float = 0.0,
    vis_words: Array | None = None,
):
    """Trainer-only fused 3DGS projection pullback + in-place quats/scales Adam."""
    n = int(params["means"].shape[0])
    if n == 0:
        return jnp.zeros((0, 3), jnp.float32), g_opacities, params, exp_avgs, exp_avg_sqs
    eff_comp = bool(calc_comp and g_opacities is not None)
    use_words = bool(vis_words is not None and int(vis_words.size) == (n + 31) // 32)
    dummy = jnp.zeros((1,), dtype=jnp.float32)
    rad_arg = (
        vis_words.astype(jnp.int32).reshape(-1)
        if (use_words and vis_words is not None)
        else radii.astype(jnp.int32).reshape(-1)
    )
    call = _get_proj_3dgs_adam_call(
        n,
        int(width),
        int(height),
        float(eps2d),
        eff_comp,
        use_words,
        float(scale_reg),
        float(b1),
        float(b2),
        float(eps),
    )
    gm, gop, q_new, s_new, mq_new, vq_new, ms_new, vs_new = call(
        params["means"].astype(jnp.float32).reshape(-1),
        params["quats"].astype(jnp.float32).reshape(-1),
        params["scales"].astype(jnp.float32).reshape(-1),
        exp_avgs["quats"].astype(jnp.float32).reshape(-1),
        exp_avg_sqs["quats"].astype(jnp.float32).reshape(-1),
        exp_avgs["scales"].astype(jnp.float32).reshape(-1),
        exp_avg_sqs["scales"].astype(jnp.float32).reshape(-1),
        viewmats.astype(jnp.float32).reshape(-1),
        Ks.astype(jnp.float32).reshape(-1),
        params["opacities"].astype(jnp.float32).reshape(-1) if eff_comp else dummy,
        rad_arg,
        conics.astype(jnp.float32).reshape(-1),
        g_means2d.astype(jnp.float32).reshape(-1),
        g_conics.astype(jnp.float32).reshape(-1),
        g_opacities.astype(jnp.float32).reshape(-1)
        if (eff_comp and g_opacities is not None)
        else dummy,
        lrs.astype(jnp.float32).reshape(6),
        jnp.asarray(n_active, dtype=jnp.int32).reshape(1),
    )
    g_op_out = (
        gop.reshape(g_opacities.shape) if (eff_comp and g_opacities is not None) else g_opacities
    )
    return (
        gm.reshape(n, 3),
        g_op_out,
        {**params, "quats": q_new.reshape(n, 4), "scales": s_new.reshape(n, 3)},
        {**exp_avgs, "quats": mq_new.reshape(n, 4), "scales": ms_new.reshape(n, 3)},
        {**exp_avg_sqs, "quats": vq_new.reshape(n, 4), "scales": vs_new.reshape(n, 3)},
    )


__all__ = ["_projection_adam_cute", "fully_fused_projection_cute"]
