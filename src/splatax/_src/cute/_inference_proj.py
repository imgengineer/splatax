# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL fused inference projection/SH kernel and FP16 helpers."""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from jax import Array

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
from . import half2
from ._common import (
    _ld_global_v2_i32,
    _ld_global_v4_i32,
    _st_global_v2_f32,
    _st_global_v2_i32,
    _st_global_v4_f32,
)
from ._isect_accutile import _accutile_process


@cute.jit
def _f16_bits_to_f32(h: cutlass.Uint32) -> cute.Float32:
    """1-cycle hardware PTX cvt.f32.f16 binary16 uint16 bit-pattern -> float32 decode."""
    return half2.get(h, False)


@cute.jit
def _decode_ho_u(
    u: cutlass.Uint32,
    scale_val: cute.Float32,
    spread: cutlass.Constexpr,
    inv_norm: cutlass.Constexpr,
    offset: cutlass.Constexpr,
) -> cute.Float32:
    v = (cute.Float32(u) * cute.Float32(spread)) * cute.Float32(inv_norm) + cute.Float32(offset)
    v2 = v * v
    if v < cute.Float32(0.0):
        v2 = -v2
    return v2 * scale_val


@cute.jit
def _eval_sh_basis_k(k_i: cutlass.Constexpr, x, y, z) -> cute.Float32:
    """Evaluate a single real SH basis function ``Y_k(x, y, z)`` on demand (avoids 16 live regs)."""
    if cutlass.const_expr(k_i == 0):
        return cute.Float32(SH_C0)
    if cutlass.const_expr(k_i == 1):
        return cute.Float32(-_C1) * y
    if cutlass.const_expr(k_i == 2):
        return cute.Float32(_C1) * z
    if cutlass.const_expr(k_i == 3):
        return cute.Float32(-_C1) * x
    if cutlass.const_expr(k_i == 4):
        return cute.Float32(_C2_0) * (x * y)
    if cutlass.const_expr(k_i == 5):
        return cute.Float32(-_C2_0) * (y * z)
    if cutlass.const_expr(k_i == 6):
        return cute.Float32(_C2_2) * (z * z) - cute.Float32(_C2_2B)
    if cutlass.const_expr(k_i == 7):
        return cute.Float32(-_C2_0) * (x * z)
    if cutlass.const_expr(k_i == 8):
        return cute.Float32(_C2_4) * (x * x - y * y)
    xx = x * x
    yy = y * y
    zz = z * z
    c1 = xx - yy
    if cutlass.const_expr(k_i == 9):
        s1 = cute.Float32(2.0) * (x * y)
        return cute.Float32(_C3_0) * (x * s1 + y * c1)
    if cutlass.const_expr(k_i == 10):
        s1 = cute.Float32(2.0) * (x * y)
        return cute.Float32(_C3_1) * z * s1
    if cutlass.const_expr(k_i == 11):
        return (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * y
    if cutlass.const_expr(k_i == 12):
        return z * (cute.Float32(_C3_3A) * zz - cute.Float32(_C3_3B))
    if cutlass.const_expr(k_i == 13):
        return (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * x
    if cutlass.const_expr(k_i == 14):
        return cute.Float32(_C3_1) * z * c1
    s1 = cute.Float32(2.0) * (x * y)
    return cute.Float32(_C3_0) * (x * c1 - y * s1)


@cute.kernel
def _infer_proj_sh_kernel(
    means_planar: cute.Tensor,  # [3 * N] f32
    qso_packed: cute.Tensor,  # [N * 8] f16
    colors_f16: cute.Tensor,  # [N * 4] or [N * 48] f16 (or [1] f16)
    colors_f32: cute.Tensor,  # [N * K * 3] f32 (or [1] f32)
    packed_u32: cute.Tensor,  # [2*N*4] or [N*4] u32 (or [1] u32)
    decode_scales: cute.Tensor,  # [48] f16 (or [1] f16)
    viewmat: cute.Tensor,  # [16] f32
    K_mat: cute.Tensor,  # [9] f32
    out_radii: cute.Tensor,  # [N * 2] i32 (or [1] when omit_rad=True)
    out_means2d: cute.Tensor,  # [N * 2] f32 (or [1] when omit_soa=True)
    out_depths: cute.Tensor,  # [N] f32
    out_conics: cute.Tensor,  # [N * 3] f32 (or [1] when omit_soa=True)
    out_opacities: cute.Tensor,  # [N] f32 (or [1] when omit_soa=True)
    out_rgb: cute.Tensor,  # [N * 3] f32 (or [1] when write_aos=True)
    out_aos: cute.Tensor,  # [N * 8] f32 (or [1] when write_aos=False)
    out_counts: cute.Tensor,  # [N] i32 (or [1] when has_tc=False)
    n_gauss: int,
    width: int,
    height: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    tc_ts: int,
    tc_tw: int,
    tc_th: int,
    color_mode: cutlass.Constexpr,  # 0: rgb_f16, 1: sh_f32, 2: sh3_f16, 3: 32b_u32, 4: 16b_u32
    k_stride: cutlass.Constexpr,
    eff_deg: cutlass.Constexpr,  # -1..3
    write_aos: cutlass.Constexpr = False,
    skip_culled: cutlass.Constexpr = False,
    has_tc: cutlass.Constexpr = False,
    tc_inl: cutlass.Constexpr = False,
    omit_soa: cutlass.Constexpr = False,
    omit_rad: cutlass.Constexpr = False,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 128 + tid
    if i < n_gauss:
        # Load only viewmat row 2 for early depth culling (keeps 8 regs free across cull).
        R20 = viewmat[8]
        R21 = viewmat[9]
        R22 = viewmat[10]
        t2 = viewmat[11]

        # Coalesced planar means read
        mx = means_planar[i]
        my = means_planar[n_gauss + i]
        mz = means_planar[2 * n_gauss + i]

        tz = R20 * mx + R21 * my + R22 * mz + t2
        valid = tz > cute.Float32(0.0) and tz >= near_plane and tz <= far_plane

        iz0 = cutlass.Int32(0)
        z0 = cute.Float32(0.0)
        rx_i = iz0
        ry_i = iz0
        u2d = z0
        v2d = z0
        con0 = z0
        con1 = z0
        con2 = z0
        opac = z0

        if valid:
            # Single 128-bit load of 8 f16s: [qw, qx, qy, qz, sx, sy, sz, opac]
            qw0, qw1, qw2, qw3 = _ld_global_v4_i32(qso_packed.iterator + i * 8)
            opac = half2.get(cutlass.Uint32(qw3), True)
            if opac < cute.Float32(ALPHA_THRESHOLD):
                valid = False
            else:
                R00 = viewmat[0]
                R01 = viewmat[1]
                R02 = viewmat[2]
                t0 = viewmat[3]
                R10 = viewmat[4]
                R11 = viewmat[5]
                R12 = viewmat[6]
                t1 = viewmat[7]

                tx = R00 * mx + R01 * my + R02 * mz + t0
                ty = R10 * mx + R11 * my + R12 * mz + t1

                fx = K_mat[0]
                fy = K_mat[4]
                cx = K_mat[2]
                cy = K_mat[5]

                safe_tz = tz if cute.abs(tz) > cute.Float32(1e-8) else cute.Float32(1e-8)
                rz = cute.Float32(1.0) / safe_tz
                rz2 = rz * rz
                wf = cute.Float32(width)
                hf = cute.Float32(height)
                inv_fx = cute.Float32(1.0) / fx
                inv_fy = cute.Float32(1.0) / fy
                tan_fovx = cute.Float32(0.5) * wf * inv_fx
                tan_fovy = cute.Float32(0.5) * hf * inv_fy
                lim_xp = (wf - cx) * inv_fx + cute.Float32(0.3) * tan_fovx
                lim_xn = cx * inv_fx + cute.Float32(0.3) * tan_fovx
                lim_yp = (hf - cy) * inv_fy + cute.Float32(0.3) * tan_fovy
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

                # Fused 2x3 transform: JR = J @ R, T = JR @ (R_q @ diag(s)), C = T @ T^T + eps2d*I
                jr00 = j00 * R00 + j02 * R20
                jr01 = j00 * R01 + j02 * R21
                jr02 = j00 * R02 + j02 * R22
                jr10 = j11 * R10 + j12 * R20
                jr11 = j11 * R11 + j12 * R21
                jr12 = j11 * R12 + j12 * R22

                u_qw0 = cutlass.Uint32(qw0)
                u_qw1 = cutlass.Uint32(qw1)
                u_qw2 = cutlass.Uint32(qw2)
                qw = half2.get(u_qw0, False)
                qx = half2.get(u_qw0, True)
                qy = half2.get(u_qw1, False)
                qz = half2.get(u_qw1, True)
                sx = half2.get(u_qw2, False)
                sy = half2.get(u_qw2, True)
                sz = half2.get(cutlass.Uint32(qw3), False)

                q_inv = cute.rsqrt(
                    cute.max(qw * qw + qx * qx + qy * qy + qz * qz, cute.Float32(1e-12))
                )
                w = qw * q_inv
                x = qx * q_inv
                y = qy * q_inv
                z = qz * q_inv
                xx = x * x
                yy = y * y
                zz = z * z
                xy = x * y
                xz = x * z
                yz = y * z
                wx = w * x
                wy = w * y
                wz = w * z

                q00 = cute.Float32(1.0) - cute.Float32(2.0) * (yy + zz)
                q01 = cute.Float32(2.0) * (xy - wz)
                q02 = cute.Float32(2.0) * (xz + wy)
                q10 = cute.Float32(2.0) * (xy + wz)
                q11 = cute.Float32(1.0) - cute.Float32(2.0) * (xx + zz)
                q12 = cute.Float32(2.0) * (yz - wx)
                q20 = cute.Float32(2.0) * (xz - wy)
                q21 = cute.Float32(2.0) * (yz + wx)
                q22 = cute.Float32(1.0) - cute.Float32(2.0) * (xx + yy)

                t00 = (jr00 * q00 + jr01 * q10 + jr02 * q20) * sx
                t01 = (jr00 * q01 + jr01 * q11 + jr02 * q21) * sy
                t02 = (jr00 * q02 + jr01 * q12 + jr02 * q22) * sz
                t10 = (jr10 * q00 + jr11 * q10 + jr12 * q20) * sx
                t11 = (jr10 * q01 + jr11 * q11 + jr12 * q21) * sy
                t12 = (jr10 * q02 + jr11 * q12 + jr12 * q22) * sz

                c00 = t00 * t00 + t01 * t01 + t02 * t02 + eps2d
                c01 = t00 * t10 + t01 * t11 + t02 * t12
                c11 = t10 * t10 + t11 * t11 + t12 * t12 + eps2d
                det_blur = c00 * c11 - c01 * c01

                if det_blur > z0:
                    ext = cute.min(
                        cute.Float32(GAUSSIAN_EXTEND),
                        cute.sqrt(
                            cute.Float32(2.0) * cute.log(opac * cute.Float32(1.0 / ALPHA_THRESHOLD))
                        ),
                    )
                    rxf = cute.ceil(ext * cute.sqrt(cute.max(c00, z0)))
                    ryf = cute.ceil(ext * cute.sqrt(cute.max(c11, z0)))
                    if (
                        (rxf > radius_clip or ryf > radius_clip)
                        and (u2d + rxf > z0)
                        and (u2d - rxf < wf)
                        and (v2d + ryf > z0)
                        and (v2d - ryf < hf)
                    ):
                        inv_det = cute.Float32(1.0) / det_blur
                        con0 = c11 * inv_det
                        con1 = -c01 * inv_det
                        con2 = c00 * inv_det
                        rx_i = cutlass.Int32(rxf)
                        ry_i = cutlass.Int32(ryf)
                    else:
                        valid = False
                else:
                    valid = False

        if not valid:
            if cutlass.const_expr(not omit_rad):
                _st_global_v2_i32(out_radii.iterator + i * 2, iz0, iz0)
            if cutlass.const_expr(has_tc):
                out_counts[i] = iz0
            if cutlass.const_expr(not skip_culled):
                if cutlass.const_expr(not omit_soa):
                    _st_global_v2_f32(out_means2d.iterator + i * 2, z0, z0)
                    out_conics[i * 3] = z0
                    out_conics[i * 3 + 1] = z0
                    out_conics[i * 3 + 2] = z0
                    out_opacities[i] = z0
                out_depths[i] = z0
                if cutlass.const_expr(write_aos):
                    _st_global_v4_f32(out_aos.iterator + i * 8, z0, z0, z0, z0)
                    _st_global_v4_f32(out_aos.iterator + i * 8 + 4, z0, z0, z0, z0)
                else:
                    out_rgb[i * 3] = z0
                    out_rgb[i * 3 + 1] = z0
                    out_rgb[i * 3 + 2] = z0
        else:
            if cutlass.const_expr(not omit_rad):
                _st_global_v2_i32(out_radii.iterator + i * 2, rx_i, ry_i)
            if cutlass.const_expr(not omit_soa):
                _st_global_v2_f32(out_means2d.iterator + i * 2, u2d, v2d)
                out_conics[i * 3] = con0
                out_conics[i * 3 + 1] = con1
                out_conics[i * 3 + 2] = con2
                out_opacities[i] = opac

            emit_sh = True
            if cutlass.const_expr(has_tc):
                tc_val = iz0
                if rx_i > iz0 and ry_i > iz0:
                    tc_val = _accutile_process(
                        u2d,
                        v2d,
                        con0,
                        con1,
                        con2,
                        opac,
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
                out_counts[i] = tc_val
                if cutlass.const_expr(skip_culled):
                    emit_sh = tc_val != iz0

            if emit_sh:
                out_depths[i] = tz

                rgb_r = z0
                rgb_g = z0
                rgb_b = z0
                # Color / SH evaluation only for visible Gaussians hitting >= 1 tile
                if cutlass.const_expr(color_mode == 0):
                    cw0, cw1 = _ld_global_v2_i32(colors_f16.iterator + i * 4)
                    u_cw0 = cutlass.Uint32(cw0)
                    rgb_r = half2.get(u_cw0, False)
                    rgb_g = half2.get(u_cw0, True)
                    rgb_b = half2.get(cutlass.Uint32(cw1), False)
                else:
                    num_bases: cutlass.Constexpr = (eff_deg + 1) * (eff_deg + 1)
                    sh_x = z0
                    sh_y = z0
                    sh_z = z0
                    if cutlass.const_expr(eff_deg >= 1):
                        # Reload viewmat rows 0..1 from L1 broadcast only for visible rows
                        sR00 = viewmat[0]
                        sR01 = viewmat[1]
                        sR02 = viewmat[2]
                        st0 = viewmat[3]
                        sR10 = viewmat[4]
                        sR11 = viewmat[5]
                        sR12 = viewmat[6]
                        st1 = viewmat[7]
                        oc0 = -(sR00 * st0 + sR10 * st1 + R20 * t2)
                        oc1 = -(sR01 * st0 + sR11 * st1 + R21 * t2)
                        oc2 = -(sR02 * st0 + sR12 * st1 + R22 * t2)
                        dx_s = mx - oc0
                        dy_s = my - oc1
                        dz_s = mz - oc2
                        d_inv = cute.rsqrt(
                            cute.max(dx_s * dx_s + dy_s * dy_s + dz_s * dz_s, cute.Float32(1e-12))
                        )
                        sh_x = dx_s * d_inv
                        sh_y = dy_s * d_inv
                        sh_z = dz_s * d_inv

                    if cutlass.const_expr(color_mode == 1):
                        # FP32 SH (degrees 0, 1, 2)
                        base_c = i * k_stride * 3
                        r_acc = cute.Float32(0.5)
                        g_acc = cute.Float32(0.5)
                        b_acc = cute.Float32(0.5)
                        for k in cutlass.range_constexpr(num_bases):
                            bk = _eval_sh_basis_k(k, sh_x, sh_y, sh_z)
                            r_acc += bk * colors_f32[base_c + k * 3]
                            g_acc += bk * colors_f32[base_c + k * 3 + 1]
                            b_acc += bk * colors_f32[base_c + k * 3 + 2]
                        rgb_r = cute.max(r_acc, z0)
                        rgb_g = cute.max(g_acc, z0)
                        rgb_b = cute.max(b_acc, z0)
                    elif cutlass.const_expr(color_mode == 2):
                        # Native FP16 SH3 with 128-bit streaming loads (zero bv/vals arrays!)
                        base_c = i * 48
                        n_elems: cutlass.Constexpr = 3 * num_bases
                        n_v4: cutlass.Constexpr = n_elems // 8
                        rem_elems: cutlass.Constexpr = n_elems - n_v4 * 8
                        r_acc = cute.Float32(0.5)
                        g_acc = cute.Float32(0.5)
                        b_acc = cute.Float32(0.5)
                        for blk in cutlass.range_constexpr(n_v4):
                            v0, v1, v2, v3 = _ld_global_v4_i32(
                                colors_f16.iterator + base_c + blk * 8
                            )
                            words4 = (v0, v1, v2, v3)
                            for wi in cutlass.range_constexpr(4):
                                wu = cutlass.Uint32(words4[wi])
                                for hi in cutlass.range_constexpr(2):
                                    e_idx: cutlass.Constexpr = blk * 8 + wi * 2 + hi
                                    k_idx: cutlass.Constexpr = e_idx // 3
                                    ch: cutlass.Constexpr = e_idx % 3
                                    bk = _eval_sh_basis_k(k_idx, sh_x, sh_y, sh_z)
                                    fv = half2.get(wu, hi == 1)
                                    if cutlass.const_expr(ch == 0):
                                        r_acc = r_acc + bk * fv
                                    elif cutlass.const_expr(ch == 1):
                                        g_acc = g_acc + bk * fv
                                    else:
                                        b_acc = b_acc + bk * fv
                        if cutlass.const_expr(rem_elems > 0):
                            v0, v1 = _ld_global_v2_i32(colors_f16.iterator + base_c + n_v4 * 8)
                            words2 = (v0, v1)
                            for wi in cutlass.range_constexpr(2):
                                wu = cutlass.Uint32(words2[wi])
                                for hi in cutlass.range_constexpr(2):
                                    e_idx: cutlass.Constexpr = n_v4 * 8 + wi * 2 + hi
                                    if cutlass.const_expr(e_idx < n_elems):
                                        k_idx: cutlass.Constexpr = e_idx // 3
                                        ch: cutlass.Constexpr = e_idx % 3
                                        bk = _eval_sh_basis_k(k_idx, sh_x, sh_y, sh_z)
                                        fv = half2.get(wu, hi == 1)
                                        if cutlass.const_expr(ch == 0):
                                            r_acc = r_acc + bk * fv
                                        elif cutlass.const_expr(ch == 1):
                                            g_acc = g_acc + bk * fv
                                        else:
                                            b_acc = b_acc + bk * fv
                        rgb_r = cute.max(r_acc, z0)
                        rgb_g = cute.max(g_acc, z0)
                        rgb_b = cute.max(b_acc, z0)
                    elif cutlass.const_expr(color_mode == 3):
                        # In-register PACKED_32B YCoCg SH3 decode & eval (2x 128-bit loads)
                        base0 = i * 4
                        base1 = (n_gauss + i) * 4
                        if cutlass.const_expr(num_bases > 1):
                            w0, w1, w2, w3 = _ld_global_v4_i32(packed_u32.iterator + base0)
                            w4, w5, w6, w7 = _ld_global_v4_i32(packed_u32.iterator + base1)
                            b0 = cutlass.Uint32(w0)
                            b1 = cutlass.Uint32(w1)
                            b2 = cutlass.Uint32(w2)
                            b3 = cutlass.Uint32(w3)
                            b4 = cutlass.Uint32(w4)
                            b5 = cutlass.Uint32(w5)
                            b6 = cutlass.Uint32(w6)
                            b7 = cutlass.Uint32(w7)
                        else:
                            b0 = packed_u32[base0]
                            b4 = packed_u32[base1]
                            b1 = cutlass.Uint32(0)
                            b2 = cutlass.Uint32(0)
                            b3 = cutlass.Uint32(0)
                            b5 = cutlass.Uint32(0)
                            b6 = cutlass.Uint32(0)
                            b7 = cutlass.Uint32(0)

                        acc_y = _f16_bits_to_f32(b0 & cutlass.Uint32(0xFFFF))
                        acc_co = _f16_bits_to_f32(
                            (b0 >> cutlass.Uint32(15)) & cutlass.Uint32(0xFFFE)
                        )
                        acc_cg = _f16_bits_to_f32(
                            ((b0 >> cutlass.Uint32(16)) & cutlass.Uint32(0x8000))
                            | ((b4 >> cutlass.Uint32(15)) & cutlass.Uint32(0x7FFE))
                        )
                        if cutlass.const_expr(num_bases > 1):
                            # k = 1
                            k1_raw = (b4 >> cutlass.Uint32(30)) | (b5 << cutlass.Uint32(2))
                            uy1 = k1_raw & cutlass.Uint32(0x3F)
                            uco1 = (k1_raw >> cutlass.Uint32(6)) & cutlass.Uint32(0xF)
                            ucg1 = (k1_raw >> cutlass.Uint32(10)) & cutlass.Uint32(0xF)
                            bv1 = _eval_sh_basis_k(1, sh_x, sh_y, sh_z)
                            acc_y += bv1 * _decode_ho_u(
                                uy1, cute.Float32(decode_scales[1]), 4.0, 1.0 / 124.0, -32.0 / 31.0
                            )
                            acc_co += bv1 * _decode_ho_u(
                                uco1, cute.Float32(decode_scales[17]), 16.0, 1.0 / 112.0, -8.0 / 7.0
                            )
                            acc_cg += bv1 * _decode_ho_u(
                                ucg1, cute.Float32(decode_scales[33]), 16.0, 1.0 / 112.0, -8.0 / 7.0
                            )

                            # k = 2 .. num_bases - 1
                            for j in cutlass.range_constexpr(num_bases - 2):
                                k_idx: cutlass.Constexpr = j + 2
                                byte_v = cutlass.Uint32(0)
                                if cutlass.const_expr(j < 4):
                                    byte_v = (b1 >> cutlass.Uint32(j * 8)) & cutlass.Uint32(0xFF)
                                elif cutlass.const_expr(j < 8):
                                    byte_v = (b2 >> cutlass.Uint32((j - 4) * 8)) & cutlass.Uint32(
                                        0xFF
                                    )
                                elif cutlass.const_expr(j < 12):
                                    byte_v = (b3 >> cutlass.Uint32((j - 8) * 8)) & cutlass.Uint32(
                                        0xFF
                                    )
                                else:
                                    byte_v = (b4 >> cutlass.Uint32((j - 12) * 8)) & cutlass.Uint32(
                                        0xFF
                                    )
                                uco = byte_v >> cutlass.Uint32(4)
                                ucg = byte_v & cutlass.Uint32(0xF)

                                bit_off: cutlass.Constexpr = 12 + j * 6
                                wi: cutlass.Constexpr = bit_off // 32
                                sh: cutlass.Constexpr = bit_off % 32
                                w_cur = (
                                    b5
                                    if cutlass.const_expr(wi == 0)
                                    else (b6 if cutlass.const_expr(wi == 1) else b7)
                                )
                                w_nxt = (
                                    b6
                                    if cutlass.const_expr(wi == 0)
                                    else (b7 if cutlass.const_expr(wi == 1) else cutlass.Uint32(0))
                                )
                                if cutlass.const_expr(sh <= 26):
                                    uy = (w_cur >> cutlass.Uint32(sh)) & cutlass.Uint32(0x3F)
                                else:
                                    uy = (
                                        (w_cur >> cutlass.Uint32(sh))
                                        | (w_nxt << cutlass.Uint32(32 - sh))
                                    ) & cutlass.Uint32(0x3F)

                                bvk = _eval_sh_basis_k(k_idx, sh_x, sh_y, sh_z)
                                acc_y += bvk * _decode_ho_u(
                                    uy,
                                    cute.Float32(decode_scales[k_idx]),
                                    4.0,
                                    1.0 / 124.0,
                                    -32.0 / 31.0,
                                )
                                acc_co += bvk * _decode_ho_u(
                                    uco,
                                    cute.Float32(decode_scales[16 + k_idx]),
                                    16.0,
                                    1.0 / 112.0,
                                    -8.0 / 7.0,
                                )
                                acc_cg += bvk * _decode_ho_u(
                                    ucg,
                                    cute.Float32(decode_scales[32 + k_idx]),
                                    16.0,
                                    1.0 / 112.0,
                                    -8.0 / 7.0,
                                )

                        y_sub_cg = acc_y - acc_cg
                        rgb_r = cute.max(y_sub_cg + acc_co, z0)
                        rgb_g = cute.max(acc_y + acc_cg, z0)
                        rgb_b = cute.max(y_sub_cg - acc_co, z0)
                    else:
                        # In-register PACKED_16B Y-only SH3 decode & eval (1x 128-bit load)
                        base0 = i * 4
                        if cutlass.const_expr(num_bases > 1):
                            w0, w1, w2, w3 = _ld_global_v4_i32(packed_u32.iterator + base0)
                            b0 = cutlass.Uint32(w0)
                            b1 = cutlass.Uint32(w1)
                            b2 = cutlass.Uint32(w2)
                            b3 = cutlass.Uint32(w3)
                        else:
                            w0, w1 = _ld_global_v2_i32(packed_u32.iterator + base0)
                            b0 = cutlass.Uint32(w0)
                            b1 = cutlass.Uint32(w1)
                            b2 = cutlass.Uint32(0)
                            b3 = cutlass.Uint32(0)

                        acc_y = _f16_bits_to_f32(b0 & cutlass.Uint32(0xFFFF))
                        acc_co = _f16_bits_to_f32(
                            ((b0 >> cutlass.Uint32(16)) & cutlass.Uint32(0x7FF))
                            << cutlass.Uint32(5)
                        )
                        cg11 = (b0 >> cutlass.Uint32(27)) | (
                            (b1 & cutlass.Uint32(0x3F)) << cutlass.Uint32(5)
                        )
                        acc_cg = _f16_bits_to_f32(
                            (cg11 & cutlass.Uint32(0x7FF)) << cutlass.Uint32(5)
                        )

                        if cutlass.const_expr(num_bases > 1):
                            s0 = (b1 >> cutlass.Uint32(6)) | (b2 << cutlass.Uint32(26))
                            s1 = (b2 >> cutlass.Uint32(6)) | (b3 << cutlass.Uint32(26))
                            s2 = b3 >> cutlass.Uint32(6)
                            for j in cutlass.range_constexpr(num_bases - 1):
                                k_idx: cutlass.Constexpr = j + 1
                                bit_off: cutlass.Constexpr = j * 6
                                wi: cutlass.Constexpr = bit_off // 32
                                sh: cutlass.Constexpr = bit_off % 32
                                w_cur = (
                                    s0
                                    if cutlass.const_expr(wi == 0)
                                    else (s1 if cutlass.const_expr(wi == 1) else s2)
                                )
                                w_nxt = (
                                    s1
                                    if cutlass.const_expr(wi == 0)
                                    else (s2 if cutlass.const_expr(wi == 1) else cutlass.Uint32(0))
                                )
                                if cutlass.const_expr(sh <= 26):
                                    uy = (w_cur >> cutlass.Uint32(sh)) & cutlass.Uint32(0x3F)
                                else:
                                    uy = (
                                        (w_cur >> cutlass.Uint32(sh))
                                        | (w_nxt << cutlass.Uint32(32 - sh))
                                    ) & cutlass.Uint32(0x3F)
                                acc_y += _eval_sh_basis_k(k_idx, sh_x, sh_y, sh_z) * _decode_ho_u(
                                    uy,
                                    cute.Float32(decode_scales[k_idx]),
                                    4.0,
                                    1.0 / 124.0,
                                    -32.0 / 31.0,
                                )

                        y_sub_cg = acc_y - acc_cg
                        rgb_r = cute.max(y_sub_cg + acc_co, z0)
                        rgb_g = cute.max(acc_y + acc_cg, z0)
                        rgb_b = cute.max(y_sub_cg - acc_co, z0)

                if cutlass.const_expr(write_aos):
                    aos_base = i * 8
                    _st_global_v4_f32(out_aos.iterator + aos_base, u2d, v2d, con0, con1)
                    _st_global_v4_f32(
                        out_aos.iterator + aos_base + 4,
                        con2,
                        opac,
                        half2.bits_float(half2.pack(rgb_r, rgb_g)),
                        half2.bits_float(half2.pack(rgb_b, z0)),
                    )
                else:
                    out_rgb[i * 3] = rgb_r
                    out_rgb[i * 3 + 1] = rgb_g
                    out_rgb[i * 3 + 2] = rgb_b


@cute.jit
def launch_infer_proj_sh(
    stream: cuda.CUstream,
    means_planar: cute.Tensor,
    qso_packed: cute.Tensor,
    colors_f16: cute.Tensor,
    colors_f32: cute.Tensor,
    packed_u32: cute.Tensor,
    decode_scales: cute.Tensor,
    viewmat: cute.Tensor,
    K_mat: cute.Tensor,
    out_radii: cute.Tensor,
    out_means2d: cute.Tensor,
    out_depths: cute.Tensor,
    out_conics: cute.Tensor,
    out_opacities: cute.Tensor,
    out_rgb: cute.Tensor,
    out_aos: cute.Tensor,
    out_counts: cute.Tensor,
    *,
    n_gauss: int,
    width: int,
    height: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    tc_ts: int,
    tc_tw: int,
    tc_th: int,
    color_mode: cutlass.Constexpr,
    k_stride: cutlass.Constexpr,
    eff_deg: cutlass.Constexpr,
    write_aos: cutlass.Constexpr = False,
    skip_culled: cutlass.Constexpr = False,
    has_tc: cutlass.Constexpr = False,
    tc_inl: cutlass.Constexpr = False,
    omit_soa: cutlass.Constexpr = False,
    omit_rad: cutlass.Constexpr = False,
):
    if n_gauss > 0:
        _infer_proj_sh_kernel(
            means_planar,
            qso_packed,
            colors_f16,
            colors_f32,
            packed_u32,
            decode_scales,
            viewmat,
            K_mat,
            out_radii,
            out_means2d,
            out_depths,
            out_conics,
            out_opacities,
            out_rgb,
            out_aos,
            out_counts,
            n_gauss,
            width,
            height,
            eps2d,
            near_plane,
            far_plane,
            radius_clip,
            tc_ts,
            tc_tw,
            tc_th,
            color_mode,
            k_stride,
            eff_deg,
            write_aos,
            skip_culled,
            has_tc,
            tc_inl,
            omit_soa,
            omit_rad,
        ).launch(grid=[(n_gauss + 127) // 128, 1, 1], block=[128, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_infer_proj_sh_call(
    n_gauss: int,
    width: int,
    height: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    color_mode: int,
    k_stride: int,
    eff_deg: int,
    write_aos: bool = False,
    skip_culled: bool = False,
    tc_ts: int = 0,
    tc_tw: int = 0,
    tc_th: int = 0,
    tc_inl: bool = False,
    omit_soa: bool = False,
    omit_rad: bool = False,
):
    from cutlass.jax import cutlass_call

    has_tc = tc_ts > 0
    return cutlass_call(
        launch_infer_proj_sh,
        compile_key=launch_infer_proj_sh,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((1 if omit_rad else n_gauss * 2,), jnp.int32),
            jax.ShapeDtypeStruct((1 if omit_soa else n_gauss * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss,), jnp.float32),
            jax.ShapeDtypeStruct((1 if omit_soa else n_gauss * 3,), jnp.float32),
            jax.ShapeDtypeStruct((1 if omit_soa else n_gauss,), jnp.float32),
            jax.ShapeDtypeStruct((1 if write_aos else n_gauss * 3,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss * 8 if write_aos else 1,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss if has_tc else 1,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_gauss=n_gauss,
        width=width,
        height=height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        tc_ts=tc_ts,
        tc_tw=tc_tw,
        tc_th=tc_th,
        color_mode=color_mode,
        k_stride=k_stride,
        eff_deg=eff_deg,
        write_aos=write_aos,
        skip_culled=skip_culled,
        has_tc=has_tc,
        tc_inl=bool(tc_inl and has_tc),
        omit_soa=omit_soa,
        omit_rad=omit_rad,
    )


def infer_proj_sh_cute(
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

    dummy_f16 = jnp.zeros((1,), dtype=jnp.float16)
    dummy_f32 = jnp.zeros((1,), dtype=jnp.float32)
    dummy_u32 = jnp.zeros((1,), dtype=jnp.uint32)

    if color_mode == 0:
        c_f16 = colors_packed.astype(jnp.float16).reshape(-1)
        c_f32, p_u32, d_sc = dummy_f32, dummy_u32, dummy_f16
        k_stride = 1
        eff_deg = -1
    elif color_mode == 1:
        c_f16, c_f32, p_u32, d_sc = (
            dummy_f16,
            colors_packed.astype(jnp.float32).reshape(-1),
            dummy_u32,
            dummy_f16,
        )
        k_stride = (scene_sh_degree + 1) ** 2
        eff_deg = min(eff_sh_degree, scene_sh_degree)
    elif color_mode == 2:
        c_f16 = colors_packed.astype(jnp.float16).reshape(-1)
        c_f32, p_u32, d_sc = dummy_f32, dummy_u32, dummy_f16
        k_stride = 16
        eff_deg = min(eff_sh_degree, 3)
    else:
        assert sh_compressed is not None
        packed_bits, decode_scales = sh_compressed
        c_f16, c_f32 = dummy_f16, dummy_f32
        p_u32 = packed_bits.astype(jnp.uint32).reshape(-1)
        d_sc = decode_scales.astype(jnp.float16).reshape(-1)
        k_stride = 16
        eff_deg = min(eff_sh_degree, 3)

    write_aos = bool(return_aos)
    skip_culled = bool(skip_culled_writes)
    omit_soa = bool(write_aos and skip_soa_when_aos)
    omit_rad = bool(omit_soa and has_tc)
    tc_ts, tc_tw, tc_th, tc_inl = (
        (
            int(tile_count_spec[0]),
            int(tile_count_spec[1]),
            int(tile_count_spec[2]),
            bool(tile_count_spec[3]),
        )
        if tile_count_spec is not None
        else (0, 0, 0, False)
    )

    call = _get_infer_proj_sh_call(
        n_gauss,
        int(width),
        int(height),
        float(eps2d),
        float(near_plane),
        float(far_plane),
        float(radius_clip),
        int(color_mode),
        int(k_stride),
        int(eff_deg),
        write_aos,
        skip_culled,
        tc_ts,
        tc_tw,
        tc_th,
        tc_inl,
        omit_soa,
        omit_rad,
    )
    radii, means2d, depths, conics, opacities, rgb, aos, counts = call(
        means_planar.astype(jnp.float32).reshape(-1),
        qso_packed.astype(jnp.float16).reshape(-1),
        c_f16,
        c_f32,
        p_u32,
        d_sc,
        viewmat.astype(jnp.float32).reshape(-1),
        K.astype(jnp.float32).reshape(-1),
    )
    last_out = aos.reshape(1, n_gauss, 8) if write_aos else rgb.reshape(1, n_gauss, 3)
    base_res: tuple[Array, ...] = (
        radii if omit_rad else radii.reshape(1, n_gauss, 2),
        means2d if omit_soa else means2d.reshape(1, n_gauss, 2),
        depths.reshape(1, n_gauss),
        conics if omit_soa else conics.reshape(1, n_gauss, 3),
        opacities if omit_soa else opacities.reshape(1, n_gauss),
        last_out,
    )
    if has_tc:
        return (*base_res, counts.reshape(1, n_gauss))
    return base_res
