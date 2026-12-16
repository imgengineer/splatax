# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Zero-unpack CuTe DSL GPU kernels for GaussianInferenceScene & GaussianInferenceRenderer.

Fuses:
1. Planar FP32 means + packed FP16 (quat, scale, opacity) projection + frustum/opacity culling
   + inline AccuTile tile counting + native-format SH evaluation (FP16 RGB / FP32 SH0-2 /
   FP16 SH3 / 32B & 16B YCoCg bitstream) into a single zero-unpack kernel launch.
2. Forward-only 3DGS rasterizer writing ``[1, H, W, 4]`` float16 RGBT directly from registers
   using LPT tile ordering, double-buffered split-plane 16B ``cp.async`` SMEM staging, and
   4x4 half-warp rectangle culling.
3. HiGS two-level 16x16 macro-tile -> 4x(8x8) sub-tile inference rasterizer with LPT ordering,
   4-warp 64-Gaussian split-plane ``cp.async`` staging, and paired ``ex2.approx.f16x2`` evaluation.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from cutlass.memory import SmemAllocator
from jax import Array

from .._constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND, MAX_ALPHA, SH_C0, TRANSMITTANCE_THRESHOLD
from . import half2
from ._common import (
    _C1,
    _C2_0,
    _C2_2,
    _C2_2B,
    _C2_4,
    _C3_0,
    _C3_1,
    _C3_2A,
    _C3_2B,
    _C3_3A,
    _C3_3B,
    _NEG_HALF_LOG2E,
    _NEG_LOG2E,
    _cp_async_16,
    _ex2_approx_f16,
    _ex2_approx_f16x2,
    _ld_global_v2_i32,
    _ld_global_v4_i32,
    _ld_shared_v2_f32,
    _ld_shared_v4_f32,
    _st_global_u64,
    _st_global_v2_f32,
    _st_global_v2_i32,
    _st_global_v4_f32,
    _syncthreads_or,
)
from .isect import _accutile_process
from .rasterize import (
    _cull_limit,
    _lpt_tile_order,
    _rect_min_sigma_le_pair_x,
    _should_use_lpt,
)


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


@cute.kernel
def _infer_rast_rgbt_f16_kernel(
    means2d: cute.Tensor,  # [N * 2] f32 (unused when use_aos=True)
    conics: cute.Tensor,  # [N * 3] f32
    colors: cute.Tensor,  # [N * 3] f32
    opacities: cute.Tensor,  # [N] f32
    packed_aos: cute.Tensor,  # [N * 8] f32 (or [1] when use_aos=False)
    offsets: cute.Tensor,  # [TH * TW] i32
    flatten_ids: cute.Tensor,  # [n_isects] i32
    background: cute.Tensor,  # [3] f32 (or [1])
    pair_count: cute.Tensor,  # [1] i32 (unused when has_pair_count=False)
    tile_order: cute.Tensor,  # [TH * TW] i32 (or [1] when use_lpt=False)
    out_rgbt: cute.Tensor,  # [H * W * 4] f16
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    has_bg: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
    use_aos: cutlass.Constexpr,
    use_lpt: cutlass.Constexpr,
    block_sz: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    raw_bid, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5

    tile_id = cutlass.Int32(tile_order[raw_bid]) if cutlass.const_expr(use_lpt) else raw_bid
    num_tiles = tiles_x * tiles_y
    ty = tile_id // tiles_x
    tx = tile_id - ty * tiles_x

    start = cutlass.Int32(offsets[tile_id])
    end = cutlass.Int32(n_isects)
    if tile_id + 1 < num_tiles:
        end = cutlass.Int32(offsets[tile_id + 1])
    elif cutlass.const_expr(has_pair_count):
        end = cute.min(
            cute.max(cutlass.Int32(pair_count[0]), cutlass.Int32(0)),
            cutlass.Int32(n_isects),
        )

    pixels_per_tile: cutlass.Constexpr = tile_size * tile_size
    smem = SmemAllocator()
    in_tile = tid < pixels_per_tile
    if cutlass.const_expr(tile_size == 16):
        # Each warp shades an 8x4 block; each half-warp shades a 4x4 subblock for tight culling.
        px = tx * 16 + (warp & 1) * 8 + (lane >> 4) * 4 + (lane & 3)
        py = ty * 16 + (warp >> 1) * 4 + ((lane >> 2) & 3)
    else:
        ly = tid // tile_size
        px = tx * tile_size + (tid - ly * tile_size)
        py = ty * tile_size + ly
    in_image = in_tile and px < width and py < height
    px_f = cute.Float32(px) + cute.Float32(0.5)
    py_f = cute.Float32(py) + cute.Float32(0.5)

    acc_r = cute.Float32(0.0)
    acc_g = cute.Float32(0.0)
    acc_b = cute.Float32(0.0)
    T = cute.Float32(1.0)
    done = not in_image

    if cutlass.const_expr(use_aos and tile_size == 16):
        fwd_batch: cutlass.Constexpr = 64
        # Split 32B AoS into two 16B-aligned SMEM planes (p0: mx,my,c0,c1; p1: c2,op,rg,b0)
        # to halve warp-cull SMEM bank conflicts from 8-way to 4-way.
        s_gid = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout(2 * fwd_batch), byte_alignment=16
        )
        s_p0 = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(2 * fwd_batch * 4), byte_alignment=16
        )
        s_p1 = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(2 * fwd_batch * 4), byte_alignment=16
        )
        s_meta_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2), byte_alignment=16)
        s_meta_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout(16), byte_alignment=16)
        if tid == 0:
            s_meta_i[0] = start
            s_meta_i[1] = end - start
        if lane == 0:
            s_meta_f[warp] = cute.Float32(tx * 16 + (warp & 1) * 8) + cute.Float32(4.0)
            s_meta_f[8 + warp] = cute.Float32(ty * 16 + (warp >> 1) * 4) + cute.Float32(2.0)
        cute.arch.sync_threads()

        end_rel = s_meta_i[1]
        if end_rel > 0:
            cur = cutlass.Int32(0)
            rel_base = cutlass.Int32(0)
            batch_len = cute.min(cutlass.Int32(fwd_batch), end_rel)
            if tid < batch_len:
                g0 = flatten_ids[s_meta_i[0] + tid]
                s_gid[tid] = g0
                if g0 >= 0:
                    _cp_async_16(s_p0.iterator + tid * 4, packed_aos.iterator + g0 * 8)
                    _cp_async_16(s_p1.iterator + tid * 4, packed_aos.iterator + g0 * 8 + 4)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            block_active = True
            while rel_base < end_rel and block_active:
                nxt = cutlass.Int32(1) - cur
                next_rel = rel_base + fwd_batch
                has_next = next_rel < end_rel
                next_len = (
                    cute.min(cutlass.Int32(fwd_batch), end_rel - next_rel)
                    if has_next
                    else cutlass.Int32(0)
                )
                if has_next:
                    nxt_off = nxt * fwd_batch
                    if tid < next_len:
                        g_n = flatten_ids[s_meta_i[0] + next_rel + tid]
                        s_gid[nxt_off + tid] = g_n
                        if g_n >= 0:
                            dst4 = (nxt_off + tid) * 4
                            _cp_async_16(s_p0.iterator + dst4, packed_aos.iterator + g_n * 8)
                            _cp_async_16(s_p1.iterator + dst4, packed_aos.iterator + g_n * 8 + 4)
                    cute.arch.cp_async_commit_group()

                cur_off = cur * fwd_batch
                for h_i in cutlass.range_constexpr(2):
                    if cute.arch.vote_any_sync(not done):
                        h_off = h_i * 32
                        slot_j = h_off + lane
                        hit_l = False
                        hit_r = False
                        neg = False
                        if slot_j < batch_len:
                            if s_gid[cur_off + slot_j] < 0:
                                neg = True
                            else:
                                st4 = (cur_off + slot_j) * 4
                                mx_j, my_j, c0_j, c1_j = _ld_shared_v4_f32(s_p0.iterator + st4)
                                c2_j, op_j = _ld_shared_v2_f32(s_p1.iterator + st4)
                                lim_j = _cull_limit(c0_j, c1_j, c2_j, op_j)
                                w_cx_j = s_meta_f[tid >> 5]
                                w_cy_j = s_meta_f[8 + (tid >> 5)]
                                hit_l, hit_r = _rect_min_sigma_le_pair_x(
                                    mx_j,
                                    my_j,
                                    c0_j,
                                    c1_j,
                                    c2_j,
                                    lim_j,
                                    w_cx_j,
                                    w_cy_j,
                                    2.0,
                                    1.5,
                                    1.5,
                                )
                        neg_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(neg))
                        live_l = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_l))
                        live_r = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_r))
                        live = cutlass.select_(lane >= 16, live_r, live_l)
                        if neg_mask != cutlass.Uint32(0):
                            n_before = cutlass.Int32(cute.arch.clz(cute.arch.brev(neg_mask)))
                            live = live & (
                                (cutlass.Uint32(1) << cutlass.Uint32(n_before)) - cutlass.Uint32(1)
                            )
                        while live != cutlass.Uint32(0) and not done:
                            k_bit = cutlass.Int32(cute.arch.clz(cute.arch.brev(live)))
                            live = live & (live - cutlass.Uint32(1))
                            s4 = (cur_off + h_off + k_bit) * 4
                            mx_k, my_k, c0_k, c1_k = _ld_shared_v4_f32(s_p0.iterator + s4)
                            c2_k, op_k, rg_f, b0_f = _ld_shared_v4_f32(s_p1.iterator + s4)
                            dx = mx_k - px_f
                            dy = my_k - py_f
                            sigma = (
                                cute.Float32(0.5) * (c0_k * dx * dx + c2_k * dy * dy)
                                + c1_k * dx * dy
                            )
                            ok = sigma >= cute.Float32(0.0)
                            e = (
                                cute.arch.fmax(
                                    sigma * cute.Float32(_NEG_LOG2E), cute.Float32(-20.0)
                                )
                                if ok
                                else cute.Float32(-20.0)
                            )
                            alpha = cute.arch.fmin(
                                cute.Float32(MAX_ALPHA), op_k * _ex2_approx_f16(e)
                            )
                            if ok and alpha >= cute.Float32(ALPHA_THRESHOLD):
                                fac = alpha * T
                                next_T = T - fac
                                if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                    done = True
                                else:
                                    rg_u = half2.float_bits(rg_f)
                                    b0_u = half2.float_bits(b0_f)
                                    acc_r = acc_r + half2.get(rg_u, False) * fac
                                    acc_g = acc_g + half2.get(rg_u, True) * fac
                                    acc_b = acc_b + half2.get(b0_u, False) * fac
                                    T = next_T
                        if neg_mask != cutlass.Uint32(0):
                            done = True

                if has_next:
                    cute.arch.cp_async_wait_group(0)
                block_active = _syncthreads_or(
                    cutlass.Int32(0) if done else cutlass.Int32(1)
                ) != cutlass.Int32(0)
                cur = nxt
                rel_base = next_rel
                batch_len = next_len
    elif cutlass.const_expr(use_aos):
        fwd_batch: cutlass.Constexpr = 32
        n_warps_blk: cutlass.Constexpr = block_sz // 32
        s_gid = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout(2 * fwd_batch), byte_alignment=16
        )
        s_aos = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(2 * fwd_batch * 8), byte_alignment=16
        )
        batch_start = start
        if batch_start < end:
            cur = cutlass.Int32(0)
            batch_len = cute.min(cutlass.Int32(fwd_batch), end - batch_start)
            if warp < 2 and lane < batch_len:
                g0 = flatten_ids[batch_start + lane]
                if warp == 0:
                    s_gid[lane] = g0
                if g0 >= 0:
                    if cutlass.const_expr(n_warps_blk >= 2):
                        _cp_async_16(
                            s_aos.iterator + lane * 8 + warp * 4,
                            packed_aos.iterator + g0 * 8 + warp * 4,
                        )
                    else:
                        _cp_async_16(s_aos.iterator + lane * 8, packed_aos.iterator + g0 * 8)
                        _cp_async_16(
                            s_aos.iterator + lane * 8 + 4, packed_aos.iterator + g0 * 8 + 4
                        )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            block_active = True
            while batch_start < end and block_active:
                nxt = cutlass.Int32(1) - cur
                next_start = batch_start + fwd_batch
                has_next = next_start < end
                next_len = (
                    cute.min(cutlass.Int32(fwd_batch), end - next_start)
                    if has_next
                    else cutlass.Int32(0)
                )
                if has_next:
                    nxt_off = nxt * fwd_batch
                    if warp < 2 and lane < next_len:
                        g_n = flatten_ids[next_start + lane]
                        if warp == 0:
                            s_gid[nxt_off + lane] = g_n
                        if g_n >= 0:
                            sm_n = (nxt_off + lane) * 8
                            gm_n = g_n * 8
                            if cutlass.const_expr(n_warps_blk >= 2):
                                _cp_async_16(
                                    s_aos.iterator + sm_n + warp * 4,
                                    packed_aos.iterator + gm_n + warp * 4,
                                )
                            else:
                                _cp_async_16(s_aos.iterator + sm_n, packed_aos.iterator + gm_n)
                                _cp_async_16(
                                    s_aos.iterator + sm_n + 4, packed_aos.iterator + gm_n + 4
                                )
                    cute.arch.cp_async_commit_group()

                cur_off = cur * fwd_batch
                if not done:
                    t_idx = cutlass.Int32(0)
                    while t_idx < batch_len and not done:
                        if s_gid[cur_off + t_idx] < 0:
                            done = True
                        else:
                            sb = (cur_off + t_idx) * 8
                            mx_k, my_k, c0_k, c1_k = _ld_shared_v4_f32(s_aos.iterator + sb)
                            c2_k, op_k, rg_f, b0_f = _ld_shared_v4_f32(s_aos.iterator + sb + 4)
                            dx = mx_k - px_f
                            dy = my_k - py_f
                            sigma = (
                                cute.Float32(0.5) * (c0_k * dx * dx + c2_k * dy * dy)
                                + c1_k * dx * dy
                            )
                            if sigma >= cute.Float32(0.0):
                                alpha = cute.arch.fmin(
                                    cute.Float32(MAX_ALPHA),
                                    op_k * cute.exp2(sigma * cute.Float32(_NEG_LOG2E)),
                                )
                                if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                    fac = alpha * T
                                    next_T = T - fac
                                    if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                        done = True
                                    else:
                                        rg_u = half2.float_bits(rg_f)
                                        b0_u = half2.float_bits(b0_f)
                                        acc_r += half2.get(rg_u, False) * fac
                                        acc_g += half2.get(rg_u, True) * fac
                                        acc_b += half2.get(b0_u, False) * fac
                                        T = next_T
                        t_idx += 1

                if has_next:
                    cute.arch.cp_async_wait_group(0)
                block_active = _syncthreads_or(
                    cutlass.Int32(0) if done else cutlass.Int32(1)
                ) != cutlass.Int32(0)
                cur = nxt
                batch_start = next_start
                batch_len = next_len
    else:
        fwd_batch: cutlass.Constexpr = 64
        s_mx = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_my = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_c0 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_c1 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_c2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_r = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_g = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_b = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_ok = smem.allocate_tensor(cutlass.Int32, cute.make_layout(fwd_batch))

        batch_start = start
        block_active = True
        while batch_start < end and block_active:
            batch_len = cute.min(cutlass.Int32(fwd_batch), end - batch_start)
            load_idx = tid
            while load_idx < batch_len:
                g = flatten_ids[batch_start + load_idx]
                if g >= 0:
                    s_ok[load_idx] = cutlass.Int32(1)
                    s_mx[load_idx] = means2d[g * 2]
                    s_my[load_idx] = means2d[g * 2 + 1]
                    s_c0[load_idx] = conics[g * 3]
                    s_c1[load_idx] = conics[g * 3 + 1]
                    s_c2[load_idx] = conics[g * 3 + 2]
                    s_op[load_idx] = opacities[g]
                    s_r[load_idx] = colors[g * 3]
                    s_g[load_idx] = colors[g * 3 + 1]
                    s_b[load_idx] = colors[g * 3 + 2]
                else:
                    s_ok[load_idx] = cutlass.Int32(0)
                load_idx += block_sz
            cute.arch.sync_threads()

            if not done:
                t_idx = cutlass.Int32(0)
                while t_idx < batch_len and not done:
                    if s_ok[t_idx] == 0:
                        done = True
                    else:
                        dx = s_mx[t_idx] - px_f
                        dy = s_my[t_idx] - py_f
                        sigma = (
                            cute.Float32(0.5) * (s_c0[t_idx] * dx * dx + s_c2[t_idx] * dy * dy)
                            + s_c1[t_idx] * dx * dy
                        )
                        if sigma >= cute.Float32(0.0):
                            alpha = cute.min(
                                cute.Float32(MAX_ALPHA),
                                s_op[t_idx]
                                * cute.exp2(sigma * cute.Float32(_NEG_HALF_LOG2E * 2.0)),
                            )
                            if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                next_T = T * (cute.Float32(1.0) - alpha)
                                if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                    done = True
                                else:
                                    vis = alpha * T
                                    acc_r += s_r[t_idx] * vis
                                    acc_g += s_g[t_idx] * vis
                                    acc_b += s_b[t_idx] * vis
                                    T = next_T
                    t_idx += 1

            block_active = _syncthreads_or(
                cutlass.Int32(0) if done else cutlass.Int32(1)
            ) != cutlass.Int32(0)
            batch_start += batch_len

    if in_image:
        if cutlass.const_expr(has_bg):
            acc_r += T * background[0]
            acc_g += T * background[1]
            acc_b += T * background[2]
        out_base = (py * width + px) * 4
        _st_global_u64(
            out_rgbt.iterator + out_base,
            half2.pack(acc_r, acc_g),
            half2.pack(acc_b, T),
        )


@cute.jit
def launch_infer_rast_rgbt_f16(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    packed_aos: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    background: cute.Tensor,
    pair_count: cute.Tensor,
    tile_order: cute.Tensor,
    out_rgbt: cute.Tensor,
    *,
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    has_bg: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
    use_aos: cutlass.Constexpr = False,
    use_lpt: cutlass.Constexpr = False,
):
    block_sz: cutlass.Constexpr = min(256, ((tile_size * tile_size + 31) // 32) * 32)
    _infer_rast_rgbt_f16_kernel(
        means2d,
        conics,
        colors,
        opacities,
        packed_aos,
        offsets,
        flatten_ids,
        background,
        pair_count,
        tile_order,
        out_rgbt,
        width,
        height,
        tile_size,
        tiles_x,
        tiles_y,
        n_isects,
        has_bg,
        has_pair_count,
        use_aos,
        use_lpt,
        block_sz,
    ).launch(grid=[tiles_x * tiles_y, 1, 1], block=[block_sz, 1, 1], stream=stream)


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


@functools.lru_cache(maxsize=256)
def _get_infer_rast_rgbt_call(
    width: int,
    height: int,
    tile_size: int,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    has_bg: bool,
    has_pair_count: bool,
    use_aos: bool = False,
    use_lpt: bool = False,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_infer_rast_rgbt_f16,
        compile_key=launch_infer_rast_rgbt_f16,
        output_shape_dtype=jax.ShapeDtypeStruct((height * width * 4,), jnp.float16),
        use_static_tensors=True,
        vmap_method="sequential",
        width=width,
        height=height,
        tile_size=tile_size,
        tiles_x=tiles_x,
        tiles_y=tiles_y,
        n_isects=n_isects,
        has_bg=has_bg,
        has_pair_count=has_pair_count,
        use_aos=use_aos,
        use_lpt=use_lpt,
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


def infer_rasterize_rgbt_f16_cute(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    background: Array | None = None,
    *,
    pair_count: Array | None = None,
    packed_aos: Array | None = None,
) -> Array:
    """Direct-to-FP16 RGBT forward-only 3DGS rasterizer for GaussianInferenceRenderer."""
    th, tw = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_isects = int(flatten_ids.shape[0])
    if image_width == 0 or image_height == 0 or th == 0 or tw == 0:
        return jnp.zeros((1, image_height, image_width, 4), dtype=jnp.float16)
    n_gauss = int(packed_aos.size) // 8 if packed_aos is not None else int(opacities.size)
    use_aos = packed_aos is not None and n_gauss > 0
    has_bg = background is not None
    bg_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_bg
        else background.astype(jnp.float32).reshape(-1)
    )
    m2d_safe = (
        jnp.zeros((2,), dtype=jnp.float32)
        if (n_gauss == 0 or use_aos)
        else means2d.astype(jnp.float32).reshape(-1)
    )
    con_safe = (
        jnp.zeros((3,), dtype=jnp.float32)
        if (n_gauss == 0 or use_aos)
        else conics.astype(jnp.float32).reshape(-1)
    )
    col_safe = (
        jnp.zeros((3,), dtype=jnp.float32)
        if (n_gauss == 0 or use_aos)
        else colors.astype(jnp.float32).reshape(-1)
    )
    opa_safe = (
        jnp.zeros((1,), dtype=jnp.float32)
        if (n_gauss == 0 or use_aos)
        else opacities.astype(jnp.float32).reshape(-1)
    )
    aos_safe = (
        packed_aos.astype(jnp.float32).reshape(-1)
        if use_aos and packed_aos is not None
        else jnp.zeros((1,), dtype=jnp.float32)
    )
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    off_1d = isect_offsets.astype(jnp.int32).reshape(-1)
    num_tiles = th * tw
    use_lpt = _should_use_lpt(int(tile_size), num_tiles, n_isects)
    tord_arg = (
        _lpt_tile_order(off_1d, pc_arg, n_isects, has_pc)
        if use_lpt
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    call = _get_infer_rast_rgbt_call(
        int(image_width),
        int(image_height),
        int(tile_size),
        tw,
        th,
        n_isects,
        has_bg,
        has_pc,
        use_aos,
        use_lpt,
    )
    rgbt = call(
        m2d_safe,
        con_safe,
        col_safe,
        opa_safe,
        aos_safe,
        off_1d,
        fids_safe,
        bg_arg,
        pc_arg,
        tord_arg,
    )
    return rgbt.reshape(1, image_height, image_width, 4)


@cute.jit
def _subtile_min_sigma(
    mx: cute.Float32,
    my: cute.Float32,
    c0: cute.Float32,
    c1: cute.Float32,
    c2: cute.Float32,
    c1_inv_c0: cute.Float32,
    c1_inv_c2: cute.Float32,
    x_min: cute.Float32,
    x_max: cute.Float32,
    y_min: cute.Float32,
    y_max: cute.Float32,
) -> cute.Float32:
    """Exact minimum of convex quadratic 0.5*(c0*dx^2 + c2*dy^2) + c1*dx*dy over [x_min,x_max]x[y_min,y_max]."""
    zero = cute.Float32(0.0)
    half = cute.Float32(0.5)
    min_s = cute.Float32(1e30)
    if mx >= x_min and mx <= x_max and my >= y_min and my <= y_max:
        min_s = zero
    else:
        # Left edge x = x_min
        dx_l = mx - x_min
        py_l = cute.arch.fmin(y_max, cute.arch.fmax(y_min, my + c1_inv_c2 * dx_l))
        dy_l = my - py_l
        min_s = cute.arch.fmin(
            min_s, half * (c0 * dx_l * dx_l + c2 * dy_l * dy_l) + c1 * dx_l * dy_l
        )

        # Right edge x = x_max
        dx_r = mx - x_max
        py_r = cute.arch.fmin(y_max, cute.arch.fmax(y_min, my + c1_inv_c2 * dx_r))
        dy_r = my - py_r
        min_s = cute.arch.fmin(
            min_s, half * (c0 * dx_r * dx_r + c2 * dy_r * dy_r) + c1 * dx_r * dy_r
        )

        # Top edge y = y_min
        dy_t = my - y_min
        px_t = cute.arch.fmin(x_max, cute.arch.fmax(x_min, mx + c1_inv_c0 * dy_t))
        dx_t = mx - px_t
        min_s = cute.arch.fmin(
            min_s, half * (c0 * dx_t * dx_t + c2 * dy_t * dy_t) + c1 * dx_t * dy_t
        )

        # Bottom edge y = y_max
        dy_b = my - y_max
        px_b = cute.arch.fmin(x_max, cute.arch.fmax(x_min, mx + c1_inv_c0 * dy_b))
        dx_b = mx - px_b
        min_s = cute.arch.fmin(
            min_s, half * (c0 * dx_b * dx_b + c2 * dy_b * dy_b) + c1 * dx_b * dy_b
        )
    return min_s


@cute.kernel
def _infer_rast_macro16_kernel(
    means2d: cute.Tensor,  # [N * 2] f32
    conics: cute.Tensor,  # [N * 3] f32
    colors: cute.Tensor,  # [N * 3] f32
    opacities: cute.Tensor,  # [N] f32
    packed_aos: cute.Tensor,  # [N * 8] f32 (or [1] when use_aos=False)
    offsets: cute.Tensor,  # [MH * MW] i32 (16x16 macro-tile offsets)
    flatten_ids: cute.Tensor,  # [n_isects] i32
    background: cute.Tensor,  # [3] f32 (or [1])
    pair_count: cute.Tensor,  # [1] i32
    tile_order: cute.Tensor,  # [MH * MW] i32 (or [1] when use_lpt=False)
    out_rgbt: cute.Tensor,  # [H * W * 4] f16 (when output_rgbt_f16) or [1]
    out_rgb: cute.Tensor,  # [H * W * 3] f32 (when not output_rgbt_f16) or [1]
    out_alpha: cute.Tensor,  # [H * W] f32 (when not output_rgbt_f16) or [1]
    width: int,
    height: int,
    macro_x: int,
    macro_y: int,
    n_isects: int,
    has_bg: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
    output_rgbt_f16: cutlass.Constexpr,
    use_aos: cutlass.Constexpr = False,
    use_lpt: cutlass.Constexpr = False,
):
    """HiGS two-level 16x16 macro-tile -> 4x(8x8 sub-tile) inference rasterizer (4 warps, 2 pix/lane)."""
    tid, _, _ = cute.arch.thread_idx()
    raw_bid, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5  # 0..3 -> 2x2 grid of 8x8 sub-tiles inside 16x16 macro-tile

    macro_id = cutlass.Int32(tile_order[raw_bid]) if cutlass.const_expr(use_lpt) else raw_bid
    num_macros = macro_x * macro_y
    my_m = macro_id // macro_x
    mx_m = macro_id - my_m * macro_x

    start = cutlass.Int32(offsets[macro_id])
    end = cutlass.Int32(n_isects)
    if macro_id + 1 < num_macros:
        end = cutlass.Int32(offsets[macro_id + 1])
    elif cutlass.const_expr(has_pair_count):
        end = cute.min(
            cute.max(cutlass.Int32(pair_count[0]), cutlass.Int32(0)),
            cutlass.Int32(n_isects),
        )

    smem = SmemAllocator()
    # Each warp owns one 8x8 sub-tile: 32 lanes x 2 pixels/lane
    sub_x = warp & 1
    sub_y = warp >> 1
    px = mx_m * 16 + sub_x * 8 + (lane & 7)
    py0 = my_m * 16 + sub_y * 8 + (lane >> 3) * 2
    py1 = py0 + 1
    in0 = px < width and py0 < height
    in1 = px < width and py1 < height
    px_f = cute.Float32(px) + cute.Float32(0.5)
    py0_f = cute.Float32(py0) + cute.Float32(0.5)
    py1_f = cute.Float32(py1) + cute.Float32(0.5)

    acc_r0 = cute.Float32(0.0)
    acc_g0 = cute.Float32(0.0)
    acc_b0 = cute.Float32(0.0)
    T0 = cute.Float32(1.0)
    done0 = not in0

    acc_r1 = cute.Float32(0.0)
    acc_g1 = cute.Float32(0.0)
    acc_b1 = cute.Float32(0.0)
    T1 = cute.Float32(1.0)
    done1 = not in1

    # Macro-tile origin in pixel-center coordinates
    base_x0 = cute.Float32(mx_m * 16) + cute.Float32(0.5)
    base_y0 = cute.Float32(my_m * 16) + cute.Float32(0.5)
    warp_active = cute.arch.vote_any_sync((not done0) or (not done1))

    if cutlass.const_expr(use_aos):
        fwd_batch: cutlass.Constexpr = 64
        # Split 32B AoS into two 16B-aligned SMEM planes (p0: mx,my,c0,c1; p1: c2,op,rg,b0)
        s_gid = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout(2 * fwd_batch), byte_alignment=16
        )
        s_p0 = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(2 * fwd_batch * 4), byte_alignment=16
        )
        s_p1 = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(2 * fwd_batch * 4), byte_alignment=16
        )
        my_x_lo = base_x0 + cute.Float32(sub_x * 8)
        my_x_hi = my_x_lo + cute.Float32(7.0)
        my_y_lo = base_y0 + cute.Float32(sub_y * 8)
        my_y_hi = my_y_lo + cute.Float32(7.0)

        half_w = warp >> 1
        vec_w = warp & 1
        local_k = half_w * 32 + lane

        batch_start = start
        if batch_start < end:
            cur = cutlass.Int32(0)
            batch_len = cute.min(cutlass.Int32(fwd_batch), end - batch_start)
            if local_k < batch_len:
                g0 = flatten_ids[batch_start + local_k]
                if vec_w == 0:
                    s_gid[local_k] = g0
                    if g0 >= 0:
                        _cp_async_16(s_p0.iterator + local_k * 4, packed_aos.iterator + g0 * 8)
                else:
                    if g0 >= 0:
                        _cp_async_16(s_p1.iterator + local_k * 4, packed_aos.iterator + g0 * 8 + 4)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            block_active = True
            while batch_start < end and block_active:
                nxt = cutlass.Int32(1) - cur
                next_start = batch_start + fwd_batch
                has_next = next_start < end
                next_len = (
                    cute.min(cutlass.Int32(fwd_batch), end - next_start)
                    if has_next
                    else cutlass.Int32(0)
                )
                if has_next:
                    nxt_off = nxt * fwd_batch
                    if local_k < next_len:
                        g_n = flatten_ids[next_start + local_k]
                        s_slot = nxt_off + local_k
                        if vec_w == 0:
                            s_gid[s_slot] = g_n
                            if g_n >= 0:
                                _cp_async_16(
                                    s_p0.iterator + s_slot * 4, packed_aos.iterator + g_n * 8
                                )
                        else:
                            if g_n >= 0:
                                _cp_async_16(
                                    s_p1.iterator + s_slot * 4, packed_aos.iterator + g_n * 8 + 4
                                )
                    cute.arch.cp_async_commit_group()

                cur_off = cur * fwd_batch
                for half_i in cutlass.range_constexpr(2):
                    if warp_active:
                        h_off = half_i * 32
                        slot_rel = h_off + lane
                        is_sent = False
                        hits_sub = False
                        if slot_rel < batch_len:
                            g_c = s_gid[cur_off + slot_rel]
                            if g_c < 0:
                                is_sent = True
                            else:
                                sc4 = (cur_off + slot_rel) * 4
                                c2_c, op_c = _ld_shared_v2_f32(s_p1.iterator + sc4)
                                if op_c >= cute.Float32(ALPHA_THRESHOLD):
                                    mx_c, my_c, c0_c, c1_c = _ld_shared_v4_f32(s_p0.iterator + sc4)
                                    max_sig = cute.log2(
                                        op_c * cute.Float32(1.0 / ALPHA_THRESHOLD)
                                    ) * cute.Float32(0.6931471805599453) + cute.Float32(1e-3)
                                    c1_inv_c0 = c1_c * cute.arch.rcp_approx(
                                        cute.arch.fmax(c0_c, cute.Float32(1e-12))
                                    )
                                    c1_inv_c2 = c1_c * cute.arch.rcp_approx(
                                        cute.arch.fmax(c2_c, cute.Float32(1e-12))
                                    )
                                    ms = _subtile_min_sigma(
                                        mx_c,
                                        my_c,
                                        c0_c,
                                        c1_c,
                                        c2_c,
                                        c1_inv_c0,
                                        c1_inv_c2,
                                        my_x_lo,
                                        my_x_hi,
                                        my_y_lo,
                                        my_y_hi,
                                    )
                                    hits_sub = ms <= max_sig
                        sent_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(is_sent))
                        hit_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(hits_sub))
                        if sent_mask != cutlass.Uint32(0):
                            first_sent = cutlass.Uint32(cute.arch.clz(cute.arch.brev(sent_mask)))
                            hit_mask = hit_mask & (
                                (cutlass.Uint32(1) << first_sent) - cutlass.Uint32(1)
                            )

                        rem = hit_mask
                        while rem != cutlass.Uint32(0) and ((not done0) or (not done1)):
                            k = cutlass.Int32(cute.arch.clz(cute.arch.brev(rem)))
                            rem = rem & (rem - cutlass.Uint32(1))
                            s4 = (cur_off + h_off + k) * 4
                            mx_k, my_k, c0_k, c1_k = _ld_shared_v4_f32(s_p0.iterator + s4)
                            c2_k, op_k, rg_f, b0_f = _ld_shared_v4_f32(s_p1.iterator + s4)
                            dx = mx_k - px_f
                            c0_dx2 = cute.Float32(0.5) * c0_k * dx * dx
                            c1_dx = c1_k * dx
                            half_c2 = cute.Float32(0.5) * c2_k

                            dy0 = my_k - py0_f
                            sig0 = c0_dx2 + (half_c2 * dy0 + c1_dx) * dy0
                            dy1 = dy0 - cute.Float32(1.0)
                            sig1 = c0_dx2 + (half_c2 * dy1 + c1_dx) * dy1

                            ok0 = (not done0) and (sig0 >= cute.Float32(0.0))
                            ok1 = (not done1) and (sig1 >= cute.Float32(0.0))
                            e0 = (
                                cute.arch.fmax(sig0 * cute.Float32(_NEG_LOG2E), cute.Float32(-20.0))
                                if ok0
                                else cute.Float32(-20.0)
                            )
                            e1 = (
                                cute.arch.fmax(sig1 * cute.Float32(_NEG_LOG2E), cute.Float32(-20.0))
                                if ok1
                                else cute.Float32(-20.0)
                            )
                            if cutlass.const_expr(output_rgbt_f16):
                                ex0, ex1 = _ex2_approx_f16x2(e0, e1)
                            else:
                                ex0 = cute.exp2(e0)
                                ex1 = cute.exp2(e1)

                            a0 = cute.arch.fmin(cute.Float32(MAX_ALPHA), op_k * ex0)
                            a1 = cute.arch.fmin(cute.Float32(MAX_ALPHA), op_k * ex1)
                            hit0 = ok0 and (a0 >= cute.Float32(ALPHA_THRESHOLD))
                            hit1 = ok1 and (a1 >= cute.Float32(ALPHA_THRESHOLD))
                            fac0 = a0 * T0
                            fac1 = a1 * T1
                            nT0 = T0 - fac0
                            nT1 = T1 - fac1
                            keep0 = hit0 and (nT0 > cute.Float32(TRANSMITTANCE_THRESHOLD))
                            keep1 = hit1 and (nT1 > cute.Float32(TRANSMITTANCE_THRESHOLD))
                            if hit0 and not keep0:
                                done0 = True
                            if hit1 and not keep1:
                                done1 = True
                            if keep0 or keep1:
                                rg_u = half2.float_bits(rg_f)
                                b0_u = half2.float_bits(b0_f)
                                cr = half2.get(rg_u, False)
                                cg = half2.get(rg_u, True)
                                cb = half2.get(b0_u, False)
                                if keep0:
                                    acc_r0 = acc_r0 + cr * fac0
                                    acc_g0 = acc_g0 + cg * fac0
                                    acc_b0 = acc_b0 + cb * fac0
                                    T0 = nT0
                                if keep1:
                                    acc_r1 = acc_r1 + cr * fac1
                                    acc_g1 = acc_g1 + cg * fac1
                                    acc_b1 = acc_b1 + cb * fac1
                                    T1 = nT1

                        if sent_mask != cutlass.Uint32(0):
                            done0 = True
                            done1 = True
                        if cutlass.const_expr(half_i == 0):
                            warp_active = cute.arch.vote_any_sync((not done0) or (not done1))

                if has_next:
                    cute.arch.cp_async_wait_group(0)
                alive_pix = (not done0) or (not done1)
                warp_active = cute.arch.vote_any_sync(alive_pix)
                block_active = _syncthreads_or(
                    cutlass.Int32(1) if alive_pix else cutlass.Int32(0)
                ) != cutlass.Int32(0)
                cur = nxt
                batch_start = next_start
                batch_len = next_len
    else:
        fwd_batch: cutlass.Constexpr = 64
        s_mx = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_my = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_c0 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_c1 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_c2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_r = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_g = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_b = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_submask = smem.allocate_tensor(cutlass.Int32, cute.make_layout(fwd_batch))
        warp_bit = cutlass.Int32(1) << warp

        batch_start = start
        block_active = True
        while batch_start < end and block_active:
            batch_len = cute.min(cutlass.Int32(fwd_batch), end - batch_start)
            if tid < batch_len:
                g = flatten_ids[batch_start + tid]
                if g >= 0:
                    mx_g = means2d[g * 2]
                    my_g = means2d[g * 2 + 1]
                    c0_g = conics[g * 3]
                    c1_g = conics[g * 3 + 1]
                    c2_g = conics[g * 3 + 2]
                    op_g = opacities[g]
                    s_mx[tid] = mx_g
                    s_my[tid] = my_g
                    s_c0[tid] = c0_g
                    s_c1[tid] = c1_g
                    s_c2[tid] = c2_g
                    s_op[tid] = op_g
                    s_r[tid] = colors[g * 3]
                    s_g[tid] = colors[g * 3 + 1]
                    s_b[tid] = colors[g * 3 + 2]

                    mask4 = cutlass.Int32(0)
                    if op_g >= cute.Float32(ALPHA_THRESHOLD):
                        max_sig = cute.log2(
                            op_g * cute.Float32(1.0 / ALPHA_THRESHOLD)
                        ) * cute.Float32(0.6931471805599453) + cute.Float32(1e-3)
                        c1_inv_c0 = c1_g * cute.arch.rcp_approx(cute.max(c0_g, cute.Float32(1e-12)))
                        c1_inv_c2 = c1_g * cute.arch.rcp_approx(cute.max(c2_g, cute.Float32(1e-12)))
                        for sb_i in cutlass.range_constexpr(4):
                            sx_i: cutlass.Constexpr = sb_i & 1
                            sy_i: cutlass.Constexpr = sb_i >> 1
                            x_lo = base_x0 + cute.Float32(sx_i * 8)
                            x_hi = x_lo + cute.Float32(7.0)
                            y_lo = base_y0 + cute.Float32(sy_i * 8)
                            y_hi = y_lo + cute.Float32(7.0)
                            ms = _subtile_min_sigma(
                                mx_g,
                                my_g,
                                c0_g,
                                c1_g,
                                c2_g,
                                c1_inv_c0,
                                c1_inv_c2,
                                x_lo,
                                x_hi,
                                y_lo,
                                y_hi,
                            )
                            if ms <= max_sig:
                                mask4 = mask4 | cutlass.Int32(1 << sb_i)
                    s_submask[tid] = mask4
                else:
                    s_submask[tid] = cutlass.Int32(16)
            cute.arch.sync_threads()

            if warp_active:
                t_idx = cutlass.Int32(0)
                while t_idx < batch_len and warp_active:
                    m_bits = s_submask[t_idx]
                    if (m_bits & cutlass.Int32(16)) != 0:
                        done0 = True
                        done1 = True
                        warp_active = False
                    elif (m_bits & warp_bit) != 0:
                        mx_k = s_mx[t_idx]
                        my_k = s_my[t_idx]
                        c0_k = s_c0[t_idx]
                        c1_k = s_c1[t_idx]
                        c2_k = s_c2[t_idx]
                        op_k = s_op[t_idx]
                        dx = mx_k - px_f
                        c0_dx2 = cute.Float32(0.5) * c0_k * dx * dx
                        c1_dx = c1_k * dx
                        if not done0:
                            dy0 = my_k - py0_f
                            sig0 = c0_dx2 + (cute.Float32(0.5) * c2_k * dy0 + c1_dx) * dy0
                            if sig0 >= cute.Float32(0.0):
                                a0 = cute.min(
                                    cute.Float32(MAX_ALPHA),
                                    op_k * cute.exp2(sig0 * cute.Float32(_NEG_HALF_LOG2E * 2.0)),
                                )
                                if a0 >= cute.Float32(ALPHA_THRESHOLD):
                                    nT0 = T0 * (cute.Float32(1.0) - a0)
                                    if nT0 <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                        done0 = True
                                    else:
                                        v0 = a0 * T0
                                        acc_r0 += s_r[t_idx] * v0
                                        acc_g0 += s_g[t_idx] * v0
                                        acc_b0 += s_b[t_idx] * v0
                                        T0 = nT0
                        if not done1:
                            dy1 = my_k - py1_f
                            sig1 = c0_dx2 + (cute.Float32(0.5) * c2_k * dy1 + c1_dx) * dy1
                            if sig1 >= cute.Float32(0.0):
                                a1 = cute.min(
                                    cute.Float32(MAX_ALPHA),
                                    op_k * cute.exp2(sig1 * cute.Float32(_NEG_HALF_LOG2E * 2.0)),
                                )
                                if a1 >= cute.Float32(ALPHA_THRESHOLD):
                                    nT1 = T1 * (cute.Float32(1.0) - a1)
                                    if nT1 <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                        done1 = True
                                    else:
                                        v1 = a1 * T1
                                        acc_r1 += s_r[t_idx] * v1
                                        acc_g1 += s_g[t_idx] * v1
                                        acc_b1 += s_b[t_idx] * v1
                                        T1 = nT1
                    t_idx += 1

            alive_pix = (not done0) or (not done1)
            warp_active = cute.arch.vote_any_sync(alive_pix)
            block_active = _syncthreads_or(
                cutlass.Int32(1) if alive_pix else cutlass.Int32(0)
            ) != cutlass.Int32(0)
            batch_start += batch_len

    if in0:
        if cutlass.const_expr(has_bg):
            acc_r0 += T0 * background[0]
            acc_g0 += T0 * background[1]
            acc_b0 += T0 * background[2]
        p0 = py0 * width + px
        if cutlass.const_expr(output_rgbt_f16):
            _st_global_u64(
                out_rgbt.iterator + p0 * 4,
                half2.pack(acc_r0, acc_g0),
                half2.pack(acc_b0, T0),
            )
        else:
            out_rgb[p0 * 3] = acc_r0
            out_rgb[p0 * 3 + 1] = acc_g0
            out_rgb[p0 * 3 + 2] = acc_b0
            out_alpha[p0] = cute.Float32(1.0) - T0
    if in1:
        if cutlass.const_expr(has_bg):
            acc_r1 += T1 * background[0]
            acc_g1 += T1 * background[1]
            acc_b1 += T1 * background[2]
        p1 = py1 * width + px
        if cutlass.const_expr(output_rgbt_f16):
            _st_global_u64(
                out_rgbt.iterator + p1 * 4,
                half2.pack(acc_r1, acc_g1),
                half2.pack(acc_b1, T1),
            )
        else:
            out_rgb[p1 * 3] = acc_r1
            out_rgb[p1 * 3 + 1] = acc_g1
            out_rgb[p1 * 3 + 2] = acc_b1
            out_alpha[p1] = cute.Float32(1.0) - T1


@cute.jit
def launch_infer_rast_macro16(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    packed_aos: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    background: cute.Tensor,
    pair_count: cute.Tensor,
    tile_order: cute.Tensor,
    out_rgbt: cute.Tensor,
    out_rgb: cute.Tensor,
    out_alpha: cute.Tensor,
    *,
    width: int,
    height: int,
    macro_x: int,
    macro_y: int,
    n_isects: int,
    has_bg: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
    output_rgbt_f16: cutlass.Constexpr,
    use_aos: cutlass.Constexpr = False,
    use_lpt: cutlass.Constexpr = False,
):
    if macro_x * macro_y > 0:
        _infer_rast_macro16_kernel(
            means2d,
            conics,
            colors,
            opacities,
            packed_aos,
            offsets,
            flatten_ids,
            background,
            pair_count,
            tile_order,
            out_rgbt,
            out_rgb,
            out_alpha,
            width,
            height,
            macro_x,
            macro_y,
            n_isects,
            has_bg,
            has_pair_count,
            output_rgbt_f16,
            use_aos,
            use_lpt,
        ).launch(grid=[macro_x * macro_y, 1, 1], block=[128, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_infer_rast_macro16_call(
    width: int,
    height: int,
    macro_x: int,
    macro_y: int,
    n_isects: int,
    has_bg: bool,
    has_pair_count: bool,
    output_rgbt_f16: bool,
    use_aos: bool = False,
    use_lpt: bool = False,
):
    from cutlass.jax import cutlass_call

    pixels = width * height
    return cutlass_call(
        launch_infer_rast_macro16,
        compile_key=launch_infer_rast_macro16,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((pixels * 4 if output_rgbt_f16 else 1,), jnp.float16),
            jax.ShapeDtypeStruct((pixels * 3 if not output_rgbt_f16 else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels if not output_rgbt_f16 else 1,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        width=width,
        height=height,
        macro_x=macro_x,
        macro_y=macro_y,
        n_isects=n_isects,
        has_bg=has_bg,
        has_pair_count=has_pair_count,
        output_rgbt_f16=output_rgbt_f16,
        use_aos=use_aos,
        use_lpt=use_lpt,
    )


def infer_rasterize_macro16_cute(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    macro_offsets: Array,
    flatten_ids: Array,
    background: Array | None = None,
    *,
    pair_count: Array | None = None,
    output_rgbt_f16: bool = True,
    packed_aos: Array | None = None,
):
    """HiGS two-level 16x16 macro-tile -> 4x(8x8 sub-tile) inference rasterizer."""
    mh, mw = int(macro_offsets.shape[-2]), int(macro_offsets.shape[-1])
    n_isects = int(flatten_ids.shape[0])
    if image_width == 0 or image_height == 0 or mh == 0 or mw == 0:
        if output_rgbt_f16:
            return jnp.zeros((1, image_height, image_width, 4), dtype=jnp.float16)
        return (
            jnp.zeros((1, image_height, image_width, 3), dtype=jnp.float32),
            jnp.zeros((1, image_height, image_width, 1), dtype=jnp.float32),
        )
    n_gauss = int(packed_aos.size) // 8 if packed_aos is not None else int(opacities.size)
    use_aos = packed_aos is not None and n_gauss > 0
    has_bg = background is not None
    bg_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_bg
        else background.astype(jnp.float32).reshape(-1)
    )
    m2d_safe = (
        jnp.zeros((2,), dtype=jnp.float32)
        if (n_gauss == 0 or use_aos)
        else means2d.astype(jnp.float32).reshape(-1)
    )
    con_safe = (
        jnp.zeros((3,), dtype=jnp.float32)
        if (n_gauss == 0 or use_aos)
        else conics.astype(jnp.float32).reshape(-1)
    )
    col_safe = (
        jnp.zeros((3,), dtype=jnp.float32)
        if (n_gauss == 0 or use_aos)
        else colors.astype(jnp.float32).reshape(-1)
    )
    opa_safe = (
        jnp.zeros((1,), dtype=jnp.float32)
        if (n_gauss == 0 or use_aos)
        else opacities.astype(jnp.float32).reshape(-1)
    )
    aos_safe = (
        packed_aos.astype(jnp.float32).reshape(-1)
        if use_aos and packed_aos is not None
        else jnp.zeros((1,), dtype=jnp.float32)
    )
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    off_1d = macro_offsets.astype(jnp.int32).reshape(-1)
    num_macros = mh * mw
    use_lpt = _should_use_lpt(16, num_macros, n_isects)
    tord_arg = (
        _lpt_tile_order(off_1d, pc_arg, n_isects, has_pc)
        if use_lpt
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    call = _get_infer_rast_macro16_call(
        int(image_width),
        int(image_height),
        mw,
        mh,
        n_isects,
        has_bg,
        has_pc,
        bool(output_rgbt_f16),
        use_aos,
        use_lpt,
    )
    rgbt, rgb, alpha = call(
        m2d_safe,
        con_safe,
        col_safe,
        opa_safe,
        aos_safe,
        off_1d,
        fids_safe,
        bg_arg,
        pc_arg,
        tord_arg,
    )
    if output_rgbt_f16:
        return rgbt.reshape(1, image_height, image_width, 4)
    return rgb.reshape(1, image_height, image_width, 3), alpha.reshape(
        1, image_height, image_width, 1
    )


__all__ = [
    "infer_proj_sh_cute",
    "infer_rasterize_macro16_cute",
    "infer_rasterize_rgbt_f16_cute",
]
