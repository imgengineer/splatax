"""Zero-unpack CuTe DSL GPU kernels for GaussianInferenceScene & GaussianInferenceRenderer.

Fuses:
1. Planar FP32 means + packed FP16 (quat, scale, opacity) projection + frustum/opacity culling
   + native-format SH evaluation (FP16 RGB / FP32 SH0-2 / FP16 SH3 / 32B & 16B YCoCg bitstream)
   into a single zero-unpack kernel launch (skipping SH loads for culled Gaussians).
2. Forward-only 3DGS rasterizer writing ``[1, H, W, 4]`` float16 RGBT directly from registers
   (eliminating ``final_t``, ``last_id``, float32 RGB/alpha intermediates, and f32->f16 post-pass).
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
)


@cute.jit
def _f16_bits_to_f32(h: cutlass.Uint32) -> cute.Float32:
    """Exact IEEE-754 binary16 uint16 bit-pattern -> float32 decode for finite values."""
    sign = (h >> cutlass.Uint32(15)) & cutlass.Uint32(1)
    exp_i = (h >> cutlass.Uint32(10)) & cutlass.Uint32(0x1F)
    mant = h & cutlass.Uint32(0x3FF)
    val = cute.Float32(0.0)
    if exp_i == cutlass.Uint32(0):
        val = cute.Float32(mant) * cute.Float32(5.960464477539063e-8)
    else:
        val = (cute.Float32(1.0) + cute.Float32(mant) * cute.Float32(0.0009765625)) * cute.exp2(
            cute.Float32(exp_i) - cute.Float32(15.0)
        )
    if sign != cutlass.Uint32(0):
        val = -val
    return val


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
    out_radii: cute.Tensor,  # [N * 2] i32
    out_means2d: cute.Tensor,  # [N * 2] f32
    out_depths: cute.Tensor,  # [N] f32
    out_conics: cute.Tensor,  # [N * 3] f32
    out_opacities: cute.Tensor,  # [N] f32
    out_rgb: cute.Tensor,  # [N * 3] f32
    n_gauss: int,
    width: int,
    height: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    color_mode: cutlass.Constexpr,  # 0: rgb_f16, 1: sh_f32, 2: sh3_f16, 3: 32b_u32, 4: 16b_u32
    k_stride: cutlass.Constexpr,
    eff_deg: cutlass.Constexpr,  # -1..3
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    if i < n_gauss:
        # Load single camera viewmat (L1 broadcast across warp)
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

        # Coalesced planar means read
        mx = means_planar[i]
        my = means_planar[n_gauss + i]
        mz = means_planar[2 * n_gauss + i]

        tz = R20 * mx + R21 * my + R22 * mz + t2
        valid = tz > cute.Float32(0.0) and tz >= near_plane and tz <= far_plane

        rx_i = cutlass.Int32(0)
        ry_i = cutlass.Int32(0)
        u2d = cute.Float32(0.0)
        v2d = cute.Float32(0.0)
        con0 = cute.Float32(0.0)
        con1 = cute.Float32(0.0)
        con2 = cute.Float32(0.0)
        opac = cute.Float32(0.0)

        if valid:
            qb = i * 8
            opac = cute.Float32(qso_packed[qb + 7])
            if opac < cute.Float32(ALPHA_THRESHOLD):
                valid = False
            else:
                tx = R00 * mx + R01 * my + R02 * mz + t0
                ty = R10 * mx + R11 * my + R12 * mz + t1

                qw = cute.Float32(qso_packed[qb])
                qx = cute.Float32(qso_packed[qb + 1])
                qy = cute.Float32(qso_packed[qb + 2])
                qz = cute.Float32(qso_packed[qb + 3])
                sx = cute.Float32(qso_packed[qb + 4])
                sy = cute.Float32(qso_packed[qb + 5])
                sz = cute.Float32(qso_packed[qb + 6])

                q_inv = cute.rsqrt(
                    cute.max(qw * qw + qx * qx + qy * qy + qz * qz, cute.Float32(1e-12))
                )
                w = qw * q_inv
                x = qx * q_inv
                y = qy * q_inv
                z = qz * q_inv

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

                fx = K_mat[0]
                fy = K_mat[4]
                cx = K_mat[2]
                cy = K_mat[5]

                safe_tz = tz if cute.abs(tz) > cute.Float32(1e-8) else cute.Float32(1e-8)
                rz = cute.Float32(1.0) / safe_tz
                rz2 = rz * rz
                wf = cute.Float32(width)
                hf = cute.Float32(height)
                tan_fovx = cute.Float32(0.5) * wf / fx
                tan_fovy = cute.Float32(0.5) * hf / fy
                lim_xp = (wf - cx) / fx + cute.Float32(0.3) * tan_fovx
                lim_xn = cx / fx + cute.Float32(0.3) * tan_fovx
                lim_yp = (hf - cy) / fy + cute.Float32(0.3) * tan_fovy
                lim_yn = cy / fy + cute.Float32(0.3) * tan_fovy
                tx_c = tz * cute.min(cute.max(tx * rz, -lim_xn), lim_xp)
                ty_c = tz * cute.min(cute.max(ty * rz, -lim_yn), lim_yp)

                u2d = fx * tx * rz + cx
                v2d = fy * ty * rz + cy
                j00 = fx * rz
                j02 = -fx * tx_c * rz2
                j11 = fy * rz
                j12 = -fy * ty_c * rz2

                b00 = j00 * cc00 + j02 * cc02
                b01 = j00 * cc01 + j02 * cc12
                b02 = j00 * cc02 + j02 * cc22
                b11 = j11 * cc11 + j12 * cc12
                b12 = j11 * cc12 + j12 * cc22

                c00 = b00 * j00 + b02 * j02 + eps2d
                c01 = b01 * j11 + b02 * j12
                c11 = b11 * j11 + b12 * j12 + eps2d
                det_blur = c00 * c11 - c01 * c01

                if det_blur > cute.Float32(0.0):
                    ext = cute.min(
                        cute.Float32(GAUSSIAN_EXTEND),
                        cute.sqrt(
                            cute.Float32(2.0) * cute.log(opac * cute.Float32(1.0 / ALPHA_THRESHOLD))
                        ),
                    )
                    rxf = cute.ceil(ext * cute.sqrt(cute.max(c00, cute.Float32(0.0))))
                    ryf = cute.ceil(ext * cute.sqrt(cute.max(c11, cute.Float32(0.0))))
                    if (
                        (rxf > radius_clip or ryf > radius_clip)
                        and (u2d + rxf > cute.Float32(0.0))
                        and (u2d - rxf < wf)
                        and (v2d + ryf > cute.Float32(0.0))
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
            z0 = cute.Float32(0.0)
            out_radii[i * 2] = cutlass.Int32(0)
            out_radii[i * 2 + 1] = cutlass.Int32(0)
            out_means2d[i * 2] = z0
            out_means2d[i * 2 + 1] = z0
            out_depths[i] = z0
            out_conics[i * 3] = z0
            out_conics[i * 3 + 1] = z0
            out_conics[i * 3 + 2] = z0
            out_opacities[i] = z0
            out_rgb[i * 3] = z0
            out_rgb[i * 3 + 1] = z0
            out_rgb[i * 3 + 2] = z0
        else:
            out_radii[i * 2] = rx_i
            out_radii[i * 2 + 1] = ry_i
            out_means2d[i * 2] = u2d
            out_means2d[i * 2 + 1] = v2d
            out_depths[i] = tz
            out_conics[i * 3] = con0
            out_conics[i * 3 + 1] = con1
            out_conics[i * 3 + 2] = con2
            out_opacities[i] = opac

            # Color / SH evaluation only for visible Gaussians
            if cutlass.const_expr(color_mode == 0):
                cb = i * 4
                out_rgb[i * 3] = cute.Float32(colors_f16[cb])
                out_rgb[i * 3 + 1] = cute.Float32(colors_f16[cb + 1])
                out_rgb[i * 3 + 2] = cute.Float32(colors_f16[cb + 2])
            else:
                num_bases: cutlass.Constexpr = (eff_deg + 1) * (eff_deg + 1)
                bv = cute.make_rmem_tensor(num_bases, cutlass.Float32)
                bv[0] = cute.Float32(SH_C0)
                if cutlass.const_expr(eff_deg >= 1):
                    # Camera center o_cam = -R^T @ t
                    oc0 = -(R00 * t0 + R10 * t1 + R20 * t2)
                    oc1 = -(R01 * t0 + R11 * t1 + R21 * t2)
                    oc2 = -(R02 * t0 + R12 * t1 + R22 * t2)
                    dx = mx - oc0
                    dy = my - oc1
                    dz = mz - oc2
                    d_inv = cute.rsqrt(cute.max(dx * dx + dy * dy + dz * dz, cute.Float32(1e-12)))
                    x = dx * d_inv
                    y = dy * d_inv
                    z = dz * d_inv
                    bv[1] = cute.Float32(-_C1) * y
                    bv[2] = cute.Float32(_C1) * z
                    bv[3] = cute.Float32(-_C1) * x
                    if cutlass.const_expr(eff_deg >= 2):
                        xx = x * x
                        yy = y * y
                        zz = z * z
                        xy = x * y
                        yz = y * z
                        xz = x * z
                        bv[4] = cute.Float32(_C2_0) * xy
                        bv[5] = cute.Float32(-_C2_0) * yz
                        bv[6] = cute.Float32(_C2_2) * zz - cute.Float32(_C2_2B)
                        bv[7] = cute.Float32(-_C2_0) * xz
                        bv[8] = cute.Float32(_C2_4) * (xx - yy)
                        if cutlass.const_expr(eff_deg >= 3):
                            c1 = xx - yy
                            s1 = cute.Float32(2.0) * xy
                            c2 = x * c1 - y * s1
                            s2 = x * s1 + y * c1
                            bv[9] = cute.Float32(_C3_0) * s2
                            bv[10] = cute.Float32(_C3_1) * z * s1
                            bv[11] = (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * y
                            bv[12] = z * (cute.Float32(_C3_3A) * zz - cute.Float32(_C3_3B))
                            bv[13] = (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * x
                            bv[14] = cute.Float32(_C3_1) * z * c1
                            bv[15] = cute.Float32(_C3_0) * c2

                if cutlass.const_expr(color_mode == 1):
                    # FP32 SH (degrees 0, 1, 2)
                    base_c = i * k_stride * 3
                    r_acc = cute.Float32(0.5)
                    g_acc = cute.Float32(0.5)
                    b_acc = cute.Float32(0.5)
                    for k in cutlass.range_constexpr(num_bases):
                        bk = bv[k]
                        r_acc += bk * colors_f32[base_c + k * 3]
                        g_acc += bk * colors_f32[base_c + k * 3 + 1]
                        b_acc += bk * colors_f32[base_c + k * 3 + 2]
                    out_rgb[i * 3] = cute.max(r_acc, cute.Float32(0.0))
                    out_rgb[i * 3 + 1] = cute.max(g_acc, cute.Float32(0.0))
                    out_rgb[i * 3 + 2] = cute.max(b_acc, cute.Float32(0.0))
                elif cutlass.const_expr(color_mode == 2):
                    # Native FP16 SH3 (zero unpack!)
                    base_c = i * 48
                    r_acc = cute.Float32(0.5)
                    g_acc = cute.Float32(0.5)
                    b_acc = cute.Float32(0.5)
                    for k in cutlass.range_constexpr(num_bases):
                        bk = bv[k]
                        r_acc += bk * cute.Float32(colors_f16[base_c + k * 3])
                        g_acc += bk * cute.Float32(colors_f16[base_c + k * 3 + 1])
                        b_acc += bk * cute.Float32(colors_f16[base_c + k * 3 + 2])
                    out_rgb[i * 3] = cute.max(r_acc, cute.Float32(0.0))
                    out_rgb[i * 3 + 1] = cute.max(g_acc, cute.Float32(0.0))
                    out_rgb[i * 3 + 2] = cute.max(b_acc, cute.Float32(0.0))
                elif cutlass.const_expr(color_mode == 3):
                    # In-register PACKED_32B YCoCg SH3 decode & eval (32B/Gaussian!)
                    base0 = i * 4
                    base1 = (n_gauss + i) * 4
                    b0 = packed_u32[base0]
                    b4 = packed_u32[base1]
                    acc_y = _f16_bits_to_f32(b0 & cutlass.Uint32(0xFFFF))
                    acc_co = _f16_bits_to_f32((b0 >> cutlass.Uint32(15)) & cutlass.Uint32(0xFFFE))
                    acc_cg = _f16_bits_to_f32(
                        ((b0 >> cutlass.Uint32(16)) & cutlass.Uint32(0x8000))
                        | ((b4 >> cutlass.Uint32(15)) & cutlass.Uint32(0x7FFE))
                    )
                    if cutlass.const_expr(num_bases > 1):
                        b1 = packed_u32[base0 + 1]
                        b2 = packed_u32[base0 + 2]
                        b3 = packed_u32[base0 + 3]
                        b5 = packed_u32[base1 + 1]
                        b6 = packed_u32[base1 + 2]
                        b7 = packed_u32[base1 + 3]

                        # k = 1
                        k1_raw = (b4 >> cutlass.Uint32(30)) | (b5 << cutlass.Uint32(2))
                        uy1 = k1_raw & cutlass.Uint32(0x3F)
                        uco1 = (k1_raw >> cutlass.Uint32(6)) & cutlass.Uint32(0xF)
                        ucg1 = (k1_raw >> cutlass.Uint32(10)) & cutlass.Uint32(0xF)
                        bv1 = bv[1]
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
                            # CoCg byte extraction
                            byte_v = cutlass.Uint32(0)
                            if cutlass.const_expr(j < 4):
                                byte_v = (b1 >> cutlass.Uint32(j * 8)) & cutlass.Uint32(0xFF)
                            elif cutlass.const_expr(j < 8):
                                byte_v = (b2 >> cutlass.Uint32((j - 4) * 8)) & cutlass.Uint32(0xFF)
                            elif cutlass.const_expr(j < 12):
                                byte_v = (b3 >> cutlass.Uint32((j - 8) * 8)) & cutlass.Uint32(0xFF)
                            else:
                                byte_v = (b4 >> cutlass.Uint32((j - 12) * 8)) & cutlass.Uint32(0xFF)
                            uco = byte_v >> cutlass.Uint32(4)
                            ucg = byte_v & cutlass.Uint32(0xF)

                            # 6-bit Y stream starting at b5 bit 12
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

                            bvk = bv[k_idx]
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
                    out_rgb[i * 3] = cute.max(y_sub_cg + acc_co, cute.Float32(0.0))
                    out_rgb[i * 3 + 1] = cute.max(acc_y + acc_cg, cute.Float32(0.0))
                    out_rgb[i * 3 + 2] = cute.max(y_sub_cg - acc_co, cute.Float32(0.0))
                else:
                    # In-register PACKED_16B Y-only SH3 decode & eval (16B/Gaussian!)
                    base0 = i * 4
                    b0 = packed_u32[base0]
                    b1 = packed_u32[base0 + 1]
                    acc_y = _f16_bits_to_f32(b0 & cutlass.Uint32(0xFFFF))
                    acc_co = _f16_bits_to_f32(
                        ((b0 >> cutlass.Uint32(16)) & cutlass.Uint32(0x7FF)) << cutlass.Uint32(5)
                    )
                    cg11 = (b0 >> cutlass.Uint32(27)) | (
                        (b1 & cutlass.Uint32(0x3F)) << cutlass.Uint32(5)
                    )
                    acc_cg = _f16_bits_to_f32((cg11 & cutlass.Uint32(0x7FF)) << cutlass.Uint32(5))

                    if cutlass.const_expr(num_bases > 1):
                        b2 = packed_u32[base0 + 2]
                        b3 = packed_u32[base0 + 3]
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
                            acc_y += bv[k_idx] * _decode_ho_u(
                                uy,
                                cute.Float32(decode_scales[k_idx]),
                                4.0,
                                1.0 / 124.0,
                                -32.0 / 31.0,
                            )

                    y_sub_cg = acc_y - acc_cg
                    out_rgb[i * 3] = cute.max(y_sub_cg + acc_co, cute.Float32(0.0))
                    out_rgb[i * 3 + 1] = cute.max(acc_y + acc_cg, cute.Float32(0.0))
                    out_rgb[i * 3 + 2] = cute.max(y_sub_cg - acc_co, cute.Float32(0.0))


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
    *,
    n_gauss: int,
    width: int,
    height: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    color_mode: cutlass.Constexpr,
    k_stride: cutlass.Constexpr,
    eff_deg: cutlass.Constexpr,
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
            n_gauss,
            width,
            height,
            eps2d,
            near_plane,
            far_plane,
            radius_clip,
            color_mode,
            k_stride,
            eff_deg,
        ).launch(grid=[(n_gauss + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@cute.kernel
def _infer_rast_rgbt_f16_kernel(
    means2d: cute.Tensor,  # [N * 2] f32
    conics: cute.Tensor,  # [N * 3] f32
    colors: cute.Tensor,  # [N * 3] f32
    opacities: cute.Tensor,  # [N] f32
    offsets: cute.Tensor,  # [TH * TW] i32
    flatten_ids: cute.Tensor,  # [n_isects] i32
    background: cute.Tensor,  # [3] f32 (or [1])
    pair_count: cute.Tensor,  # [1] i32 (unused when has_pair_count=False)
    out_rgbt: cute.Tensor,  # [H * W * 4] f16
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    has_bg: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
    block_sz: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    tile_id, _, _ = cute.arch.block_idx()
    lane = tid % 32

    num_tiles = tiles_x * tiles_y
    ty = tile_id // tiles_x
    tx = tile_id % tiles_x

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
    s_active = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2))

    in_tile = tid < pixels_per_tile
    if cutlass.const_expr(tile_size == 16):
        warp = tid // 32
        px = tx * 16 + (warp & 1) * 8 + (lane & 7)
        py = ty * 16 + (warp >> 1) * 4 + (lane >> 3)
    else:
        px = tx * tile_size + (tid % tile_size)
        py = ty * tile_size + (tid // tile_size)
    in_image = in_tile and px < width and py < height
    px_f = cute.Float32(px) + cute.Float32(0.5)
    py_f = cute.Float32(py) + cute.Float32(0.5)

    acc_r = cute.Float32(0.0)
    acc_g = cute.Float32(0.0)
    acc_b = cute.Float32(0.0)
    T = cute.Float32(1.0)
    done = not in_image

    batch_start = start
    block_active = True
    parity = cutlass.Int32(0)
    while batch_start < end and block_active:
        batch_len = cute.min(cutlass.Int32(fwd_batch), end - batch_start)
        if tid == 0:
            s_active[parity] = cutlass.Int32(0)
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
                            s_op[t_idx] * cute.exp2(sigma * cute.Float32(_NEG_HALF_LOG2E * 2.0)),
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

        any_w = cute.arch.vote_any_sync(not done)
        if lane == 0 and any_w:
            s_active[parity] = cutlass.Int32(1)
        cute.arch.sync_threads()
        block_active = s_active[parity] != 0
        parity = cutlass.Int32(1) - parity
        batch_start += batch_len

    if in_image:
        if cutlass.const_expr(has_bg):
            acc_r += T * background[0]
            acc_g += T * background[1]
            acc_b += T * background[2]
        out_base = (py * width + px) * 4
        out_rgbt[out_base] = cutlass.Float16(acc_r)
        out_rgbt[out_base + 1] = cutlass.Float16(acc_g)
        out_rgbt[out_base + 2] = cutlass.Float16(acc_b)
        out_rgbt[out_base + 3] = cutlass.Float16(T)


@cute.jit
def launch_infer_rast_rgbt_f16(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    background: cute.Tensor,
    pair_count: cute.Tensor,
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
):
    block_sz: cutlass.Constexpr = min(256, ((tile_size * tile_size + 31) // 32) * 32)
    _infer_rast_rgbt_f16_kernel(
        means2d,
        conics,
        colors,
        opacities,
        offsets,
        flatten_ids,
        background,
        pair_count,
        out_rgbt,
        width,
        height,
        tile_size,
        tiles_x,
        tiles_y,
        n_isects,
        has_bg,
        has_pair_count,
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
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_infer_proj_sh,
        compile_key=launch_infer_proj_sh,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((n_gauss * 2,), jnp.int32),
            jax.ShapeDtypeStruct((n_gauss * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss * 3,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss * 3,), jnp.float32),
        ),
        use_static_tensors=True,
        n_gauss=n_gauss,
        width=width,
        height=height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        color_mode=color_mode,
        k_stride=k_stride,
        eff_deg=eff_deg,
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
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_infer_rast_rgbt_f16,
        compile_key=launch_infer_rast_rgbt_f16,
        output_shape_dtype=jax.ShapeDtypeStruct((height * width * 4,), jnp.float16),
        use_static_tensors=True,
        width=width,
        height=height,
        tile_size=tile_size,
        tiles_x=tiles_x,
        tiles_y=tiles_y,
        n_isects=n_isects,
        has_bg=has_bg,
        has_pair_count=has_pair_count,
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
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Zero-unpack fused projection + SH evaluation for GaussianInferenceScene."""
    n_gauss = int(qso_packed.shape[0])
    if n_gauss == 0:
        return (
            jnp.zeros((1, 0, 2), dtype=jnp.int32),
            jnp.zeros((1, 0, 2), dtype=jnp.float32),
            jnp.zeros((1, 0), dtype=jnp.float32),
            jnp.zeros((1, 0, 3), dtype=jnp.float32),
            jnp.zeros((1, 0), dtype=jnp.float32),
            jnp.zeros((1, 0, 3), dtype=jnp.float32),
        )

    dummy_f16 = jnp.zeros((1,), dtype=jnp.float16)
    dummy_f32 = jnp.zeros((1,), dtype=jnp.float32)
    dummy_u32 = jnp.zeros((1,), dtype=jnp.uint32)

    if color_mode == 0:
        c_f16, c_f32, p_u32, d_sc = colors_packed.reshape(-1), dummy_f32, dummy_u32, dummy_f16
        k_stride = 1
        eff_deg = -1
    elif color_mode == 1:
        c_f16, c_f32, p_u32, d_sc = dummy_f16, colors_packed.reshape(-1), dummy_u32, dummy_f16
        k_stride = (scene_sh_degree + 1) ** 2
        eff_deg = min(eff_sh_degree, scene_sh_degree)
    elif color_mode == 2:
        c_f16, c_f32, p_u32, d_sc = colors_packed.reshape(-1), dummy_f32, dummy_u32, dummy_f16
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
    )
    radii, means2d, depths, conics, opacities, rgb = call(
        means_planar.astype(jnp.float32).reshape(-1),
        qso_packed.astype(jnp.float16).reshape(-1),
        c_f16,
        c_f32,
        p_u32,
        d_sc,
        viewmat.astype(jnp.float32).reshape(-1),
        K.astype(jnp.float32).reshape(-1),
    )
    return (
        radii.reshape(1, n_gauss, 2),
        means2d.reshape(1, n_gauss, 2),
        depths.reshape(1, n_gauss),
        conics.reshape(1, n_gauss, 3),
        opacities.reshape(1, n_gauss),
        rgb.reshape(1, n_gauss, 3),
    )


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
) -> Array:
    """Direct-to-FP16 RGBT forward-only 3DGS rasterizer for GaussianInferenceRenderer."""
    th, tw = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_isects = int(flatten_ids.shape[0])
    if image_width == 0 or image_height == 0 or th == 0 or tw == 0:
        return jnp.zeros((1, image_height, image_width, 4), dtype=jnp.float16)
    n_gauss = int(opacities.size)
    has_bg = background is not None
    bg_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_bg
        else background.astype(jnp.float32).reshape(-1)
    )
    m2d_safe = (
        jnp.zeros((2,), dtype=jnp.float32)
        if n_gauss == 0
        else means2d.astype(jnp.float32).reshape(-1)
    )
    con_safe = (
        jnp.zeros((3,), dtype=jnp.float32)
        if n_gauss == 0
        else conics.astype(jnp.float32).reshape(-1)
    )
    col_safe = (
        jnp.zeros((3,), dtype=jnp.float32)
        if n_gauss == 0
        else colors.astype(jnp.float32).reshape(-1)
    )
    opa_safe = (
        jnp.zeros((1,), dtype=jnp.float32)
        if n_gauss == 0
        else opacities.astype(jnp.float32).reshape(-1)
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
    call = _get_infer_rast_rgbt_call(
        int(image_width),
        int(image_height),
        int(tile_size),
        tw,
        th,
        n_isects,
        has_bg,
        has_pc,
    )
    rgbt = call(
        m2d_safe,
        con_safe,
        col_safe,
        opa_safe,
        isect_offsets.astype(jnp.int32).reshape(-1),
        fids_safe,
        bg_arg,
        pc_arg,
    )
    return rgbt.reshape(1, image_height, image_width, 4)


@cute.jit
def _subtile_min_sigma(
    mx: cute.Float32,
    my: cute.Float32,
    c0: cute.Float32,
    c1: cute.Float32,
    c2: cute.Float32,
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
        inv_c0 = cute.Float32(1.0) / cute.max(c0, cute.Float32(1e-12))
        inv_c2 = cute.Float32(1.0) / cute.max(c2, cute.Float32(1e-12))

        # Left edge x = x_min
        dx_l = mx - x_min
        py_l = cute.min(y_max, cute.max(y_min, my + (c1 * inv_c2) * dx_l))
        dy_l = my - py_l
        min_s = cute.min(min_s, half * (c0 * dx_l * dx_l + c2 * dy_l * dy_l) + c1 * dx_l * dy_l)

        # Right edge x = x_max
        dx_r = mx - x_max
        py_r = cute.min(y_max, cute.max(y_min, my + (c1 * inv_c2) * dx_r))
        dy_r = my - py_r
        min_s = cute.min(min_s, half * (c0 * dx_r * dx_r + c2 * dy_r * dy_r) + c1 * dx_r * dy_r)

        # Top edge y = y_min
        dy_t = my - y_min
        px_t = cute.min(x_max, cute.max(x_min, mx + (c1 * inv_c0) * dy_t))
        dx_t = mx - px_t
        min_s = cute.min(min_s, half * (c0 * dx_t * dx_t + c2 * dy_t * dy_t) + c1 * dx_t * dy_t)

        # Bottom edge y = y_max
        dy_b = my - y_max
        px_b = cute.min(x_max, cute.max(x_min, mx + (c1 * inv_c0) * dy_b))
        dx_b = mx - px_b
        min_s = cute.min(min_s, half * (c0 * dx_b * dx_b + c2 * dy_b * dy_b) + c1 * dx_b * dy_b)
    return min_s


@cute.kernel
def _infer_rast_macro16_kernel(
    means2d: cute.Tensor,  # [N * 2] f32
    conics: cute.Tensor,  # [N * 3] f32
    colors: cute.Tensor,  # [N * 3] f32
    opacities: cute.Tensor,  # [N] f32
    offsets: cute.Tensor,  # [MH * MW] i32 (16x16 macro-tile offsets)
    flatten_ids: cute.Tensor,  # [n_isects] i32
    background: cute.Tensor,  # [3] f32 (or [1])
    pair_count: cute.Tensor,  # [1] i32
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
):
    """HiGS two-level 16x16 macro-tile -> 4x(8x8 sub-tile) inference rasterizer (4 warps, 2 pix/lane)."""
    tid, _, _ = cute.arch.thread_idx()
    macro_id, _, _ = cute.arch.block_idx()
    lane = tid % 32
    warp = tid // 32  # 0..3 -> 2x2 grid of 8x8 sub-tiles inside 16x16 macro-tile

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

    fwd_batch: cutlass.Constexpr = 64
    smem = SmemAllocator()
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
    s_active = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2))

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
    warp_bit = cutlass.Int32(1) << warp

    batch_start = start
    block_active = True
    warp_active = cute.arch.vote_any_sync((not done0) or (not done1))
    parity = cutlass.Int32(0)

    while batch_start < end and block_active:
        batch_len = cute.min(cutlass.Int32(fwd_batch), end - batch_start)
        if tid == 0:
            s_active[parity] = cutlass.Int32(0)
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

                # Tight exact conic culling against each of the 4 (8x8) sub-tiles
                mask4 = cutlass.Int32(0)
                if op_g >= cute.Float32(ALPHA_THRESHOLD):
                    max_sig = cute.log2(op_g * cute.Float32(1.0 / ALPHA_THRESHOLD)) * cute.Float32(
                        0.6931471805599453
                    ) + cute.Float32(1e-3)
                    for sb_i in cutlass.range_constexpr(4):
                        sx_i: cutlass.Constexpr = sb_i & 1
                        sy_i: cutlass.Constexpr = sb_i >> 1
                        x_lo = base_x0 + cute.Float32(sx_i * 8)
                        x_hi = x_lo + cute.Float32(7.0)
                        y_lo = base_y0 + cute.Float32(sy_i * 8)
                        y_hi = y_lo + cute.Float32(7.0)
                        ms = _subtile_min_sigma(
                            mx_g, my_g, c0_g, c1_g, c2_g, x_lo, x_hi, y_lo, y_hi
                        )
                        if ms <= max_sig:
                            mask4 = mask4 | cutlass.Int32(1 << sb_i)
                s_submask[tid] = mask4
            else:
                # Sentinel (-1): mark bit 4 (16) so warps terminate cleanly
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

        warp_active = cute.arch.vote_any_sync((not done0) or (not done1))
        if lane == 0 and warp_active:
            s_active[parity] = cutlass.Int32(1)
        cute.arch.sync_threads()
        block_active = s_active[parity] != 0
        parity = cutlass.Int32(1) - parity
        batch_start += batch_len

    if in0:
        if cutlass.const_expr(has_bg):
            acc_r0 += T0 * background[0]
            acc_g0 += T0 * background[1]
            acc_b0 += T0 * background[2]
        p0 = py0 * width + px
        if cutlass.const_expr(output_rgbt_f16):
            out_rgbt[p0 * 4] = cutlass.Float16(acc_r0)
            out_rgbt[p0 * 4 + 1] = cutlass.Float16(acc_g0)
            out_rgbt[p0 * 4 + 2] = cutlass.Float16(acc_b0)
            out_rgbt[p0 * 4 + 3] = cutlass.Float16(T0)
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
            out_rgbt[p1 * 4] = cutlass.Float16(acc_r1)
            out_rgbt[p1 * 4 + 1] = cutlass.Float16(acc_g1)
            out_rgbt[p1 * 4 + 2] = cutlass.Float16(acc_b1)
            out_rgbt[p1 * 4 + 3] = cutlass.Float16(T1)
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
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    background: cute.Tensor,
    pair_count: cute.Tensor,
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
):
    if macro_x * macro_y > 0:
        _infer_rast_macro16_kernel(
            means2d,
            conics,
            colors,
            opacities,
            offsets,
            flatten_ids,
            background,
            pair_count,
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
        width=width,
        height=height,
        macro_x=macro_x,
        macro_y=macro_y,
        n_isects=n_isects,
        has_bg=has_bg,
        has_pair_count=has_pair_count,
        output_rgbt_f16=output_rgbt_f16,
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
    n_gauss = int(opacities.size)
    has_bg = background is not None
    bg_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_bg
        else background.astype(jnp.float32).reshape(-1)
    )
    m2d_safe = (
        jnp.zeros((2,), dtype=jnp.float32)
        if n_gauss == 0
        else means2d.astype(jnp.float32).reshape(-1)
    )
    con_safe = (
        jnp.zeros((3,), dtype=jnp.float32)
        if n_gauss == 0
        else conics.astype(jnp.float32).reshape(-1)
    )
    col_safe = (
        jnp.zeros((3,), dtype=jnp.float32)
        if n_gauss == 0
        else colors.astype(jnp.float32).reshape(-1)
    )
    opa_safe = (
        jnp.zeros((1,), dtype=jnp.float32)
        if n_gauss == 0
        else opacities.astype(jnp.float32).reshape(-1)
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
    call = _get_infer_rast_macro16_call(
        int(image_width),
        int(image_height),
        mw,
        mh,
        n_isects,
        has_bg,
        has_pc,
        bool(output_rgbt_f16),
    )
    rgbt, rgb, alpha = call(
        m2d_safe,
        con_safe,
        col_safe,
        opa_safe,
        macro_offsets.astype(jnp.int32).reshape(-1),
        fids_safe,
        bg_arg,
        pc_arg,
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
