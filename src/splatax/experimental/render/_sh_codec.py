# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""SH degree-3 quantization codecs: 32B/16B YCoCg (gsplat SHCommon.h) and 32B Blackwell NVFP4."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from splatax.scene.sh_compression import SHCompressionMode

SH_Y00: float = 0.2820947917738781
SH_BIAS: float = 0.5
_OPACITY_THRESHOLD: float = 0.005
_PERCENTILE: float = 0.9999


def _round_half_away_from_zero(x: Array) -> Array:
    """Match C `roundf` (ties away from zero)."""
    return jnp.sign(x) * jnp.floor(jnp.abs(x) + 0.5)


def _round_fp16_mantissa_u16(x_f16: Array, keep_mantissa_bits: int) -> Array:
    """Bit-exact equivalent of CUDA `RoundToNearest<M, false>` on float16."""
    bits = jax.lax.bitcast_convert_type(x_f16, jnp.uint16)
    vn = bits & jnp.uint16(0xFC00)
    vb = jax.lax.bitcast_convert_type(vn, jnp.float16)
    vs = jnp.float16((1 << (10 - keep_mantissa_bits)) / 2048.0)
    vr = (vb * vs + x_f16).astype(jnp.float16)
    return jax.lax.bitcast_convert_type(vr, jnp.uint16)


def _rgb_to_ycocg(r: Array, g: Array, b: Array) -> tuple[Array, Array, Array]:
    y = 0.25 * r + 0.5 * g + 0.25 * b
    co = 0.5 * r - 0.5 * b
    cg = -0.25 * r + 0.5 * g - 0.25 * b
    return y, co, cg


def _quantize_u1(val: Array, inv_scale: Array, max_q: float) -> Array:
    norm = val * inv_scale
    compressed = jnp.sign(norm) * jnp.sqrt(jnp.abs(norm))
    q = jnp.clip(_round_half_away_from_zero(compressed * max_q), -(max_q + 1.0), max_q)
    u = q + (max_q + 1.0)
    return jnp.clip(u, 0.0, 2.0 * max_q + 1.0).astype(jnp.uint32)


def _compute_sh3_scales(
    coeffs_f16: Array, opacities: Array, mode: SHCompressionMode
) -> tuple[Array, Array]:
    """Compute per-channel per-basis [3, 16] (inv_scales_f32, decode_scales_f16)."""
    n = coeffs_f16.shape[0]
    is_32b = mode is SHCompressionMode.PACKED_32B
    inv_scales = jnp.zeros((3, 16), dtype=jnp.float32).at[:, 0].set(1.0)
    dec_scales = jnp.zeros((3, 16), dtype=jnp.float32).at[:, 0].set(1.0)
    if n == 0:
        return (
            inv_scales.at[:, 1:].set(1.0 if is_32b else 0.0).at[0, 1:].set(1.0),
            dec_scales.at[:, 1:].set(1.0 if is_32b else 0.0).at[0, 1:].set(1.0).astype(jnp.float16),
        )

    ho = coeffs_f16[:, 1:16, :].astype(jnp.float32)  # [N, 15, 3]
    y, co, cg = _rgb_to_ycocg(ho[..., 0], ho[..., 1], ho[..., 2])  # each [N, 15]
    ycocg = jnp.stack([y, co, cg], axis=0)  # [3, N, 15]

    vis = opacities.astype(jnp.float32) >= _OPACITY_THRESHOLD  # [N]
    m = jnp.sum(vis.astype(jnp.int32))
    # Sort abs values with invisible Gaussians mapped to +inf so visible occupy [0, M)
    abs_vals = jnp.where(vis[None, :, None], jnp.abs(ycocg), jnp.inf)
    sorted_vals = jnp.sort(abs_vals, axis=1)  # [3, N, 15]
    idx = jnp.minimum(
        jnp.floor(_PERCENTILE * m.astype(jnp.float32)).astype(jnp.int32), jnp.maximum(m - 1, 0)
    )
    raw_scales = sorted_vals[:, idx, :]  # [3, 15]
    raw_scales = jnp.where(m > 0, raw_scales, 1.0)
    if not is_32b:
        raw_scales = raw_scales.at[1:, :].set(0.0)
    raw_inv = jnp.where(raw_scales > 0.0, 1.0 / jnp.where(raw_scales > 0.0, raw_scales, 1.0), 0.0)

    inv_scales = inv_scales.at[:, 1:].set(raw_inv)
    dec_scales = dec_scales.at[:, 1:].set(raw_scales)
    return inv_scales, dec_scales.astype(jnp.float16)


_NVFP4_FP4_MAX: float = 6.0
_NVFP4_FP8_MAX: float = 448.0


def _compress_sh3_nvfp4(coeffs_f16: Array, opacities: Array) -> tuple[Array, Array]:
    """Pack ``[N, 16, 3]`` SH3 into 32 B/GS ``[N, 8]`` uint32 + scalar FP32 ``s_dec [1]``.

    Contiguous 32-byte layout per Gaussian (single Blackwell 256-bit ``ld.global.v8.b32``):
        - ``w0``: ``sh0_r (f16)`` | ``sh0_g (f16) << 16``
        - ``w1``: ``sh0_b (f16)`` | ``scale_r (e4m3) << 16`` | ``scale_g (e4m3) << 24``
        - ``w2``: ``scale_b (e4m3)`` | ``R[1,2] << 8`` | ``R[3,4] << 16`` | ``R[5,6] << 24``
        - ``w3``: ``R[7,8]`` | ``R[9,10] << 8`` | ``R[11,12] << 16`` | ``R[13,14] << 24``
        - ``w4``: ``G[1,2]`` | ``G[3,4] << 8`` | ``G[5,6] << 16`` | ``G[7,8] << 24``
        - ``w5``: ``G[9,10]`` | ``G[11,12] << 8`` | ``G[13,14] << 16`` | ``(R[15],G[15]) << 24``
        - ``w6``: ``B[1,2]`` | ``B[3,4] << 8`` | ``B[5,6] << 16`` | ``B[7,8] << 24``
        - ``w7``: ``B[9,10]`` | ``B[11,12] << 8`` | ``B[13,14] << 16`` | ``(B[15],0) << 24``
    """
    n = coeffs_f16.shape[0]
    if n == 0:
        return jnp.zeros((0, 8), dtype=jnp.uint32), jnp.ones((1,), dtype=jnp.float32)
    coeffs_f16 = jnp.asarray(coeffs_f16, dtype=jnp.float16).reshape(n, 16, 3)

    sh0_u16 = jax.lax.bitcast_convert_type(coeffs_f16[:, 0, :], jnp.uint16).astype(jnp.uint32)
    shn = coeffs_f16[:, 1:16, :].astype(jnp.float32)  # [N, 15, 3]

    vis = jnp.asarray(opacities, dtype=jnp.float32) >= _OPACITY_THRESHOLD
    amax_vis = jnp.max(jnp.where(vis[:, None, None], jnp.abs(shn), jnp.float32(0.0)))
    amax_all = jnp.max(jnp.abs(shn))
    amax = jnp.where(jnp.any(vis), amax_vis, amax_all)
    s_dec = jnp.maximum(
        amax / jnp.float32(_NVFP4_FP4_MAX * _NVFP4_FP8_MAX), jnp.float32(1e-12)
    ).astype(jnp.float32)

    ch_amax = jnp.max(jnp.abs(shn), axis=1)  # [N, 3]
    sc_raw = jnp.clip(ch_amax / (jnp.float32(_NVFP4_FP4_MAX) * s_dec), 0.0, _NVFP4_FP8_MAX)
    sc_f8 = sc_raw.astype(jnp.float8_e4m3fn)
    sc_u8 = jax.lax.bitcast_convert_type(sc_f8, jnp.uint8).astype(jnp.uint32)  # [N, 3]

    eff_sc = sc_f8.astype(jnp.float32) * s_dec  # [N, 3]
    pos = eff_sc > jnp.float32(0.0)
    safe_sc = jnp.where(pos, eff_sc, jnp.float32(1.0))[:, None, :]
    norm = jnp.where(pos[:, None, :], shn / safe_sc, jnp.float32(0.0))
    q_u4 = jax.lax.bitcast_convert_type(norm.astype(jnp.float4_e2m1fn), jnp.uint4).astype(
        jnp.uint32
    )  # [N, 15, 3]

    r_q, g_q, b_q = q_u4[:, :, 0], q_u4[:, :, 1], q_u4[:, :, 2]
    c4 = jnp.uint32(4)
    c8 = jnp.uint32(8)
    c16 = jnp.uint32(16)
    c24 = jnp.uint32(24)

    rp = [r_q[:, 2 * p] | (r_q[:, 2 * p + 1] << c4) for p in range(7)]
    gp = [g_q[:, 2 * p] | (g_q[:, 2 * p + 1] << c4) for p in range(7)]
    bp = [b_q[:, 2 * p] | (b_q[:, 2 * p + 1] << c4) for p in range(7)]
    rg15 = r_q[:, 14] | (g_q[:, 14] << c4)
    b15 = b_q[:, 14]

    w0 = sh0_u16[:, 0] | (sh0_u16[:, 1] << c16)
    w1 = sh0_u16[:, 2] | (sc_u8[:, 0] << c16) | (sc_u8[:, 1] << c24)
    w2 = sc_u8[:, 2] | (rp[0] << c8) | (rp[1] << c16) | (rp[2] << c24)
    w3 = rp[3] | (rp[4] << c8) | (rp[5] << c16) | (rp[6] << c24)
    w4 = gp[0] | (gp[1] << c8) | (gp[2] << c16) | (gp[3] << c24)
    w5 = gp[4] | (gp[5] << c8) | (gp[6] << c16) | (rg15 << c24)
    w6 = bp[0] | (bp[1] << c8) | (bp[2] << c16) | (bp[3] << c24)
    w7 = bp[4] | (bp[5] << c8) | (bp[6] << c16) | (b15 << c24)
    return jnp.stack([w0, w1, w2, w3, w4, w5, w6, w7], axis=1), s_dec.reshape((1,))


def _decompress_sh3_nvfp4(packed_u32: Array, decode_scales: Array) -> Array:
    """Decompress 32 B/GS Blackwell NVFP4 ``[N, 8]`` uint32 bitstream to ``[N, 16, 3]`` float16."""
    p = packed_u32.reshape((-1, 8))
    n = p.shape[0]
    if n == 0:
        return jnp.zeros((0, 16, 3), dtype=jnp.float16)

    s_dec = jnp.asarray(decode_scales, dtype=jnp.float32).reshape((-1,))[0]
    w0, w1, w2, w3, w4, w5, w6, w7 = (p[:, k] for k in range(8))

    c8 = jnp.uint32(8)
    c16 = jnp.uint32(16)
    c24 = jnp.uint32(24)
    c4 = jnp.uint32(4)
    m_u16 = jnp.uint32(0xFFFF)
    m_u8 = jnp.uint32(0xFF)
    m_u4 = jnp.uint32(0xF)

    sh0_r = jax.lax.bitcast_convert_type((w0 & m_u16).astype(jnp.uint16), jnp.float16)
    sh0_g = jax.lax.bitcast_convert_type((w0 >> c16).astype(jnp.uint16), jnp.float16)
    sh0_b = jax.lax.bitcast_convert_type((w1 & m_u16).astype(jnp.uint16), jnp.float16)
    sh0 = jnp.stack([sh0_r, sh0_g, sh0_b], axis=-1)[:, None, :]  # [N, 1, 3]

    def _dec_e4m3(u: Array) -> Array:
        return (
            jax.lax.bitcast_convert_type(u.astype(jnp.uint8), jnp.float8_e4m3fn).astype(jnp.float32)
            * s_dec
        )

    sc_r = _dec_e4m3((w1 >> c16) & m_u8)
    sc_g = _dec_e4m3((w1 >> c24) & m_u8)
    sc_b = _dec_e4m3(w2 & m_u8)

    def _dec_ch(pair_bytes: list[Array], last_nib: Array, sc: Array) -> Array:
        b = jnp.stack(pair_bytes, axis=1)  # [N, 7]
        nibs_14 = jnp.stack([b & m_u4, (b >> c4) & m_u4], axis=2).reshape((n, 14))
        nibs_15 = jnp.concatenate([nibs_14, last_nib[:, None]], axis=1)
        vals = jax.lax.bitcast_convert_type(nibs_15.astype(jnp.uint4), jnp.float4_e2m1fn).astype(
            jnp.float32
        )
        return (vals * sc[:, None]).astype(jnp.float16)

    r_bytes = [
        (w2 >> c8) & m_u8,
        (w2 >> c16) & m_u8,
        (w2 >> c24) & m_u8,
        w3 & m_u8,
        (w3 >> c8) & m_u8,
        (w3 >> c16) & m_u8,
        (w3 >> c24) & m_u8,
    ]
    g_bytes = [
        w4 & m_u8,
        (w4 >> c8) & m_u8,
        (w4 >> c16) & m_u8,
        (w4 >> c24) & m_u8,
        w5 & m_u8,
        (w5 >> c8) & m_u8,
        (w5 >> c16) & m_u8,
    ]
    b_bytes = [
        w6 & m_u8,
        (w6 >> c8) & m_u8,
        (w6 >> c16) & m_u8,
        (w6 >> c24) & m_u8,
        w7 & m_u8,
        (w7 >> c8) & m_u8,
        (w7 >> c16) & m_u8,
    ]
    rg15 = (w5 >> c24) & m_u8
    b15 = (w7 >> c24) & m_u8

    ho_r = _dec_ch(r_bytes, rg15 & m_u4, sc_r)
    ho_g = _dec_ch(g_bytes, (rg15 >> c4) & m_u4, sc_g)
    ho_b = _dec_ch(b_bytes, b15 & m_u4, sc_b)
    ho = jnp.stack([ho_r, ho_g, ho_b], axis=-1)  # [N, 15, 3]
    return jnp.concatenate([sh0, ho], axis=1)


def compress_sh3(coeffs: Array, opacities: Array, mode: SHCompressionMode) -> tuple[Array, Array]:
    """Compress ``[N, 16, 3]`` SH3 coefficients into 32B/16B YCoCg or 32B Blackwell NVFP4.

    Returns ``(packed_uint32, decode_scales)``:
        - ``PACKED_32B``: ``([2*N, 4] uint32, [3, 16] float16)``
        - ``PACKED_16B``: ``([N, 4] uint32, [3, 16] float16)``
        - ``NVFP4``: ``([N, 8] uint32, [1] float32)``
    """
    if mode not in (
        SHCompressionMode.PACKED_32B,
        SHCompressionMode.PACKED_16B,
        SHCompressionMode.NVFP4,
    ):
        raise ValueError(f"compress_sh3 requires PACKED_32B, PACKED_16B, or NVFP4, got {mode}")

    coeffs_f16 = jnp.asarray(coeffs, dtype=jnp.float16).reshape(-1, 16, 3)
    if mode is SHCompressionMode.NVFP4:
        from splatax._ops import _use_pallas

        if _use_pallas(jnp.float32):
            from splatax.pallas._mgpu import _is_blackwell

            if _is_blackwell():
                from splatax.pallas.inference_fused import compress_sh3_nvfp4_pallas

                return compress_sh3_nvfp4_pallas(coeffs_f16, opacities)
        return _compress_sh3_nvfp4(coeffs_f16, opacities)
    n = coeffs_f16.shape[0]
    inv_scales, decode_scales = _compute_sh3_scales(coeffs_f16, jnp.asarray(opacities), mode)
    if n == 0:
        rows = 2 * n if mode is SHCompressionMode.PACKED_32B else n
        return jnp.zeros((rows, 4), dtype=jnp.uint32), decode_scales

    c = coeffs_f16.astype(jnp.float32)
    r0 = c[:, 0, 0] * SH_Y00 + SH_BIAS
    g0 = c[:, 0, 1] * SH_Y00 + SH_BIAS
    b0 = c[:, 0, 2] * SH_Y00 + SH_BIAS
    dc_y, dc_co, dc_cg = _rgb_to_ycocg(r0, g0, b0)
    y_u16 = jax.lax.bitcast_convert_type(dc_y.astype(jnp.float16), jnp.uint16).astype(jnp.uint32)

    ho_y, ho_co, ho_cg = _rgb_to_ycocg(c[:, 1:, 0], c[:, 1:, 1], c[:, 1:, 2])  # [N, 15]
    u_y = _quantize_u1(ho_y, inv_scales[0, 1:][None, :], 31.0)  # [N, 15] in [0, 63]

    if mode is SHCompressionMode.PACKED_32B:
        u_co = _quantize_u1(ho_co, inv_scales[1, 1:][None, :], 7.0)  # [N, 15] in [0, 15]
        u_cg = _quantize_u1(ho_cg, inv_scales[2, 1:][None, :], 7.0)  # [N, 15] in [0, 15]

        co_r = _round_fp16_mantissa_u16(dc_co.astype(jnp.float16), 9).astype(jnp.uint32)
        cg_r = _round_fp16_mantissa_u16(dc_cg.astype(jnp.float16), 9).astype(jnp.uint32)
        co15 = (co_r >> jnp.uint32(1)) & jnp.uint32(0x7FFF)
        cg15 = (cg_r >> jnp.uint32(1)) & jnp.uint32(0x7FFF)

        b0_w = y_u16 | (co15 << jnp.uint32(16)) | ((cg15 >> jnp.uint32(14)) << jnp.uint32(31))

        # Interleaved CoCg bytes for k=2..15 (indices 1..14 in 0-based ho arrays)
        cocg_byte = (u_co << jnp.uint32(4)) | u_cg  # [N, 15]
        b1_w = (
            cocg_byte[:, 1]
            | (cocg_byte[:, 2] << jnp.uint32(8))
            | (cocg_byte[:, 3] << jnp.uint32(16))
            | (cocg_byte[:, 4] << jnp.uint32(24))
        )
        b2_w = (
            cocg_byte[:, 5]
            | (cocg_byte[:, 6] << jnp.uint32(8))
            | (cocg_byte[:, 7] << jnp.uint32(16))
            | (cocg_byte[:, 8] << jnp.uint32(24))
        )
        b3_w = (
            cocg_byte[:, 9]
            | (cocg_byte[:, 10] << jnp.uint32(8))
            | (cocg_byte[:, 11] << jnp.uint32(16))
            | (cocg_byte[:, 12] << jnp.uint32(24))
        )
        cocg_tail16 = cocg_byte[:, 13] | (cocg_byte[:, 14] << jnp.uint32(8))

        hdr28 = (
            (cg15 & jnp.uint32(0x3FFF))
            | (u_y[:, 0] << jnp.uint32(14))
            | (u_co[:, 0] << jnp.uint32(20))
            | (u_cg[:, 0] << jnp.uint32(24))
        )

        # Four 24-bit Y chunks for k=2..15 (u_y indices 1..14, zero-padded to 16)
        u_y_pad = jnp.concatenate([u_y[:, 1:], jnp.zeros((n, 2), dtype=jnp.uint32)], axis=1)
        yp0 = (
            u_y_pad[:, 0]
            | (u_y_pad[:, 1] << jnp.uint32(6))
            | (u_y_pad[:, 2] << jnp.uint32(12))
            | (u_y_pad[:, 3] << jnp.uint32(18))
        )
        yp1 = (
            u_y_pad[:, 4]
            | (u_y_pad[:, 5] << jnp.uint32(6))
            | (u_y_pad[:, 6] << jnp.uint32(12))
            | (u_y_pad[:, 7] << jnp.uint32(18))
        )
        yp2 = (
            u_y_pad[:, 8]
            | (u_y_pad[:, 9] << jnp.uint32(6))
            | (u_y_pad[:, 10] << jnp.uint32(12))
            | (u_y_pad[:, 11] << jnp.uint32(18))
        )
        yp3 = u_y_pad[:, 12] | (u_y_pad[:, 13] << jnp.uint32(6))

        rem0 = hdr28 | (yp0 << jnp.uint32(28))
        rem1 = (yp0 >> jnp.uint32(4)) | (yp1 << jnp.uint32(20))
        rem2 = (yp1 >> jnp.uint32(12)) | (yp2 << jnp.uint32(12))
        rem3 = (yp2 >> jnp.uint32(20)) | (yp3 << jnp.uint32(4))

        b4_w = cocg_tail16 | (rem0 << jnp.uint32(16))
        b5_w = (rem0 >> jnp.uint32(16)) | (rem1 << jnp.uint32(16))
        b6_w = (rem1 >> jnp.uint32(16)) | (rem2 << jnp.uint32(16))
        b7_w = (rem2 >> jnp.uint32(16)) | (rem3 << jnp.uint32(16))

        blk0 = jnp.stack([b0_w, b1_w, b2_w, b3_w], axis=1)
        blk1 = jnp.stack([b4_w, b5_w, b6_w, b7_w], axis=1)
        return jnp.concatenate([blk0, blk1], axis=0), decode_scales

    # PACKED_16B
    co_r = _round_fp16_mantissa_u16(dc_co.astype(jnp.float16), 5).astype(jnp.uint32)
    cg_r = _round_fp16_mantissa_u16(dc_cg.astype(jnp.float16), 5).astype(jnp.uint32)
    co11 = (co_r >> jnp.uint32(5)) & jnp.uint32(0x7FF)
    cg11 = (cg_r >> jnp.uint32(5)) & jnp.uint32(0x7FF)

    b0_w = y_u16 | (co11 << jnp.uint32(16)) | (cg11 << jnp.uint32(27))
    u_y_pad = jnp.concatenate([u_y, jnp.zeros((n, 1), dtype=jnp.uint32)], axis=1)
    yp0 = (
        u_y_pad[:, 0]
        | (u_y_pad[:, 1] << jnp.uint32(6))
        | (u_y_pad[:, 2] << jnp.uint32(12))
        | (u_y_pad[:, 3] << jnp.uint32(18))
    )
    yp1 = (
        u_y_pad[:, 4]
        | (u_y_pad[:, 5] << jnp.uint32(6))
        | (u_y_pad[:, 6] << jnp.uint32(12))
        | (u_y_pad[:, 7] << jnp.uint32(18))
    )
    yp2 = (
        u_y_pad[:, 8]
        | (u_y_pad[:, 9] << jnp.uint32(6))
        | (u_y_pad[:, 10] << jnp.uint32(12))
        | (u_y_pad[:, 11] << jnp.uint32(18))
    )
    yp3 = u_y_pad[:, 12] | (u_y_pad[:, 13] << jnp.uint32(6)) | (u_y_pad[:, 14] << jnp.uint32(12))
    cg11_hi = (cg11 >> jnp.uint32(5)) & jnp.uint32(0x3F)
    b1_w = cg11_hi | (yp0 << jnp.uint32(6)) | (yp1 << jnp.uint32(30))
    b2_w = (yp1 >> jnp.uint32(2)) | (yp2 << jnp.uint32(22))
    b3_w = (yp2 >> jnp.uint32(10)) | (yp3 << jnp.uint32(14))
    return jnp.stack([b0_w, b1_w, b2_w, b3_w], axis=1), decode_scales


def decompress_sh3(packed: Array, decode_scales: Array, mode: SHCompressionMode) -> Array:
    """Decompress 32B/16B YCoCg or 32B NVFP4 uint32 bitstream to ``[N, 16, 3]`` float16."""
    if mode not in (
        SHCompressionMode.PACKED_32B,
        SHCompressionMode.PACKED_16B,
        SHCompressionMode.NVFP4,
    ):
        raise ValueError(f"decompress_sh3 requires PACKED_32B, PACKED_16B, or NVFP4, got {mode}")

    packed_u32 = jnp.asarray(packed, dtype=jnp.uint32)
    if mode is SHCompressionMode.NVFP4:
        return _decompress_sh3_nvfp4(packed_u32, decode_scales)
    scales_f16 = jnp.asarray(decode_scales, dtype=jnp.float16)  # [3, 16]
    inv_y00 = jnp.float16(1.0 / SH_Y00)
    neg_bias_y00 = jnp.float16(-SH_BIAS / SH_Y00)

    def _decode_ho(u_int: Array, max_q: float, scale_15: Array) -> Array:
        # Matches: (u * spread) * inv_norm + offset -> signed square -> * scale in fp16
        spread_f = 4.0 if max_q == 31.0 else 16.0
        spread = jnp.float16(spread_f)
        inv_norm = jnp.float16(1.0 / (spread_f * max_q))
        offset = jnp.float16(-(max_q + 1.0) / max_q)
        v = (u_int.astype(jnp.float16) * spread) * inv_norm + offset
        v_sq = jnp.copysign((v * v).astype(jnp.float16), v)
        return (v_sq * scale_15[None, :]).astype(jnp.float16)

    if mode is SHCompressionMode.PACKED_32B:
        n = packed_u32.shape[0] // 2
        if n == 0:
            return jnp.zeros((0, 16, 3), dtype=jnp.float16)
        b0, b1, b2, b3 = packed_u32[:n, 0], packed_u32[:n, 1], packed_u32[:n, 2], packed_u32[:n, 3]
        b4, b5, b6, b7 = packed_u32[n:, 0], packed_u32[n:, 1], packed_u32[n:, 2], packed_u32[n:, 3]

        dc_y = jax.lax.bitcast_convert_type(
            (b0 & jnp.uint32(0xFFFF)).astype(jnp.uint16), jnp.float16
        )
        dc_co = jax.lax.bitcast_convert_type(
            ((b0 >> jnp.uint32(15)) & jnp.uint32(0xFFFE)).astype(jnp.uint16), jnp.float16
        )
        dc_cg_bits = ((b0 >> jnp.uint32(16)) & jnp.uint32(0x8000)) | (
            (b4 >> jnp.uint32(15)) & jnp.uint32(0x7FFE)
        )
        dc_cg = jax.lax.bitcast_convert_type(dc_cg_bits.astype(jnp.uint16), jnp.float16)

        k1_raw = (b4 >> jnp.uint32(30)) | (b5 << jnp.uint32(2))
        u_y1 = k1_raw & jnp.uint32(0x3F)
        u_co1 = (k1_raw >> jnp.uint32(6)) & jnp.uint32(0xF)
        u_cg1 = (k1_raw >> jnp.uint32(10)) & jnp.uint32(0xF)

        co_list = [u_co1]
        cg_list = [u_cg1]
        for w in (b1, b2, b3):
            for s in (0, 8, 16, 24):
                byte = (w >> jnp.uint32(s)) & jnp.uint32(0xFF)
                co_list.append(byte >> jnp.uint32(4))
                cg_list.append(byte & jnp.uint32(0xF))
        for s in (0, 8):
            byte = (b4 >> jnp.uint32(s)) & jnp.uint32(0xFF)
            co_list.append(byte >> jnp.uint32(4))
            cg_list.append(byte & jnp.uint32(0xF))

        # 84-bit Y stream starting at b5 bit 12 through b7 bit 31
        ys = [u_y1]
        words = (b5, b6, b7, jnp.zeros_like(b7))
        for j in range(14):
            bit_off = 12 + j * 6
            wi = bit_off // 32
            sh = bit_off % 32
            if sh <= 26:
                val = (words[wi] >> jnp.uint32(sh)) & jnp.uint32(0x3F)
            else:
                val = (
                    (words[wi] >> jnp.uint32(sh)) | (words[wi + 1] << jnp.uint32(32 - sh))
                ) & jnp.uint32(0x3F)
            ys.append(val)

        u_y_all = jnp.stack(ys, axis=1)  # [N, 15]
        u_co_all = jnp.stack(co_list, axis=1)
        u_cg_all = jnp.stack(cg_list, axis=1)

        ho_y = _decode_ho(u_y_all, 31.0, scales_f16[0, 1:])
        ho_co = _decode_ho(u_co_all, 7.0, scales_f16[1, 1:])
        ho_cg = _decode_ho(u_cg_all, 7.0, scales_f16[2, 1:])

        y_all = jnp.concatenate([dc_y[:, None], ho_y], axis=1)
        co_all = jnp.concatenate([dc_co[:, None], ho_co], axis=1)
        cg_all = jnp.concatenate([dc_cg[:, None], ho_cg], axis=1)

        y_sub_cg = (y_all - cg_all).astype(jnp.float16)
        r_all = (y_sub_cg + co_all).astype(jnp.float16)
        g_all = (y_all + cg_all).astype(jnp.float16)
        b_all = (y_sub_cg - co_all).astype(jnp.float16)

        rgb = jnp.stack([r_all, g_all, b_all], axis=-1)  # [N, 16, 3]
        dc_fixed = (rgb[:, 0, :] * inv_y00 + neg_bias_y00).astype(jnp.float16)
        return rgb.at[:, 0, :].set(dc_fixed)

    # PACKED_16B
    n = packed_u32.shape[0]
    if n == 0:
        return jnp.zeros((0, 16, 3), dtype=jnp.float16)
    b0, b1, b2, b3 = packed_u32[:, 0], packed_u32[:, 1], packed_u32[:, 2], packed_u32[:, 3]

    dc_y = jax.lax.bitcast_convert_type((b0 & jnp.uint32(0xFFFF)).astype(jnp.uint16), jnp.float16)
    dc_co = jax.lax.bitcast_convert_type(
        (((b0 >> jnp.uint32(16)) & jnp.uint32(0x7FF)) << jnp.uint32(5)).astype(jnp.uint16),
        jnp.float16,
    )
    cg11 = (b0 >> jnp.uint32(27)) | ((b1 & jnp.uint32(0x3F)) << jnp.uint32(5))
    dc_cg = jax.lax.bitcast_convert_type(
        ((cg11 & jnp.uint32(0x7FF)) << jnp.uint32(5)).astype(jnp.uint16), jnp.float16
    )

    s0 = (b1 >> jnp.uint32(6)) | (b2 << jnp.uint32(26))
    s1 = (b2 >> jnp.uint32(6)) | (b3 << jnp.uint32(26))
    s2 = b3 >> jnp.uint32(6)
    s_words = (s0, s1, s2, jnp.zeros_like(s2))
    ys = []
    for j in range(15):
        bit_off = j * 6
        wi = bit_off // 32
        sh = bit_off % 32
        if sh <= 26:
            val = (s_words[wi] >> jnp.uint32(sh)) & jnp.uint32(0x3F)
        else:
            val = (
                (s_words[wi] >> jnp.uint32(sh)) | (s_words[wi + 1] << jnp.uint32(32 - sh))
            ) & jnp.uint32(0x3F)
        ys.append(val)
    u_y_all = jnp.stack(ys, axis=1)  # [N, 15]
    ho_y = _decode_ho(u_y_all, 31.0, scales_f16[0, 1:])  # [N, 15]

    dc_y_sub_cg = (dc_y - dc_cg).astype(jnp.float16)
    dc_r = ((dc_y_sub_cg + dc_co) * inv_y00 + neg_bias_y00).astype(jnp.float16)
    dc_g = ((dc_y + dc_cg) * inv_y00 + neg_bias_y00).astype(jnp.float16)
    dc_b = ((dc_y_sub_cg - dc_co) * inv_y00 + neg_bias_y00).astype(jnp.float16)
    dc_rgb = jnp.stack([dc_r, dc_g, dc_b], axis=-1)[:, None, :]  # [N, 1, 3]
    ho_rgb = jnp.broadcast_to(ho_y[:, :, None], (n, 15, 3))
    return jnp.concatenate([dc_rgb, ho_rgb], axis=1)


__all__ = ["compress_sh3", "decompress_sh3"]
