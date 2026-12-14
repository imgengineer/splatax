# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Blackwell NVFP4 SH3 inference and native Pallas BF16/NVFP4 training paths."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from splatax import (
    fully_fused_projection,
    isect_offset_encode,
    isect_tiles,
    rasterization,
    rasterize_to_pixels,
    spherical_harmonics,
)
from splatax._ops import _fake_quant_shN_nvfp4_ste, _use_pallas
from splatax.experimental.render import (
    GaussianInferenceRenderer,
    render_scene,
)
from splatax.experimental.render._sh_codec import (
    _compress_sh3_nvfp4,
    _decompress_sh3_nvfp4,
    compress_sh3,
    decompress_sh3,
)
from splatax.optimizers import SelectiveAdam
from splatax.scene import GaussianInferenceScene, SHCompressionMode
from splatax.training import TrainConfig, Trainer, create_splats_from_points

_HAS_GPU_PALLAS = jax.default_backend() == "gpu" and _use_pallas(jnp.float32)


def _has_blackwell() -> bool:
    if not _HAS_GPU_PALLAS:
        return False
    from splatax.pallas._mgpu import _is_blackwell

    return bool(_is_blackwell())


def _make_synthetic_scene(n: int = 256, seed: int = 0):
    rng = np.random.default_rng(seed)
    means = jnp.asarray(rng.uniform(-1.5, 1.5, size=(n, 3)), dtype=jnp.float32)
    quats = rng.normal(size=(n, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    quats_j = jnp.asarray(quats, dtype=jnp.float32)
    scales = jnp.asarray(np.exp(rng.uniform(-4.5, -2.5, size=(n, 3))), dtype=jnp.float32)
    opacities = jnp.asarray(rng.uniform(0.15, 0.95, size=(n,)), dtype=jnp.float32)
    sh0 = jnp.asarray(rng.normal(0.0, 0.8, size=(n, 1, 3)), dtype=jnp.float32)
    shN = jnp.asarray(rng.normal(0.0, 0.15, size=(n, 15, 3)), dtype=jnp.float32)
    viewmat = jnp.array(
        [[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 4.5], [0.0, 0.0, 0.0, 1.0]]],
        dtype=jnp.float32,
    )
    K = jnp.array([[[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    return means, quats_j, scales, opacities, sh0, shN, viewmat, K


# ---------------------------------------------------------------------------
# Track 2A: 32 B/GS NVFP4 SH3 Compressed Inference
# ---------------------------------------------------------------------------


def test_nvfp4_codec_roundtrip_and_edge_cases():
    # Empty scene
    p0, m0 = compress_sh3(
        jnp.zeros((0, 48), dtype=jnp.float16),
        jnp.zeros((0,), dtype=jnp.float16),
        SHCompressionMode.NVFP4,
    )
    assert p0.shape == (0, 8) and p0.dtype == jnp.uint32
    assert m0.shape == (1,) and m0.dtype == jnp.float32
    d0 = decompress_sh3(p0, m0, SHCompressionMode.NVFP4)
    assert d0.shape == (0, 16, 3)

    # Random SH3 + outliers + zero opacity
    rng = np.random.default_rng(7)
    coeffs = rng.normal(0.0, 0.15, size=(1024, 16, 3)).astype(np.float32)
    coeffs[:, 0, :] = rng.normal(0.0, 1.2, size=(1024, 3)).astype(np.float32)
    coeffs[0, 1:, :] = 0.0  # all-zero higher order
    coeffs[1, 1, :] = 12.0  # large outlier
    coeffs_f16 = jnp.asarray(coeffs, dtype=jnp.float16)
    opa_f16 = jnp.asarray(rng.uniform(0.0, 1.0, size=(1024,)), dtype=jnp.float16).at[2].set(0.0)

    packed_nv, meta_nv = _compress_sh3_nvfp4(coeffs_f16.reshape(1024, 48), opa_f16)
    assert packed_nv.shape == (1024, 8) and packed_nv.dtype == jnp.uint32
    assert meta_nv.shape == (1,) and meta_nv.dtype == jnp.float32
    dec_nv = _decompress_sh3_nvfp4(packed_nv, meta_nv)
    assert dec_nv.shape == (1024, 16, 3) and bool(jnp.all(jnp.isfinite(dec_nv)))

    # DC band is exact FP16
    dc_err = float(jnp.max(jnp.abs(dec_nv[:, 0, :] - coeffs_f16[:, 0, :])))
    assert dc_err == 0.0

    # Higher-order RMSE beats YCoCg 32B at identical 32 B/GS footprint
    p32, m32 = compress_sh3(coeffs_f16.reshape(1024, 48), opa_f16, SHCompressionMode.PACKED_32B)
    dec_32 = decompress_sh3(p32, m32, SHCompressionMode.PACKED_32B)
    ho_nv = float(
        jnp.sqrt(jnp.mean((dec_nv[3:, 1:, :].astype(jnp.float32) - coeffs[3:, 1:, :]) ** 2))
    )
    ho_32 = float(
        jnp.sqrt(jnp.mean((dec_32[3:, 1:, :].astype(jnp.float32) - coeffs[3:, 1:, :]) ** 2))
    )
    assert ho_nv < ho_32


@pytest.mark.skipif(not _has_blackwell(), reason="Requires Blackwell GPU for PTX NVFP4 encoder")
def test_nvfp4_pallas_encoder_matches_jax():
    from splatax.pallas.inference_fused import compress_sh3_nvfp4_pallas

    rng = np.random.default_rng(19)
    n = 1029  # non-multiple of 256
    coeffs = rng.normal(0.0, 0.2, size=(n, 16, 3)).astype(np.float32)
    coeffs[:, 0, :] = rng.normal(0.0, 1.0, size=(n, 3)).astype(np.float32)
    coeffs[0, 1:, :] = 0.0
    coeffs_f16 = jnp.asarray(coeffs, dtype=jnp.float16).reshape(n, 48)
    opa_f16 = jnp.asarray(rng.uniform(0.0, 1.0, size=(n,)), dtype=jnp.float16).at[5].set(0.0)

    p_ref, m_ref = _compress_sh3_nvfp4(coeffs_f16, opa_f16)
    p_pal, m_pal = compress_sh3_nvfp4_pallas(coeffs_f16, opa_f16)
    np.testing.assert_allclose(np.asarray(m_pal), np.asarray(m_ref), rtol=1e-6, atol=1e-7)
    dec_ref = np.asarray(_decompress_sh3_nvfp4(p_ref, m_ref), dtype=np.float32)
    dec_pal = np.asarray(_decompress_sh3_nvfp4(p_pal, m_pal), dtype=np.float32)
    np.testing.assert_allclose(dec_pal, dec_ref, rtol=1e-3, atol=2e-3)


@pytest.mark.parametrize("tile_size", [8, 16])
def test_nvfp4_inference_renderer_parity(tile_size: int):
    means, quats, scales, opacities, sh0, shN, viewmat, K = _make_synthetic_scene(n=512, seed=3)
    colors = jnp.concatenate([sh0, shN], axis=1)
    scene_none = GaussianInferenceScene.from_gaussian_tensors(
        means, quats, scales, opacities, colors, sh_degree=3, sh_compression="none", id="none"
    )
    scene_nv = GaussianInferenceScene.from_gaussian_tensors(
        means, quats, scales, opacities, colors, sh_degree=3, sh_compression="nvfp4", id="nvfp4"
    )
    assert scene_nv.sh_compression_mode is SHCompressionMode.NVFP4

    vm2 = viewmat[0]
    k2 = K[0]
    # Stateless float32 render_scene parity
    ret_none = render_scene(scene_none, viewmat=vm2, K=k2, width=64, height=64, tile_size=tile_size)
    ret_nv = render_scene(scene_nv, viewmat=vm2, K=k2, width=64, height=64, tile_size=tile_size)
    assert bool(jnp.all(jnp.isfinite(ret_nv.frame)))
    mse_stateless = float(jnp.mean((ret_none.frame - ret_nv.frame) ** 2))
    psnr_stateless = -10.0 * np.log10(max(mse_stateless, 1e-12))
    assert psnr_stateless > 42.0, (
        f"NVFP4 stateless tile={tile_size} PSNR too low: {psnr_stateless:.2f}"
    )

    # Stateful float16 RGBT renderer parity across SH degrees 0..3
    with (
        GaussianInferenceRenderer(scene_none, tile_size=tile_size) as rend_none,
        GaussianInferenceRenderer(scene_nv, tile_size=tile_size) as rend_nv,
    ):
        for deg in (0, 1, 2, 3):
            out_none = rend_none.render(viewmat=vm2, K=k2, width=64, height=64, sh_degree=deg).frame
            out_nv = rend_nv.render(viewmat=vm2, K=k2, width=64, height=64, sh_degree=deg).frame
            assert out_nv.shape == (1, 64, 64, 4) and bool(jnp.all(jnp.isfinite(out_nv)))
            rgb_none = out_none[..., :3].astype(jnp.float32)
            rgb_nv = out_nv[..., :3].astype(jnp.float32)
            mse = float(jnp.mean((rgb_none - rgb_nv) ** 2))
            if deg == 0:
                # DC band is lossless FP16
                assert mse < 1e-6
            else:
                psnr = -10.0 * np.log10(max(mse, 1e-12))
                assert psnr > 42.0, f"NVFP4 deg={deg} tile={tile_size} PSNR too low: {psnr:.2f}"


# ---------------------------------------------------------------------------
# Track 2B-1: Native bfloat16 shN Parameter + Stochastic Rounding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("moment_mode", ["float32", "bfloat16", "bfloat16_row", "rmsprop_row"])
def test_selective_adam_bf16_param_sr_unbiased(moment_mode: str):
    n = 128
    p0 = jnp.ones((n, 15, 3), dtype=jnp.bfloat16)
    m_dtype = jnp.bfloat16 if moment_mode in ("bfloat16", "bfloat16_row") else jnp.float32
    row_v = moment_mode in ("bfloat16_row", "rmsprop_row")
    drop_m = moment_mode == "rmsprop_row"

    opt = SelectiveAdam(
        [p0],
        lr=1e-4,
        eps=1e-15,
        moment_dtype=m_dtype,
        row_second_moment=row_v,
        drop_first_moment=drop_m,
    )
    opt_ref = SelectiveAdam(
        [jnp.ones((n, 15, 3), dtype=jnp.float32)],
        lr=1e-4,
        eps=1e-15,
        moment_dtype=jnp.float32,
        row_second_moment=row_v,
        drop_first_moment=drop_m,
    )
    # Each per-step update (~3e-4..3e-3) is < 0.5 BF16 ULP at 1.0 (3.9e-3), so deterministic
    # RNE would stall completely at 1.0, whereas SR tracks the FP32 reference unbiasedly!
    g = jnp.ones((n, 15, 3), dtype=jnp.float32) * 0.05
    vis = jnp.ones((n,), dtype=jnp.bool_)
    p = p0
    p_ref = jnp.ones((n, 15, 3), dtype=jnp.float32)
    for _ in range(40):
        p = opt.step(visibility=vis, grads=g)
        p_ref = opt_ref.step(visibility=vis, grads=g)
    assert p is not None and p.dtype == jnp.bfloat16
    assert p_ref is not None
    st = opt.state[opt._param_key(p)]
    if row_v:
        assert st["exp_avg_sq"].dtype == jnp.float32
        assert st["exp_avg_sq"].shape == (n, 1, 1)
    mean_delta = float(jnp.mean(p.astype(jnp.float32)) - 1.0)
    ref_delta = float(jnp.mean(p_ref) - 1.0)
    assert abs(mean_delta - ref_delta) < 1e-3, (
        f"SR mean_delta={mean_delta:.6f} drifted from FP32 ref_delta={ref_delta:.6f}"
    )


@pytest.mark.skipif(not _HAS_GPU_PALLAS, reason="Requires GPU Pallas backend")
@pytest.mark.parametrize("defer_bwd", [False, True])
def test_pallas_sh_bf16_shn_parity(defer_bwd: bool):
    from splatax.pallas.sh import spherical_harmonics_pallas

    means, _, _, _, sh0, shN, viewmat, _ = _make_synthetic_scene(n=257, seed=11)
    shN_bf16 = shN.astype(jnp.bfloat16)
    shN_ref = shN_bf16.astype(jnp.float32)
    mask = jnp.arange(257) % 3 != 0

    def _f(m, c0, cN):
        out = spherical_harmonics_pallas(
            3,
            m,
            viewmat,
            (c0, cN),
            masks=mask[None, :],
            clamp_rgb=True,
            defer_bwd=defer_bwd,
        )
        return jnp.sum(out * jnp.sin(jnp.arange(out.size, dtype=jnp.float32).reshape(out.shape)))

    val_bf16, grads_bf16 = jax.value_and_grad(_f, argnums=(0, 1, 2))(means, sh0, shN_bf16)
    val_ref, grads_ref = jax.value_and_grad(_f, argnums=(0, 1, 2))(means, sh0, shN_ref)
    assert grads_bf16[2].dtype == jnp.bfloat16
    np.testing.assert_allclose(np.asarray(val_bf16), np.asarray(val_ref), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(grads_bf16[0]), np.asarray(grads_ref[0]), rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(
        np.asarray(grads_bf16[1]), np.asarray(grads_ref[1]), rtol=1e-4, atol=1e-4
    )
    if not defer_bwd:
        np.testing.assert_allclose(
            np.asarray(grads_bf16[2], dtype=np.float32),
            np.asarray(grads_ref[2].astype(jnp.bfloat16), dtype=np.float32),
            rtol=1e-2,
            atol=1e-3,
        )


@pytest.mark.skipif(not _HAS_GPU_PALLAS, reason="Requires GPU Pallas backend")
@pytest.mark.parametrize("moment_mode", ["float32", "bfloat16", "bfloat16_row", "rmsprop_row"])
def test_pallas_trainer_tail_bf16_shn(moment_mode: str):
    from splatax.pallas.selective_adam import selective_adam_trainer_tail_pallas

    n = 96
    rng = np.random.default_rng(23)
    means = jnp.asarray(rng.normal(0.0, 1.0, size=(n, 3)), dtype=jnp.float32)
    scales = jnp.asarray(rng.uniform(-4.0, -2.0, size=(n, 3)), dtype=jnp.float32)
    quats = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (n, 4)).copy()
    opacities = jnp.asarray(rng.uniform(-1.0, 1.0, size=(n,)), dtype=jnp.float32)
    sh0 = jnp.asarray(rng.normal(0.0, 0.5, size=(n, 1, 3)), dtype=jnp.float32)
    shN = jnp.asarray(rng.normal(0.0, 0.1, size=(n, 15, 3)), dtype=jnp.bfloat16)

    params = (means, scales, quats, opacities, sh0, shN)
    grads = (
        jnp.asarray(rng.normal(0.0, 0.02, size=(n, 3)), dtype=jnp.float32),
        jnp.asarray(rng.normal(0.0, 0.02, size=(n, 3)), dtype=jnp.float32),
        jnp.asarray(rng.normal(0.0, 0.02, size=(n, 4)), dtype=jnp.float32),
        jnp.asarray(rng.normal(0.0, 0.02, size=(n,)), dtype=jnp.float32),
        jnp.asarray(rng.normal(0.0, 0.02, size=(n, 1, 3)), dtype=jnp.float32),
        jnp.zeros((n, 15, 3), dtype=jnp.bfloat16),
    )
    m_shn = (
        jnp.zeros((n, 0, 1), dtype=jnp.bfloat16)
        if moment_mode == "rmsprop_row"
        else jnp.zeros(
            (n, 15, 3),
            dtype=jnp.bfloat16 if moment_mode in ("bfloat16", "bfloat16_row") else jnp.float32,
        )
    )
    v_shn = (
        jnp.zeros((n, 1, 1), dtype=jnp.float32)
        if moment_mode in ("bfloat16_row", "rmsprop_row")
        else jnp.zeros((n, 15, 3), dtype=jnp.bfloat16 if moment_mode == "bfloat16" else jnp.float32)
    )
    exp_avgs = tuple(jnp.zeros_like(p) for p in params[:5]) + (m_shn,)
    exp_avg_sqs = tuple(jnp.zeros_like(p) for p in params[:5]) + (v_shn,)
    radii = jnp.full((1, n, 2), 8, dtype=jnp.int32).at[0, 0, :].set(0)
    lrs = jnp.array([1e-3, 5e-3, 1e-3, 5e-2, 2.5e-3, 1e-2], dtype=jnp.float32)

    p_out, _m_out, v_out, _, _, _ = selective_adam_trainer_tail_pallas(
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        scales_act=None,
        opacities_act=None,
        radii=radii,
        o_cam_plus=jnp.array([0.0, 0.0, 4.0], dtype=jnp.float32),
        raw_2d=jnp.zeros((1, n, 2), dtype=jnp.float32),
        grad2d=jnp.zeros((n,), dtype=jnp.float32),
        count=jnp.zeros((n,), dtype=jnp.float32),
        radii_stat=jnp.zeros((n,), dtype=jnp.float32),
        n_active=jnp.int32(n),
        lrs=lrs,
        sh_degree=3,
        b1=0.9,
        b2=0.999,
        eps=1e-15,
        scale_x=32.0,
        scale_y=32.0,
        inv_max_wh=1.0 / 64.0,
        sh_grad_masked=True,
        sr_seed=jnp.int32(12345),
    )
    assert p_out[5].dtype == jnp.bfloat16
    assert bool(jnp.all(jnp.isfinite(p_out[5])))
    # Invisible row 0 must remain unchanged; visible rows must update
    np.testing.assert_array_equal(np.asarray(p_out[5][0]), np.asarray(shN[0]))
    assert (
        float(jnp.max(jnp.abs(p_out[5][1:].astype(jnp.float32) - shN[1:].astype(jnp.float32)))) > 0
    )
    if moment_mode in ("bfloat16_row", "rmsprop_row"):
        assert v_out[5].dtype == jnp.float32 and v_out[5].shape == (n, 1, 1)


# ---------------------------------------------------------------------------
# Track 2B-2: Native 32 B BF16 AoS Rasterizer
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_GPU_PALLAS, reason="Requires GPU Pallas backend")
@pytest.mark.parametrize("cfg_mode", ["std", "compact_mask", "absgrad", "bg_alpha", "det"])
def test_pallas_bf16_aos_rasterize_parity(cfg_mode: str):
    means, quats, scales, opacities, sh0, shN, viewmat, K = _make_synthetic_scene(n=320, seed=5)
    w, h, ts = 64, 64, 16
    tw, th = w // ts, h // ts
    radii, means2d, depths, conics, _ = fully_fused_projection(
        means, None, quats, scales, viewmat, K, w, h
    )
    colors = spherical_harmonics(3, means, viewmat, (sh0, shN), clamp_rgb=True)
    det = cfg_mode == "det"
    want_compact = cfg_mode == "compact_mask"
    isect_out = isect_tiles(
        means2d,
        radii,
        depths,
        ts,
        tw,
        th,
        conics=conics,
        opacities=opacities[None, :],
        _return_pair_count=True,
        _return_det_perm=det,
        _return_compact_vis=want_compact,
    )
    compact_vis = None
    det_perm = None
    if want_compact:
        *isect_out, compact_vis = isect_out
    if det:
        *isect_out, det_perm = isect_out
    _, isect_ids, flatten_ids, pair_count = isect_out
    offsets = isect_offset_encode(isect_ids, 1, tw, th, _pair_count=pair_count).reshape(1, th, tw)

    bg = jnp.array([[0.15, 0.25, 0.35]], dtype=jnp.float32) if cfg_mode == "bg_alpha" else None
    absgrad = cfg_mode == "absgrad"
    carrier = jnp.zeros_like(means2d) if absgrad else None
    has_alpha_grad = cfg_mode == "bg_alpha"
    mask_sh = cfg_mode == "compact_mask"

    def _run(m2d, con, col, opa, car, bf16_aos: bool):
        rgb, alpha = rasterize_to_pixels(
            m2d,
            con,
            col,
            opa,
            w,
            h,
            ts,
            offsets,
            flatten_ids,
            backgrounds=bg,
            absgrad=absgrad,
            absgrad_carrier=car,
            deterministic=det,
            _pair_count=pair_count,
            _has_alpha_grad=has_alpha_grad,
            _det_perm=det_perm,
            _compact_vis=compact_vis,
            _radii=radii if mask_sh else None,
            _skip_invisible_zero=mask_sh,
            _mask_sh_grad=mask_sh,
            _bf16_aos=bf16_aos,
        )
        loss = jnp.mean((rgb - 0.5) ** 2)
        if has_alpha_grad:
            loss = loss + 0.1 * jnp.mean(alpha**2)
        return loss, (rgb, alpha)

    (l_fp32, (rgb_fp32, _a_fp32)), g_fp32 = jax.value_and_grad(
        lambda m, c, col, o, car: _run(m, c, col, o, car, False),
        argnums=(0, 1, 2, 3, 4) if absgrad else (0, 1, 2, 3),
        has_aux=True,
    )(means2d, conics, colors, opacities[None, :], carrier)
    (l_bf16, (rgb_bf16, a_bf16)), g_bf16 = jax.value_and_grad(
        lambda m, c, col, o, car: _run(m, c, col, o, car, True),
        argnums=(0, 1, 2, 3, 4) if absgrad else (0, 1, 2, 3),
        has_aux=True,
    )(means2d, conics, colors, opacities[None, :], carrier)

    assert bool(jnp.all(jnp.isfinite(rgb_bf16))) and bool(jnp.all(jnp.isfinite(a_bf16)))
    mse = float(jnp.mean((rgb_fp32 - rgb_bf16) ** 2))
    psnr = -10.0 * np.log10(max(mse, 1e-12))
    assert psnr > 44.0, f"BF16 AoS ({cfg_mode}) PSNR too low: {psnr:.2f} dB"
    assert abs(float(l_fp32) - float(l_bf16)) < 2e-3

    for idx_g, (gf, gb) in enumerate(zip(g_fp32, g_bf16, strict=True)):
        assert bool(jnp.all(jnp.isfinite(gb)))
        a = np.asarray(gf, dtype=np.float64).ravel()
        b = np.asarray(gb, dtype=np.float64).ravel()
        if np.linalg.norm(a) > 1e-6:
            cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            assert cos > 0.998, f"BF16 AoS ({cfg_mode}) grad[{idx_g}] cosine={cos:.6f}"


# ---------------------------------------------------------------------------
# Track 2B-3: Native Hardware NVFP4 SH3 QAT + End-to-End Trainer
# ---------------------------------------------------------------------------


def test_nvfp4_sh_qat_parity():
    means, _, _, _, sh0, shN, viewmat, _ = _make_synthetic_scene(n=257, seed=17)
    shN_q_ref = _fake_quant_shN_nvfp4_ste(shN, 3)

    rgb_ref = spherical_harmonics(3, means, viewmat, (sh0, shN_q_ref), clamp_rgb=True)
    rgb_qat = spherical_harmonics(3, means, viewmat, (sh0, shN), clamp_rgb=True, _shn_nvfp4=True)
    assert bool(jnp.all(jnp.isfinite(rgb_qat)))
    np.testing.assert_allclose(np.asarray(rgb_qat), np.asarray(rgb_ref), rtol=2e-2, atol=5e-3)

    # Verify non-zero STE gradient reaches shN
    g_shN = jax.grad(
        lambda cN: jnp.mean(
            spherical_harmonics(3, means, viewmat, (sh0, cN), clamp_rgb=True, _shn_nvfp4=True) ** 2
        )
    )(shN)
    assert bool(jnp.all(jnp.isfinite(g_shN)))
    assert float(jnp.max(jnp.abs(g_shN))) > 0.0


@pytest.mark.skipif(not _has_blackwell(), reason="Requires Blackwell GPU for pack_sh3 NVFP4")
def test_blackwell_pack_sh3_bf16_and_nvfp4_parity():
    """Directly test _pack_aos_3dgs_pallas with bf16_aos + bfloat16 shN + sh3_nvfp4."""
    from splatax.pallas.rasterize import _pack_aos_3dgs_pallas

    means, quats, scales, opacities, sh0, shN, viewmat, K = _make_synthetic_scene(n=256, seed=31)
    w, h = 64, 64
    radii, means2d, _depths, conics, _ = fully_fused_projection(
        means, None, quats, scales, viewmat, K, w, h
    )
    vis = (radii[0, :, 0] > 0) & (radii[0, :, 1] > 0)
    vis_ids = jnp.nonzero(vis, size=256, fill_value=0)[0].astype(jnp.int32)
    vis_cnt = jnp.sum(vis, dtype=jnp.int32).reshape(1)

    shN_bf16 = shN.astype(jnp.bfloat16)
    shN_nv_ref = _fake_quant_shN_nvfp4_ste(shN_bf16, 3)
    rgb_ref = spherical_harmonics(3, means, viewmat, (sh0, shN_nv_ref), clamp_rgb=True).reshape(
        256, 3
    )

    packed = _pack_aos_3dgs_pallas(
        means2d.reshape(-1),
        conics.reshape(-1),
        sh0.reshape(-1),
        opacities.reshape(-1),
        m_count=256,
        cdim=3,
        aos_stride=8,
        vis_order_1d=vis_ids,
        vis_count_1d=vis_cnt,
        gid_slot=7,
        sh3=(
            means.reshape(-1),
            viewmat.reshape(-1),
            shN_bf16.reshape(-1),
            jnp.array([3], jnp.int32),
        ),
        bf16_aos=True,
        sh3_nvfp4=True,
    )
    packed_u32 = jax.lax.bitcast_convert_type(packed, jnp.uint32).reshape(256, 8)
    n_v = int(vis_cnt[0])
    assert n_v > 0
    # Unpack bf16x2 RGB from words 4..5
    rg_u = packed_u32[:n_v, 4]
    b0_u = packed_u32[:n_v, 5]
    r_p = jax.lax.bitcast_convert_type(rg_u << 16, jnp.float32)
    g_p = jax.lax.bitcast_convert_type(rg_u & jnp.uint32(0xFFFF0000), jnp.float32)
    b_p = jax.lax.bitcast_convert_type(b0_u << 16, jnp.float32)
    rgb_p = jnp.stack([r_p, g_p, b_p], axis=-1)
    gids = vis_ids[:n_v]
    np.testing.assert_allclose(
        np.asarray(rgb_p),
        np.asarray(rgb_ref[gids]),
        rtol=3e-2,
        atol=1e-2,
    )


def test_trainer_lowprec_config_validation():
    pts = jnp.zeros((16, 3), dtype=jnp.float32)
    cols = jnp.full((16, 3), 0.5, dtype=jnp.float32)
    scene = create_splats_from_points(pts, cols, sh_degree=3)
    with pytest.raises(ValueError, match="shN_param_dtype"):
        Trainer(scene, TrainConfig(shN_param_dtype="float16"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="raster_aos_dtype"):
        Trainer(scene, TrainConfig(raster_aos_dtype="float16"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shN_quant"):
        Trainer(scene, TrainConfig(shN_quant="fp8"))  # type: ignore[arg-type]


def test_trainer_lowprec_e2e_and_nvfp4_export(tmp_path):
    rng = np.random.default_rng(42)
    pts = jnp.asarray(rng.uniform(-1.0, 1.0, size=(64, 3)), dtype=jnp.float32)
    cols = jnp.asarray(rng.uniform(0.1, 0.9, size=(64, 3)), dtype=jnp.float32)
    scene = create_splats_from_points(pts, cols, sh_degree=3)

    cfg = TrainConfig(
        max_steps=6,
        sh_degree=3,
        sh_degree_interval=1,
        shN_param_dtype="bfloat16",
        shN_moment_dtype="bfloat16_row",
        raster_aos_dtype="bfloat16",
        shN_quant="nvfp4",
        use_bucketing=True,
        bucket_min_size=128,
    )
    trainer = Trainer(scene, cfg)
    assert trainer.scene.splats["shN"].get_value().dtype == jnp.bfloat16

    viewmat = jnp.array(
        [[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 4.0], [0.0, 0.0, 0.0, 1.0]]],
        dtype=jnp.float32,
    )
    K = jnp.array([[[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    target = jnp.full((1, 64, 64, 3), 0.5, dtype=jnp.float32)

    losses = []
    for step in range(5):
        m = trainer.train_step(step, viewmat, K, target, sync_loss=True)
        losses.append(float(m["loss"]))
        assert np.isfinite(losses[-1])

    trainer.sync_bucket()
    assert trainer.scene.splats["shN"].get_value().dtype == jnp.bfloat16

    # Export PLY + convert to NVFP4 GaussianInferenceScene + render
    ply_path = tmp_path / "model.ply"
    data = trainer.export(ply_path)
    assert len(data) > 0 and ply_path.exists()

    inf_scene = GaussianInferenceScene.from_gaussian_scene(
        trainer.scene, id="nvfp4_trained", sh_compression="nvfp4"
    )
    ret_inf = render_scene(inf_scene, viewmat=viewmat[0], K=K[0], width=64, height=64)
    rgb = ret_inf.frame
    alpha = ret_inf.metadata["alpha"]
    assert rgb.shape == (1, 64, 64, 3) and bool(jnp.all(jnp.isfinite(rgb)))
    assert alpha.shape == (1, 64, 64, 1) and bool(jnp.all(jnp.isfinite(alpha)))

    s = trainer.scene.splats
    q_raw = s["quats"].get_value()
    q_unit = q_raw / jnp.maximum(jnp.linalg.norm(q_raw, axis=-1, keepdims=True), 1e-12)

    # Also test rasterization(..., _bf16_aos=True, _sh3_nvfp4=True) directly
    rc, ra, _ = rasterization(
        means=s["means"].get_value(),
        quats=q_unit,
        scales=jnp.exp(s["scales"].get_value()),
        opacities=jax.nn.sigmoid(s["opacities"].get_value()),
        colors=(s["sh0"].get_value(), s["shN"].get_value()),
        viewmats=viewmat,
        Ks=K,
        width=64,
        height=64,
        sh_degree=3,
        _bf16_aos=True,
        _sh3_nvfp4=True,
    )
    assert rc.shape == (1, 64, 64, 3) and bool(jnp.all(jnp.isfinite(rc)))
    assert ra.shape == (1, 64, 64, 1)
