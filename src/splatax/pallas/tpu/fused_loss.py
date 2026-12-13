# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Single-pass separable 11x11 Fused L1 + SSIM forward+backward kernel for Mosaic TPU.

Uses TPU v5e/v6e MXUs directly via constant banded 11-tap Toeplitz matrices ``G_v`` and ``G_h``
kept resident in VMEM across all image tiles (zero cross-lane ``roll`` storms, fast ~1s compile,
and zero intermediate HBM buffers):
- Core tile ``(96, 256)`` inside a ``(128, 512)`` ``(8, 128)``-aligned window (16-row vertical
  halo and 128-col horizontal halo >= 10-pixel two-stage SSIM receptive field).
- Stage 1 applies ``G_v @ X @ G_h`` to compute ``mu1, mu2, s1_sq, s2_sq, s12`` inside VMEM.
- Stage 2 applies ``G_v_core @ g @ G_h_core`` directly producing the ``(96, 256)`` core adjoint.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ._common import TPU_LANES, TPU_SUBLANES, ceil_div, pallas_tpu_call, pl, pltpu

_CORE_H: int = 96
_CORE_W: int = 256
_HALO_Y: int = 16  # >= 10, divisible by 8
_HALO_X: int = 128  # >= 10, divisible by 128
_WIN_H: int = _CORE_H + 2 * _HALO_Y  # 128
_WIN_W: int = _CORE_W + 2 * _HALO_X  # 512

_C1: float = 0.01 * 0.01
_C2: float = 0.03 * 0.03
_SSIM_W: float = 0.2
_L1_W: float = 0.8


@functools.lru_cache(maxsize=4)
def _toeplitz_blur_matrix(size: int, window_size: int = 11, sigma: float = 1.5) -> np.ndarray:
    """Return symmetric banded 1D Gaussian blur Toeplitz matrix ``[size, size]`` float32."""
    half = window_size // 2
    coords = np.arange(window_size, dtype=np.float64) - half
    w = np.exp(-(coords * coords) / (2.0 * sigma * sigma))
    w = w / np.sum(w)
    mat = np.zeros((size, size), dtype=np.float32)
    idx = np.arange(size)
    for k in range(-half, half + 1):
        wk = np.float32(w[k + half])
        if k >= 0:
            mat[idx[: size - k], idx[k:]] = wk
        else:
            mat[idx[-k:], idx[: size + k]] = wk
    return mat


def _blur_2d_mxu(x: Array, g_v: Array, g_h: Array) -> Array:
    """Separable 11x11 2D Gaussian blur ``G_v @ X @ G_h`` on TPU MXU in FP32 precision."""
    p = jax.lax.Precision.HIGHEST
    return jnp.dot(jnp.dot(g_v, x, precision=p), g_h, precision=p)


def fused_loss_and_grad_tpu(prediction: Array, target: Array) -> tuple[Array, Array]:
    """Compute fused ``0.8 * L1 + 0.2 * (1 - SSIM)`` scalar loss and ``[H, W, 3]`` gradient on TPU."""
    pred = jnp.asarray(prediction, dtype=jnp.float32)
    tgt_raw = jnp.asarray(target)
    tgt = (
        tgt_raw.astype(jnp.float32) * jnp.float32(1.0 / 255.0)
        if tgt_raw.dtype == jnp.uint8
        else tgt_raw.astype(jnp.float32)
    )
    h, w, c_dim = int(pred.shape[0]), int(pred.shape[1]), int(pred.shape[2])
    if c_dim != 3:
        raise ValueError(f"fused_loss_and_grad_tpu requires 3 channels, got {c_dim}")

    nty = ceil_div(h, _CORE_H)
    ntx = ceil_div(w, _CORE_W)
    h_grid = nty * _CORE_H
    w_grid = ntx * _CORE_W

    pred_chw = jnp.transpose(pred, (2, 0, 1))
    tgt_chw = jnp.transpose(tgt, (2, 0, 1))
    pad_spec = (
        (0, 0),
        (_HALO_Y, _HALO_Y + (h_grid - h)),
        (_HALO_X, _HALO_X + (w_grid - w)),
    )
    pred_pad = jnp.pad(pred_chw, pad_spec, constant_values=0.0)
    tgt_pad = jnp.pad(tgt_chw, pad_spec, constant_values=0.0)

    gv_np = _toeplitz_blur_matrix(_WIN_H)
    gh_np = _toeplitz_blur_matrix(_WIN_W)
    gv_arr = jnp.asarray(gv_np)
    gh_arr = jnp.asarray(gh_np)
    gv_core_arr = jnp.asarray(gv_np[_HALO_Y : _HALO_Y + _CORE_H, :])  # [96, 128]
    gh_core_arr = jnp.asarray(gh_np[:, _HALO_X : _HALO_X + _CORE_W])  # [512, 256]

    inv_n = float(1.0 / max(h * w * 3, 1))
    l1_scale = float(_L1_W * inv_n)
    ssim_grad_scale = float(-_SSIM_W * inv_n)

    def kernel(
        p_hbm,
        t_hbm,
        gv_ref,
        gh_ref,
        gvc_ref,
        ghc_ref,
        grad_out_hbm,
        loss_out_hbm,
        p_vmem,
        t_vmem,
        g_vmem,
        l_vmem,
        sem,
    ):
        ch = pl.program_id(0)
        ty = pl.program_id(1)
        tx = pl.program_id(2)

        y0 = ty * _CORE_H
        x0 = tx * _CORE_W

        cp_p = pltpu.make_async_copy(
            p_hbm.at[ch, pl.ds(y0, _WIN_H), pl.ds(x0, _WIN_W)], p_vmem, sem
        )
        cp_t = pltpu.make_async_copy(
            t_hbm.at[ch, pl.ds(y0, _WIN_H), pl.ds(x0, _WIN_W)], t_vmem, sem
        )
        cp_p.start()
        cp_t.start()
        cp_p.wait()
        cp_t.wait()

        p_w = p_vmem[...]  # [128, 512]
        t_w = t_vmem[...]  # [128, 512]
        gv = gv_ref[...]  # [128, 128]
        gh = gh_ref[...]  # [512, 512]
        gvc = gvc_ref[...]  # [96, 128]
        ghc = ghc_ref[...]  # [512, 256]

        gy = y0 + jnp.arange(_WIN_H, dtype=jnp.int32)[:, None] - _HALO_Y
        gx = x0 + jnp.arange(_WIN_W, dtype=jnp.int32)[None, :] - _HALO_X
        in_img = (gy >= 0) & (gy < h) & (gx >= 0) & (gx < w)

        # Stage 1: Separable 11x11 Gaussian moments over the window via TPU MXUs.
        mu1 = _blur_2d_mxu(p_w, gv, gh)
        mu2 = _blur_2d_mxu(t_w, gv, gh)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2
        s1_sq = _blur_2d_mxu(p_w * p_w, gv, gh) - mu1_sq
        s2_sq = _blur_2d_mxu(t_w * t_w, gv, gh) - mu2_sq
        s12 = _blur_2d_mxu(p_w * t_w, gv, gh) - mu1_mu2

        a_num = 2.0 * mu1_mu2 + _C1
        b_num = 2.0 * s12 + _C2
        d1 = mu1_sq + mu2_sq + _C1
        d2 = s1_sq + s2_sq + _C2
        inv_d1d2 = 1.0 / (d1 * d2)
        ssim_map = (a_num * b_num) * inv_d1d2

        # Exact SSIM sensitivities masked strictly to valid image pixels [0, H) x [0, W).
        d_ssim_dmu1 = (2.0 * mu2 * b_num - 2.0 * mu1 * ssim_map * d2) * inv_d1d2
        d_ssim_ds1 = -ssim_map / d2
        d_ssim_ds12 = (2.0 * a_num) * inv_d1d2

        g_mu1 = jnp.where(
            in_img,
            ssim_grad_scale * (d_ssim_dmu1 - 2.0 * mu1 * d_ssim_ds1 - mu2 * d_ssim_ds12),
            0.0,
        )
        g_p2 = jnp.where(in_img, ssim_grad_scale * d_ssim_ds1, 0.0)
        g_pt = jnp.where(in_img, ssim_grad_scale * d_ssim_ds12, 0.0)

        # Stage 2: Adjoint separable 11x11 Gaussian filter directly onto the [96, 256] core.
        adj_mu1 = _blur_2d_mxu(g_mu1, gvc, ghc)
        adj_p2 = _blur_2d_mxu(g_p2, gvc, ghc)
        adj_pt = _blur_2d_mxu(g_pt, gvc, ghc)

        p_c = p_w[_HALO_Y : _HALO_Y + _CORE_H, _HALO_X : _HALO_X + _CORE_W]
        t_c = t_w[_HALO_Y : _HALO_Y + _CORE_H, _HALO_X : _HALO_X + _CORE_W]
        ssim_c = ssim_map[_HALO_Y : _HALO_Y + _CORE_H, _HALO_X : _HALO_X + _CORE_W]
        in_core = in_img[_HALO_Y : _HALO_Y + _CORE_H, _HALO_X : _HALO_X + _CORE_W]

        diff = p_c - t_c
        g_ssim_c = adj_mu1 + 2.0 * p_c * adj_p2 + t_c * adj_pt
        g_l1_c = l1_scale * jnp.sign(diff)
        g_vmem[...] = jnp.where(in_core, g_ssim_c + g_l1_c, 0.0)

        pix_loss = jnp.where(
            in_core,
            _L1_W * jnp.abs(diff) + _SSIM_W * (1.0 - ssim_c),
            0.0,
        )
        tile_loss_sum = jnp.sum(pix_loss) * jnp.float32(inv_n)
        l_vmem[...] = jnp.broadcast_to(tile_loss_sum, (TPU_SUBLANES, TPU_LANES))

        cp_g = pltpu.make_async_copy(
            g_vmem, grad_out_hbm.at[ch, pl.ds(y0, _CORE_H), pl.ds(x0, _CORE_W)], sem
        )
        tile_id = (ch * nty + ty) * ntx + tx
        cp_l = pltpu.make_async_copy(l_vmem, loss_out_hbm.at[tile_id], sem)
        cp_g.start()
        cp_l.start()
        cp_g.wait()
        cp_l.wait()

    n_tiles = 3 * nty * ntx
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        grid=(3, nty, ntx),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec((_WIN_H, _WIN_H), lambda _c, _y, _x: (0, 0)),
            pl.BlockSpec((_WIN_W, _WIN_W), lambda _c, _y, _x: (0, 0)),
            pl.BlockSpec((_CORE_H, _WIN_H), lambda _c, _y, _x: (0, 0)),
            pl.BlockSpec((_WIN_W, _CORE_W), lambda _c, _y, _x: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        scratch_shapes=[
            pltpu.VMEM((_WIN_H, _WIN_W), jnp.float32),
            pltpu.VMEM((_WIN_H, _WIN_W), jnp.float32),
            pltpu.VMEM((_CORE_H, _CORE_W), jnp.float32),
            pltpu.VMEM((TPU_SUBLANES, TPU_LANES), jnp.float32),
            pltpu.SemaphoreType.DMA,
        ],
    )
    grad_chw_pad, loss_tiles = pallas_tpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((3, h_grid, w_grid), jnp.float32),
            jax.ShapeDtypeStruct((n_tiles, TPU_SUBLANES, TPU_LANES), jnp.float32),
        ),
        grid_spec=grid_spec,
        dimension_semantics=("parallel", "parallel", "parallel"),
        name="splatax_fused_l1_ssim_tpu",
    )(pred_pad, tgt_pad, gv_arr, gh_arr, gv_core_arr, gh_core_arr)

    loss = jnp.sum(loss_tiles[:, 0, 0])
    grad_hwc = jnp.transpose(grad_chw_pad[:, :h, :w], (1, 2, 0))
    return loss, grad_hwc


__all__ = ["fused_loss_and_grad_tpu"]
