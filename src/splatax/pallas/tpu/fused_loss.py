# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Single-pass separable 11x11 Fused L1 + SSIM forward+backward kernel for Mosaic TPU.

Uses TPU v5e/v6e MXUs directly via constant banded 11-tap Toeplitz matrices ``G_v`` and ``G_h``
kept resident in VMEM across all image tiles (zero cross-lane ``roll`` storms, fast compile,
and zero intermediate HBM buffers):
- On TPU hardware, streams tiles through a single-program double-buffered HBM pipeline with
  core tile ``(224, 256)`` inside a ``(256, 512)`` window (exact TPU v6e 256x256 MXU height,
  halving vertical halo overhead from 25% to 12.5% and hiding HBM DMA behind MXU compute).
- In CPU interpret mode, uses smaller ``(96, 256)`` tiles inside ``(128, 512)`` for fast emulation.
- Stage 1 applies ``G_v @ X @ G_h`` to compute ``mu1, mu2, s1_sq, s2_sq, s12`` inside VMEM.
- Stage 2 applies ``G_v_core @ g @ G_h_core`` directly producing the core adjoint.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ._common import (
    TPU_LANES,
    TPU_SUBLANES,
    ceil_div,
    pallas_tpu_call,
    pl,
    pltpu,
    use_tpu_bf16,
    use_tpu_interpret,
)

_HALO_Y: int = 16  # >= 10, divisible by 8
_HALO_X: int = 128  # >= 10, divisible by 128
_CORE_W: int = 256
_WIN_W: int = _CORE_W + 2 * _HALO_X  # 512

_C1: float = 0.01 * 0.01
_C2: float = 0.03 * 0.03
_SSIM_W: float = 0.2
_L1_W: float = 0.8


@functools.lru_cache(maxsize=8)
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


def _blur_2d_mxu(x: Array, g_v: Array, g_h: Array, *, use_bf16: bool = False) -> Array:
    """Separable 11x11 2D Gaussian blur ``G_v @ X @ G_h`` on TPU MXU.

    Uses ``Precision.HIGHEST`` (6-pass FP32) by default and ``Precision.HIGH`` (3-pass BF16,
    ~1.61x faster with ~5e-6 accuracy) when ``use_bf16=True``; 1-pass BF16 is avoided because
    its 7-bit mantissa (~4e-3 ULP) cancels against SSIM's ``C2 = 9e-4`` on smooth image regions.
    """
    p = jax.lax.Precision.HIGH if use_bf16 else jax.lax.Precision.HIGHEST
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

    # Exact TPU v6e 256x256 MXU height on hardware; compact 128 height in CPU interpret mode.
    core_h = 96 if use_tpu_interpret() else 224
    win_h = core_h + 2 * _HALO_Y  # 128 or 256
    core_w = _CORE_W
    win_w = _WIN_W

    nty = ceil_div(h, core_h)
    ntx = ceil_div(w, core_w)
    h_grid = nty * core_h
    w_grid = ntx * core_w
    n_tiles = 3 * nty * ntx  # Always >= 3 since c_dim == 3 and nty, ntx >= 1.

    pred_chw = jnp.transpose(pred, (2, 0, 1))
    tgt_chw = jnp.transpose(tgt, (2, 0, 1))
    pad_spec = (
        (0, 0),
        (_HALO_Y, _HALO_Y + (h_grid - h)),
        (_HALO_X, _HALO_X + (w_grid - w)),
    )
    pred_pad = jnp.pad(pred_chw, pad_spec, constant_values=0.0)
    tgt_pad = jnp.pad(tgt_chw, pad_spec, constant_values=0.0)

    use_bf16 = use_tpu_bf16()
    gv_np = _toeplitz_blur_matrix(win_h)
    gh_np = _toeplitz_blur_matrix(win_w)
    gv_arr = jnp.asarray(gv_np, dtype=jnp.float32)
    gh_arr = jnp.asarray(gh_np, dtype=jnp.float32)
    gv_core_arr = jnp.asarray(gv_np[_HALO_Y : _HALO_Y + core_h, :], dtype=jnp.float32)
    gh_core_arr = jnp.asarray(gh_np[:, _HALO_X : _HALO_X + core_w], dtype=jnp.float32)

    inv_n = float(1.0 / max(h * w * 3, 1))
    l1_scale = float(_L1_W * inv_n)
    ssim_grad_scale = float(-_SSIM_W * inv_n)
    nt_per_ch = nty * ntx

    def kernel(
        p_hbm,
        t_hbm,
        gv_ref,
        gh_ref,
        gvc_ref,
        ghc_ref,
        grad_out_hbm,
        loss_out_hbm,
        p_vm,
        t_vm,
        g_vm,
        l_vm,
        sems,
    ):
        gv = gv_ref[...]
        gh = gh_ref[...]
        gvc = gvc_ref[...]
        ghc = ghc_ref[...]
        row_ar = jnp.arange(win_h, dtype=jnp.int32)[:, None] - _HALO_Y
        col_ar = jnp.arange(win_w, dtype=jnp.int32)[None, :] - _HALO_X

        def _decode_idx(idx):
            ch = idx // jnp.int32(nt_per_ch)
            rem = idx - ch * jnp.int32(nt_per_ch)
            ty = rem // jnp.int32(ntx)
            tx = rem - ty * jnp.int32(ntx)
            return ch, ty * jnp.int32(core_h), tx * jnp.int32(core_w)

        def _start_read(idx, slot):
            ch, y0, x0 = _decode_idx(idx)
            sem = sems.at[slot]
            pltpu.make_async_copy(
                p_hbm.at[ch, pl.ds(y0, win_h), pl.ds(x0, win_w)], p_vm.at[slot], sem
            ).start()
            pltpu.make_async_copy(
                t_hbm.at[ch, pl.ds(y0, win_h), pl.ds(x0, win_w)], t_vm.at[slot], sem
            ).start()

        def _wait_read(idx, slot):
            ch, y0, x0 = _decode_idx(idx)
            sem = sems.at[slot]
            pltpu.make_async_copy(
                p_hbm.at[ch, pl.ds(y0, win_h), pl.ds(x0, win_w)], p_vm.at[slot], sem
            ).wait()
            pltpu.make_async_copy(
                t_hbm.at[ch, pl.ds(y0, win_h), pl.ds(x0, win_w)], t_vm.at[slot], sem
            ).wait()

        def _start_write(idx, slot):
            ch, y0, x0 = _decode_idx(idx)
            pltpu.make_async_copy(
                g_vm.at[slot],
                grad_out_hbm.at[ch, pl.ds(y0, core_h), pl.ds(x0, core_w)],
                sems.at[jnp.int32(2) + slot],
            ).start()

        def _wait_write(idx, slot):
            ch, y0, x0 = _decode_idx(idx)
            pltpu.make_async_copy(
                g_vm.at[slot],
                grad_out_hbm.at[ch, pl.ds(y0, core_h), pl.ds(x0, core_w)],
                sems.at[jnp.int32(2) + slot],
            ).wait()

        _start_read(jnp.int32(0), jnp.int32(0))

        def _tile_step(idx, loss_acc):
            slot = idx & jnp.int32(1)
            nxt = jnp.int32(1) - slot
            _wait_read(idx, slot)
            jax.lax.cond(
                (idx + jnp.int32(1)) < jnp.int32(n_tiles),
                lambda: _start_read(idx + jnp.int32(1), nxt),
                lambda: None,
            )
            jax.lax.cond(
                idx >= jnp.int32(2),
                lambda: _wait_write(idx - jnp.int32(2), slot),
                lambda: None,
            )

            _, y0, x0 = _decode_idx(idx)
            p_w = p_vm.at[slot][...]
            t_w = t_vm.at[slot][...]

            gy = y0 + row_ar
            gx = x0 + col_ar
            in_img = (gy >= 0) & (gy < h) & (gx >= 0) & (gx < w)

            # Stage 1: Separable 11x11 Gaussian moments over the window via TPU MXUs.
            mu1 = _blur_2d_mxu(p_w, gv, gh, use_bf16=use_bf16)
            mu2 = _blur_2d_mxu(t_w, gv, gh, use_bf16=use_bf16)
            mu1_sq = mu1 * mu1
            mu2_sq = mu2 * mu2
            mu1_mu2 = mu1 * mu2
            s1_sq = _blur_2d_mxu(p_w * p_w, gv, gh, use_bf16=use_bf16) - mu1_sq
            s2_sq = _blur_2d_mxu(t_w * t_w, gv, gh, use_bf16=use_bf16) - mu2_sq
            s12 = _blur_2d_mxu(p_w * t_w, gv, gh, use_bf16=use_bf16) - mu1_mu2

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

            # Stage 2: Adjoint separable 11x11 Gaussian filter directly onto the core tile.
            adj_mu1 = _blur_2d_mxu(g_mu1, gvc, ghc, use_bf16=use_bf16)
            adj_p2 = _blur_2d_mxu(g_p2, gvc, ghc, use_bf16=use_bf16)
            adj_pt = _blur_2d_mxu(g_pt, gvc, ghc, use_bf16=use_bf16)

            p_c = p_w[_HALO_Y : _HALO_Y + core_h, _HALO_X : _HALO_X + core_w]
            t_c = t_w[_HALO_Y : _HALO_Y + core_h, _HALO_X : _HALO_X + core_w]
            ssim_c = ssim_map[_HALO_Y : _HALO_Y + core_h, _HALO_X : _HALO_X + core_w]
            in_core = in_img[_HALO_Y : _HALO_Y + core_h, _HALO_X : _HALO_X + core_w]

            diff = p_c - t_c
            g_ssim_c = adj_mu1 + 2.0 * p_c * adj_p2 + t_c * adj_pt
            g_l1_c = l1_scale * jnp.sign(diff)
            g_vm.at[slot][...] = jnp.where(in_core, g_ssim_c + g_l1_c, 0.0)
            _start_write(idx, slot)

            pix_loss = jnp.where(
                in_core,
                _L1_W * jnp.abs(diff) + _SSIM_W * (1.0 - ssim_c),
                0.0,
            )
            return loss_acc + jnp.sum(pix_loss) * jnp.float32(inv_n)

        total_loss = jax.lax.fori_loop(0, n_tiles, _tile_step, jnp.float32(0.0))

        last_idx = jnp.int32(n_tiles - 1)
        prev_idx = jnp.int32(n_tiles - 2)
        _wait_write(last_idx, last_idx & jnp.int32(1))
        _wait_write(prev_idx, prev_idx & jnp.int32(1))

        l_vm[...] = jnp.broadcast_to(total_loss, (TPU_SUBLANES, TPU_LANES))
        cp_l = pltpu.make_async_copy(l_vm, loss_out_hbm.at[0], sems.at[0])
        cp_l.start()
        cp_l.wait()

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        grid=(1,),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec((win_h, win_h), lambda _i: (0, 0)),
            pl.BlockSpec((win_w, win_w), lambda _i: (0, 0)),
            pl.BlockSpec((core_h, win_h), lambda _i: (0, 0)),
            pl.BlockSpec((win_w, core_w), lambda _i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        scratch_shapes=[
            pltpu.VMEM((2, win_h, win_w), jnp.float32),
            pltpu.VMEM((2, win_h, win_w), jnp.float32),
            pltpu.VMEM((2, core_h, core_w), jnp.float32),
            pltpu.VMEM((TPU_SUBLANES, TPU_LANES), jnp.float32),
            pltpu.SemaphoreType.DMA((4,)),
        ],
    )
    grad_chw_pad, loss_buf = pallas_tpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((3, h_grid, w_grid), jnp.float32),
            jax.ShapeDtypeStruct((1, TPU_SUBLANES, TPU_LANES), jnp.float32),
        ),
        grid_spec=grid_spec,
        dimension_semantics=("arbitrary",),
        name="splatax_fused_l1_ssim_tpu",
    )(pred_pad, tgt_pad, gv_arr, gh_arr, gv_core_arr, gh_core_arr)

    loss = loss_buf[0, 0, 0]
    grad_hwc = jnp.transpose(grad_chw_pad[:, :h, :w], (1, 2, 0))
    return loss, grad_hwc


__all__ = ["fused_loss_and_grad_tpu"]
