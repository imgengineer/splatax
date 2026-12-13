# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Loss functions, reductions, and schedulers matching gsplat.losses."""

from __future__ import annotations

import functools
import os
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ._ops import _use_cute, _use_pallas, _use_pallas_tpu
from .pallas._vma import vary_outputs, vma_bwd, vma_fwd

#: Flag read from the environment at import time, ``True`` when ``GSPLAT_ENFORCE_CONTRACTS`` is
#: ``"1"`` or ``PYTHONOPTIMIZE`` is ``"0"``. It is kept for compatibility with the gsplat 1.6.0
#: API; splatax itself does not read it.
ENFORCE_CONTRACTS: bool = (
    os.environ.get("GSPLAT_ENFORCE_CONTRACTS") == "1" or os.environ.get("PYTHONOPTIMIZE") == "0"
)


def l1_loss(pred: Array, target: Array) -> Array:
    """Unreduced L1 loss ``|pred - target|``."""
    return jnp.abs(jnp.asarray(pred) - jnp.asarray(target))


def mse_loss(pred: Array, target: Array) -> Array:
    """Unreduced MSE loss (pred - target)^2."""
    diff = jnp.asarray(pred) - jnp.asarray(target)
    return diff * diff


def huber_loss(pred: Array, target: Array, delta: float = 1.0) -> Array:
    """Unreduced Huber loss."""
    diff = jnp.abs(jnp.asarray(pred) - jnp.asarray(target))
    return jnp.where(diff < delta, 0.5 * diff * diff, delta * (diff - 0.5 * delta))


def smooth_l1_loss(pred: Array, target: Array, beta: float = 1.0) -> Array:
    """Unreduced Smooth L1 loss."""
    diff = jnp.abs(jnp.asarray(pred) - jnp.asarray(target))
    if beta == 0.0:
        return diff
    return jnp.where(diff < beta, 0.5 * diff * diff / beta, diff - 0.5 * beta)


def bce_loss(pred: Array, target: Array) -> Array:
    """Unreduced binary cross entropy for probabilities in [0, 1]."""
    p = jnp.clip(jnp.asarray(pred), 1e-7, 1.0 - 1e-7)
    t = jnp.asarray(target, dtype=p.dtype)
    return -(t * jnp.log(p) + (1.0 - t) * jnp.log(1.0 - p))


def bce_with_logits_loss(pred: Array, target: Array) -> Array:
    """Numerically stable unreduced binary cross entropy with logits."""
    x = jnp.asarray(pred)
    t = jnp.asarray(target, dtype=x.dtype)
    return jnp.maximum(x, 0.0) - x * t + jnp.log1p(jnp.exp(-jnp.abs(x)))


def cross_entropy_loss(pred: Array, target: Array) -> Array:
    """Per-sample cross entropy loss (logits [N, C], class indices [N] or probs [N, C])."""
    logits = jnp.asarray(pred)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    tgt = jnp.asarray(target)
    if tgt.ndim == logits.ndim - 1:
        idx = tgt.astype(jnp.int32)
        return -jnp.take_along_axis(log_probs, idx[..., None], axis=-1)[..., 0]
    return -jnp.sum(tgt.astype(logits.dtype) * log_probs, axis=-1)


def bce_clipped(input: Array, target: Array, eps: float = 0.001) -> Array:
    """Unreduced BCE in float32 with input clipped to [eps, 1 - eps]."""
    p = jnp.clip(jnp.asarray(input, dtype=jnp.float32), eps, 1.0 - eps)
    t = jnp.asarray(target, dtype=jnp.float32)
    return -(t * jnp.log(p) + (1.0 - t) * jnp.log(1.0 - p))


def create_ssim_window(window_size: int, channel: int, device=None) -> Array:
    """Create 2D Gaussian SSIM window of shape [channel, 1, window_size, window_size]."""
    del device
    coords = jnp.arange(window_size, dtype=jnp.float32) - (window_size // 2)
    gauss = jnp.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
    gauss = gauss / jnp.sum(gauss)
    kernel_2d = gauss[:, None] * gauss[None, :]
    return jnp.broadcast_to(kernel_2d[None, None, :, :], (channel, 1, window_size, window_size))


def torch_ssim_loss(
    img1: Array,
    img2: Array,
    window: Array,
    window_size: int = 11,
    channel: int = 3,
) -> Array:
    """Compute unreduced SSIM similarity map [B, C, H, W] (matching gsplat.losses.torch_ssim_loss).

    Note: returns SSIM similarity in [-1, 1] (NOT 1 - SSIM), matching gsplat.
    """
    x1 = jnp.asarray(img1)
    x2 = jnp.asarray(img2, dtype=x1.dtype)
    w = jnp.asarray(window, dtype=x1.dtype)
    pad = window_size // 2

    def _conv(x: Array) -> Array:
        return jax.lax.conv_general_dilated(
            x,
            w,
            window_strides=(1, 1),
            padding=((pad, pad), (pad, pad)),
            dimension_numbers=("NCHW", "OIHW", "NCHW"),
            feature_group_count=channel,
            precision=jax.lax.Precision.HIGHEST,
        )

    mu1 = _conv(x1)
    mu2 = _conv(x2)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = _conv(x1 * x1) - mu1_sq
    sigma2_sq = _conv(x2 * x2) - mu2_sq
    sigma12 = _conv(x1 * x2) - mu1_mu2
    c1 = 0.01 * 0.01
    c2 = 0.03 * 0.03
    return ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )


@functools.lru_cache(maxsize=32)
def _cached_ssim_window(window_size: int, channel: int) -> np.ndarray:
    coords = np.arange(window_size, dtype=np.float32) - (window_size // 2)
    gauss = np.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
    gauss = gauss / np.sum(gauss)
    kernel_2d = gauss[:, None] * gauss[None, :]
    return np.broadcast_to(
        kernel_2d[None, None, :, :], (channel, 1, window_size, window_size)
    ).copy()


def ssim_loss(img1: Array, img2: Array, window_size: int = 11) -> Array:
    """Scalar structural dissimilarity loss 1 - mean(SSIM) on NCHW [B, C, H, W] images.

    For GPU-fused 11x11 L1+SSIM on HWC images, use :func:`fused_l1_ssim_loss`.
    """
    x1 = jnp.asarray(img1)
    x2 = jnp.asarray(img2, dtype=x1.dtype)
    if x1.ndim == 3:
        x1 = x1[None]
        x2 = x2[None]
    channel = int(x1.shape[1])
    window = _cached_ssim_window(window_size, channel)
    return 1.0 - jnp.mean(torch_ssim_loss(x1, x2, window, window_size=window_size, channel=channel))


@jax.custom_vjp
@vary_outputs
def _fused_l1_ssim_cute_op(p: Array, t: Array) -> Array:
    from .kernels.fused_loss import fused_loss_and_grad

    loss, _ = fused_loss_and_grad(p, t)
    return loss


def _fused_l1_ssim_cute_fwd(p: Array, t: Array) -> tuple[Array, Array]:
    from .kernels.fused_loss import fused_loss_and_grad

    loss, grad = fused_loss_and_grad(p, t)
    return loss, grad


def _fused_l1_ssim_cute_bwd(grad: Array, g: Array) -> tuple[Array, None]:
    return g * grad, None


_fused_l1_ssim_cute_op.defvjp(vma_fwd(_fused_l1_ssim_cute_fwd), vma_bwd(_fused_l1_ssim_cute_bwd))


@jax.custom_vjp
@vary_outputs
def _fused_l1_ssim_pallas_op(p: Array, t: Array) -> Array:
    from .pallas.fused_loss import fused_loss_and_grad_pallas

    loss, _ = fused_loss_and_grad_pallas(p, t)
    return loss


def _fused_l1_ssim_pallas_fwd(p: Array, t: Array) -> tuple[Array, Array]:
    from .pallas.fused_loss import fused_loss_and_grad_pallas

    loss, grad = fused_loss_and_grad_pallas(p, t)
    return loss, grad


def _fused_l1_ssim_pallas_bwd(grad: Array, g: Array) -> tuple[Array, None]:
    return g * grad, None


_fused_l1_ssim_pallas_op.defvjp(
    vma_fwd(_fused_l1_ssim_pallas_fwd), vma_bwd(_fused_l1_ssim_pallas_bwd)
)


@jax.custom_vjp
@vary_outputs
def _fused_l1_ssim_pallas_tpu_op(p: Array, t: Array) -> Array:
    from .pallas.tpu.fused_loss import fused_loss_and_grad_tpu

    loss, _ = fused_loss_and_grad_tpu(p, t)
    return loss


def _fused_l1_ssim_pallas_tpu_fwd(p: Array, t: Array) -> tuple[Array, Array]:
    from .pallas.tpu.fused_loss import fused_loss_and_grad_tpu

    loss, grad = fused_loss_and_grad_tpu(p, t)
    return loss, grad


def _fused_l1_ssim_pallas_tpu_bwd(grad: Array, g: Array) -> tuple[Array, None]:
    return g * grad, None


_fused_l1_ssim_pallas_tpu_op.defvjp(
    vma_fwd(_fused_l1_ssim_pallas_tpu_fwd), vma_bwd(_fused_l1_ssim_pallas_tpu_bwd)
)


def fused_l1_ssim_loss(pred_hwc: Array, target_hwc: Array, ssim_lambda: float = 0.2) -> Array:
    """Fast (1 - ssim_lambda) * L1 + ssim_lambda * (1 - SSIM) on HWC [H, W, 3] or [B, H, W, 3].

    Uses Pallas Mosaic GPU on Hopper/Blackwell (sm_90+), Pallas Mosaic TPU on TPU, CuTe DSL on
    pre-Hopper GPUs, or pure JAX.
    """
    pred = jnp.asarray(pred_hwc, dtype=jnp.float32)
    target = jnp.asarray(target_hwc)
    if pred.ndim == 4:
        losses = [
            fused_l1_ssim_loss(pred[i], target[i], ssim_lambda=ssim_lambda)
            for i in range(pred.shape[0])
        ]
        return jnp.mean(jnp.stack(losses))
    if abs(ssim_lambda - 0.2) < 1e-7 and pred.ndim == 3 and pred.shape[-1] == 3:
        if _use_pallas(pred.dtype):
            return _fused_l1_ssim_pallas_op(pred, target)
        if _use_pallas_tpu(pred.dtype):
            return _fused_l1_ssim_pallas_tpu_op(pred, target)
        if _use_cute(pred.dtype):
            return _fused_l1_ssim_cute_op(pred, target)

    t_f = (
        target.astype(jnp.float32) / 255.0
        if target.dtype == jnp.uint8
        else target.astype(jnp.float32)
    )
    l1 = jnp.mean(jnp.abs(pred - t_f))
    pred_nchw = jnp.moveaxis(pred, -1, 0)[None]
    tgt_nchw = jnp.moveaxis(t_f, -1, 0)[None]
    return (1.0 - ssim_lambda) * l1 + ssim_lambda * ssim_loss(pred_nchw, tgt_nchw)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
def _mask_tile_gradients_unbiased(
    renders: Array,
    keep_ratio: Array,
    seed_i32: Array,
    tile_size: int = 16,
    uniform_mix: float = 0.25,
    reweight: bool = True,
) -> Array:
    """Identity in forward pass; Neyman importance tile gradient masking in backward."""
    del keep_ratio, seed_i32, tile_size, uniform_mix, reweight
    return renders


def _mask_tile_grad_fwd(
    renders: Array,
    keep_ratio: Array,
    seed_i32: Array,
    tile_size: int,
    uniform_mix: float,
    reweight: bool,
) -> tuple[Array, tuple[Array, Array]]:
    del tile_size, uniform_mix, reweight
    return renders, (keep_ratio, seed_i32)


def _mask_tile_grad_bwd(
    tile_size: int,
    uniform_mix: float,
    reweight: bool,
    res: tuple[Array, Array],
    g: Array,
) -> tuple[Array, None, None]:
    keep_ratio, seed_i32 = res
    squeeze = g.ndim == 3
    g4 = g[None] if squeeze else g
    c_dim, h_px, w_px, ch = g4.shape
    pad_h = (-h_px) % tile_size
    pad_w = (-w_px) % tile_size
    g_pad = (
        jnp.pad(g4, ((0, 0), (0, pad_h), (0, pad_w), (0, 0))) if (pad_h > 0 or pad_w > 0) else g4
    )
    th = (h_px + pad_h) // tile_size
    tw = (w_px + pad_w) // tile_size
    e2 = jnp.sum(
        g_pad.reshape(c_dim, th, tile_size, tw, tile_size, ch) ** 2,
        axis=(2, 4, 5),
    )
    nz = e2 > jnp.float32(0.0)
    e = jnp.sqrt(jnp.where(nz, e2, jnp.float32(0.0)))
    mean_e = jnp.maximum(jnp.mean(e, axis=(1, 2), keepdims=True), jnp.float32(1e-24))
    raw = jnp.float32(1.0 - uniform_mix) * (e / mean_e) + jnp.float32(uniform_mix)
    kr_raw = jnp.asarray(keep_ratio, dtype=jnp.float32)
    kr = jnp.clip(kr_raw, jnp.float32(0.05), jnp.float32(1.0))
    p_min = jnp.float32(uniform_mix) * kr
    scale = kr
    p = jnp.clip(scale * raw, p_min, jnp.float32(1.0))
    for _ in range(3):
        scale = scale * (
            kr / jnp.maximum(jnp.mean(p, axis=(1, 2), keepdims=True), jnp.float32(1e-6))
        )
        p = jnp.clip(scale * raw, p_min, jnp.float32(1.0))
    idx = jnp.arange(c_dim * th * tw, dtype=jnp.uint32)
    h = idx ^ (jnp.asarray(seed_i32, dtype=jnp.uint32) * jnp.uint32(0x9E3779B9))
    h = (h ^ (h >> jnp.uint32(16))) * jnp.uint32(0x85EBCA6B)
    h = (h ^ (h >> jnp.uint32(13))) * jnp.uint32(0xC2B2AE35)
    h = h ^ (h >> jnp.uint32(16))
    u = ((h >> jnp.uint32(8)).astype(jnp.float32) * jnp.float32(1.0 / 16777216.0)).reshape(
        c_dim, th, tw
    )
    kept_val = (jnp.float32(1.0) / p) if reweight else jnp.float32(1.0)
    w = jnp.where((u < p) & nz, kept_val, jnp.float32(0.0))
    w_px_mask = jnp.repeat(jnp.repeat(w, tile_size, axis=1), tile_size, axis=2)[:, :h_px, :w_px]
    g_masked = g4 * w_px_mask[..., None]
    out_g = jnp.where(kr_raw >= jnp.float32(0.9999), g4, g_masked)
    return (out_g[0] if squeeze else out_g), None, None


_mask_tile_gradients_unbiased.defvjp(_mask_tile_grad_fwd, _mask_tile_grad_bwd)


def depth_l1_loss(pred_depth: Array, gt_depth: Array, scene_scale: float = 1.0) -> Array:
    """Inverse-depth L1 loss scaled by scene_scale."""
    p = jnp.asarray(pred_depth)
    g = jnp.asarray(gt_depth, dtype=p.dtype)
    disp_p = jnp.where(p > 0.0, 1.0 / jnp.where(p > 0.0, p, 1.0), 0.0)
    disp_g = jnp.where(g > 0.0, 1.0 / jnp.where(g > 0.0, g, 1.0), 0.0)
    return jnp.mean(jnp.abs(disp_p - disp_g)) * scene_scale


def masked_l1(pred: Array, gt: Array, mask: Array) -> Array:
    """Mean L1 over nonzero mask entries (returns 0 with grad path if mask empty)."""
    p = jnp.asarray(pred)
    g = jnp.asarray(gt, dtype=p.dtype)
    if p.shape != g.shape:
        raise ValueError(f"pred and gt shapes must match, got {p.shape} vs {g.shape}")
    bool_mask = jnp.broadcast_to(jnp.asarray(mask) != 0, p.shape)
    count = jnp.sum(bool_mask)
    diff = jnp.where(bool_mask, jnp.abs(p - g), 0.0)
    return jnp.where(count > 0, jnp.sum(diff) / jnp.maximum(count, 1), jnp.sum(p) * 0.0)


def masked_ssim(pred: Array, gt: Array, mask: Array) -> Array:
    """SSIM loss on NCHW [B, C, H, W] or CHW [C, H, W] masked images (pred * mask, gt * mask)."""
    p = jnp.asarray(pred)
    g = jnp.asarray(gt, dtype=p.dtype)
    if p.shape != g.shape:
        raise ValueError(f"pred and gt shapes must match, got {p.shape} vs {g.shape}")
    m = jnp.asarray(mask, dtype=p.dtype)
    return ssim_loss(p * m, g * m)


def binocular_disparity_l1(
    pred_depth: Array,
    gt_depth: Array,
    mask: Array | None = None,
    eps: float = 1e-7,
) -> Array:
    """Masked L1 on reciprocal depth where both ``|pred| > eps`` and ``|gt| > eps``."""
    p = jnp.asarray(pred_depth)
    g = jnp.asarray(gt_depth, dtype=p.dtype)
    if p.shape != g.shape:
        raise ValueError(f"pred_depth and gt_depth shapes must match, got {p.shape} vs {g.shape}")
    pair_valid = (jnp.abs(p) > eps) & (jnp.abs(g) > eps)
    safe_p = jnp.where(jnp.abs(p) > eps, p, 1.0)
    safe_g = jnp.where(jnp.abs(g) > eps, g, 1.0)
    pair_mask = pair_valid if mask is None else (pair_valid & (jnp.asarray(mask) != 0))
    return masked_l1(1.0 / safe_p, 1.0 / safe_g, pair_mask)


def pearson_depth_loss(
    pred_depth: Array,
    gt_depth: Array,
    mask: Array | None = None,
) -> Array:
    """1 - Pearson correlation between pred_depth and gt_depth over masked entries."""
    p = jnp.asarray(pred_depth).reshape(-1)
    g = jnp.asarray(gt_depth, dtype=p.dtype).reshape(-1)
    if pred_depth.shape != gt_depth.shape:
        raise ValueError(
            f"pred_depth and gt_depth shapes must match, got {pred_depth.shape} vs {gt_depth.shape}"
        )
    if mask is not None:
        m = (jnp.asarray(mask).reshape(-1) != 0).astype(p.dtype)
    else:
        m = jnp.ones_like(p)
    cnt = jnp.sum(m)
    safe_cnt = jnp.maximum(cnt, 1.0)
    mean_p = jnp.sum(p * m) / safe_cnt
    mean_g = jnp.sum(g * m) / safe_cnt
    cp = (p - mean_p) * m
    cg = (g - mean_g) * m
    num = jnp.sum(cp * cg)
    den = jnp.sqrt(jnp.maximum(jnp.sum(cp * cp) * jnp.sum(cg * cg), 1e-12))
    corr_loss = 1.0 - num / den
    return jnp.where(cnt >= 2.0, corr_loss, jnp.sum(p) * 0.0)


_LOSS_FN_REGISTRY: dict[str, Callable[[Array, Array], Array]] = {
    "l1": l1_loss,
    "mse": mse_loss,
    "huber": huber_loss,
    "smooth_l1": smooth_l1_loss,
    "bce": bce_loss,
    "bce_with_logits": bce_with_logits_loss,
    "bce_clipped": bce_clipped,
}


def _apply_loss_fn(loss_fn: str | Callable[[Array, Array], Array], pred: Array, gt: Array) -> Array:
    if isinstance(loss_fn, str):
        if loss_fn not in _LOSS_FN_REGISTRY:
            raise ValueError(f"Unknown loss_fn: {loss_fn!r}")
        return _LOSS_FN_REGISTRY[loss_fn](pred, gt)
    return loss_fn(pred, gt)


def _masked_lidar_loss(
    pred: Array,
    gt: Array,
    valid_mask: Array | None,
    loss_fn: str | Callable[[Array, Array], Array],
) -> Array:
    p = jnp.asarray(pred)
    g = jnp.asarray(gt, dtype=p.dtype)
    if p.shape != g.shape:
        raise ValueError(f"pred and gt shapes must match, got {p.shape} vs {g.shape}")
    p_flat = p.reshape(-1)
    g_flat = g.reshape(-1)
    if valid_mask is None:
        return jnp.mean(_apply_loss_fn(loss_fn, p_flat, g_flat))
    m = jnp.asarray(valid_mask).reshape(-1).astype(jnp.bool_)
    cnt = jnp.sum(m)
    # Sanitize masked-out targets/predictions before differentiation so NaN
    # placeholders on invalid LiDAR rays never poison reverse-mode gradients.
    p_safe = jnp.where(m, p_flat, 0.0)
    g_safe = jnp.where(m, g_flat, 0.0)
    elem = jnp.where(m, _apply_loss_fn(loss_fn, p_safe, g_safe), 0.0)
    return jnp.where(cnt > 0, jnp.sum(elem) / jnp.maximum(cnt, 1), jnp.sum(p_flat) * 0.0)


def lidar_distance_loss(
    pred_distance: Array,
    gt_distance: Array,
    valid_mask: Array | None = None,
    loss_fn: str | Callable[[Array, Array], Array] = "l1",
) -> Array:
    """Compute the mean loss between predicted and ground-truth LiDAR distances.

    Args:
        pred_distance: Predicted distances of any shape.
        gt_distance: Ground-truth distances with the shape of ``pred_distance``.
        valid_mask: Optional mask with as many elements as ``pred_distance``. Only its nonzero
            entries contribute. Masked-out predictions and targets are set to zero before
            ``loss_fn`` is applied, so NaN placeholders in them do not produce NaN gradients.
        loss_fn: Element-wise loss: ``"l1"``, ``"mse"``, ``"huber"``, ``"smooth_l1"``,
            ``"bce"``, ``"bce_with_logits"``, ``"bce_clipped"``, or a callable
            ``(pred, gt) -> loss``.

    Returns:
        Scalar mean of the element-wise loss over the valid entries (all entries without
        ``valid_mask``), or zero when no entry is valid.

    Raises:
        ValueError: If the shapes differ or ``loss_fn`` is an unknown name.
    """
    return _masked_lidar_loss(pred_distance, gt_distance, valid_mask, loss_fn)


def lidar_intensity_loss(
    pred_intensity: Array,
    gt_intensity: Array,
    valid_mask: Array | None = None,
    loss_fn: str | Callable[[Array, Array], Array] = "l1",
) -> Array:
    """Compute the mean loss between predicted and ground-truth LiDAR intensities.

    Masking, ``loss_fn`` and the reduction are as in :func:`lidar_distance_loss`.
    """
    return _masked_lidar_loss(pred_intensity, gt_intensity, valid_mask, loss_fn)


def lidar_raydrop_loss(
    pred_raydrop: Array,
    gt_raydrop: Array,
    valid_mask: Array | None = None,
    loss_fn: str | Callable[[Array, Array], Array] = "bce_with_logits",
) -> Array:
    """Compute the mean loss between predicted ray-drop logits and ground-truth ray-drop labels.

    ``gt_raydrop`` is converted to ``float32``, so boolean labels are accepted. The default
    ``loss_fn`` expects logits. Masking, ``loss_fn`` and the reduction are as in
    :func:`lidar_distance_loss`.
    """
    return _masked_lidar_loss(
        pred_raydrop, jnp.asarray(gt_raydrop, dtype=jnp.float32), valid_mask, loss_fn
    )


def lidar_background_loss(
    pred_opacity: Array,
    background_mask: Array,
    valid_mask: Array | None = None,
    loss_fn: str | Callable[[Array, Array], Array] = "bce",
) -> Array:
    """Compute the mean loss between rendered opacity and a target derived from the background.

    The target is 0 where ``background_mask`` is nonzero and 1 elsewhere. ``pred_opacity`` is
    clipped to ``[0, 1]`` and compared with the target by binary cross-entropy by default.
    Masking, ``loss_fn`` and the reduction are as in :func:`lidar_distance_loss`.
    """
    p = jnp.clip(jnp.asarray(pred_opacity, dtype=jnp.float32), 0.0, 1.0)
    target = (~jnp.asarray(background_mask, dtype=jnp.bool_)).astype(jnp.float32)
    return _masked_lidar_loss(p, target, valid_mask, loss_fn)


def total_variation_loss(x: Array) -> Array:
    """Squared total variation across spatial dims 2..ndim-1 of (B, C, d_2, ..., d_{k-1})."""
    x = jnp.asarray(x)
    batch_size = x.shape[0]
    total = jnp.asarray(0.0, dtype=x.dtype)
    for axis in range(2, x.ndim):
        diff = jnp.diff(x, axis=axis)
        denom = max(float(diff.size / max(batch_size, 1)), 1.0)
        total = total + jnp.sum(diff * diff) / denom
    return total / max(float(batch_size), 1.0)


def opacity_reg_loss(opacities: Array) -> Array:
    """Mean sigmoid opacity regularization (takes raw pre-sigmoid logits)."""
    return jnp.mean(jax.nn.sigmoid(jnp.asarray(opacities)))


def scale_reg_loss(log_scales: Array) -> Array:
    """Mean exponential scale regularization (takes raw log-scales)."""
    return jnp.mean(jnp.exp(jnp.asarray(log_scales)))


def depth_inverse_mse(pred: Array, target: Array, eps: float = 1e-6) -> Array:
    """Compute the unreduced squared error between inverse depths.

    Returns ``(1 / max(pred, eps) - 1 / max(target, eps))**2`` element-wise.
    """
    p = jnp.maximum(jnp.asarray(pred), eps)
    t = jnp.maximum(jnp.asarray(target, dtype=p.dtype), eps)
    diff = (1.0 / p) - (1.0 / t)
    return diff * diff


def log_l1(pred: Array, target: Array) -> Array:
    """Compute the unreduced logarithmic L1 loss ``log1p(|pred - target|)``."""
    return jnp.log1p(jnp.abs(jnp.asarray(pred) - jnp.asarray(target)))


def normal_cosine_loss(pred_normal: Array, gt_normal: Array) -> Array:
    """Unreduced cosine distance 1 - dot(pred_normal, gt_normal) on (..., 3)."""
    p = jnp.asarray(pred_normal)
    g = jnp.asarray(gt_normal, dtype=p.dtype)
    if p.shape != g.shape or p.shape[-1] != 3:
        raise ValueError(f"Expected matching (..., 3) normals, got {p.shape} vs {g.shape}")
    return 1.0 - jnp.sum(p * g, axis=-1)


def relu_sum(value: Array, eps: float) -> Array:
    """Sum the amounts by which ``value`` exceeds ``eps``: ``sum(relu(value - eps))``."""
    return jnp.sum(jax.nn.relu(jnp.asarray(value) - eps))


def weights_reg(weights_list: Sequence[Array], dim: int = 1) -> Array:
    """Compute the mean squared L2 norm, taken along ``dim``, of a list of weight arrays.

    The squared norms of all arrays in ``weights_list`` are concatenated along the first axis
    and averaged into a scalar.
    """
    return jnp.mean(jnp.concatenate([jnp.sum(jnp.asarray(w) ** 2, axis=dim) for w in weights_list]))


def identity_distance(grid: Array, num_rows: int = 3, num_cols: int = 4) -> Array:
    """Frobenius distance ``||M - I_{r x c}||_F`` for bilateral grids ``(B, r*c, *S)``."""
    g = jnp.asarray(grid)
    B = g.shape[0]
    spatial = g.shape[2:]
    mat = g.reshape((B, num_rows, num_cols, *spatial))
    eye = jnp.eye(num_rows, num_cols, dtype=g.dtype).reshape(
        (1, num_rows, num_cols) + (1,) * len(spatial)
    )
    diff = mat - eye
    sq = jnp.sum(diff * diff, axis=(1, 2))
    safe_sq = jnp.where(sq > 0.0, sq, 1.0)
    return jnp.where(sq > 0.0, jnp.sqrt(safe_sq), 0.0)


def total_variation_temporal(x: Array, loss_mask: Array) -> Array:
    """Temporal squared difference along batch dim 0 of (B, C, D, H, W)."""
    x = jnp.asarray(x)
    if x.shape[0] <= 1:
        return jnp.zeros((1,), dtype=x.dtype)
    diff = jnp.diff(x, axis=0)
    reduce_axes = tuple(range(1, x.ndim))
    return jnp.mean(diff * diff, axis=reduce_axes) * jnp.asarray(loss_mask, dtype=x.dtype)


class LinearLambdaScheduler:
    """Piecewise-stepped linear weight scheduler matching gsplat.losses.LinearLambdaScheduler."""

    def __init__(
        self,
        start: int,
        end: int,
        lambda_init: float,
        lambda_end: float = 0.0,
        update_interval: str = "step",
        update_frequency: int = 1,
    ) -> None:
        if update_frequency <= 0:
            raise ValueError("update_frequency must be positive")
        if end <= start:
            raise ValueError("end must be strictly greater than start")
        total_stages = (end - start) // update_frequency
        if total_stages <= 0:
            raise ValueError("(end - start) // update_frequency must be positive")
        self.start = int(start)
        self.end = int(end)
        self.lambda_init = float(lambda_init)
        self.lambda_end = float(lambda_end)
        self.update_interval = update_interval
        self.update_frequency = int(update_frequency)
        self.total_stages = int(total_stages)

    def __call__(self, epoch: int, global_step: int) -> float:
        counter = global_step if self.update_interval == "step" else epoch
        cur_stage = (counter - self.start) // self.update_frequency
        r = max(0.0, min(1.0, cur_stage / self.total_stages))
        return (1.0 - r) * self.lambda_init + r * self.lambda_end


def reduce_mean(value: Array, mask: Array | None = None) -> Array:
    """Reduce ``value`` to its mean, optionally restricted by ``mask``.

    With a mask, returns ``sum(value * mask) / max(sum(mask), 1)``, so integer mask values act
    as weights. For a boolean mask of the shape of ``value``, this is the mean over the selected
    entries, or zero when none is selected.

    Raises:
        ValueError: If ``mask`` has a floating-point dtype.
    """
    v = jnp.asarray(value)
    if mask is None:
        return jnp.mean(v)
    m = jnp.asarray(mask)
    if jnp.issubdtype(m.dtype, jnp.floating):
        raise ValueError("mask for reduce_mean must be boolean or integer, not floating point")
    m_f = m.astype(v.dtype)
    return jnp.sum(v * m_f) / jnp.maximum(jnp.sum(m_f), 1.0)


def reduce_quantile(value: Array, quantile: float) -> Array:
    """Reduce ``value`` to the mean of its ``int(value.size * quantile)`` smallest entries.

    Returns zero when that count is zero.

    Raises:
        ValueError: If ``quantile`` is not in ``(0, 1]``.
    """
    if not (0.0 < quantile <= 1.0):
        raise ValueError(f"quantile must be in (0, 1], got {quantile}")
    flat = jnp.asarray(value).reshape(-1)
    k = int(flat.shape[0] * quantile)
    if k == 0:
        return jnp.zeros((), dtype=flat.dtype)
    neg_smallest, _ = jax.lax.top_k(-flat, k)
    return jnp.mean(-neg_smallest)


def reduce_sum(value: Array) -> Array:
    """Reduce ``value`` to the sum of its entries."""
    return jnp.sum(jnp.asarray(value))


def gaussian_scale_reg(scales: Array, visibility: Array | None = None) -> Array:
    """Unreduced L1 scale regularization on post-activation scales [N, 3]."""
    out = jnp.abs(jnp.asarray(scales))
    if visibility is not None:
        vis = jnp.asarray(visibility, dtype=out.dtype).reshape((-1,) + (1,) * (out.ndim - 1))
        out = out * vis
    return out


def gaussian_density_reg(densities: Array, visibility: Array | None = None) -> Array:
    """Unreduced L1 density/opacity regularization on post-activation densities [N]."""
    out = jnp.abs(jnp.asarray(densities))
    if visibility is not None:
        vis = jnp.asarray(visibility, dtype=out.dtype).reshape((-1,) + (1,) * (out.ndim - 1))
        out = out * vis
    return out


def gaussian_z_scale_reg(z_scales: Array, threshold: float) -> Array:
    """Unreduced thresholded z-scale hinge loss relu(z_scales - threshold)."""
    return jax.nn.relu(jnp.asarray(z_scales) - threshold)


def out_of_bound_loss(positions: Array, cuboid_dims: Array) -> Array:
    """Unreduced box out-of-bounds penalty ``relu(|positions| - cuboid_dims / 2)``."""
    return jax.nn.relu(jnp.abs(jnp.asarray(positions)) - 0.5 * jnp.asarray(cuboid_dims))


def bilateral_grid_drift_loss(
    grids: Sequence[Array], num_rows: int = 3, num_cols: int = 4
) -> Array:
    """Compute the per-cell distance of bilateral grids from the identity transform.

    Applies :func:`identity_distance` to each grid in ``grids`` and concatenates the flattened
    results into one unreduced 1-D array, which is empty when ``grids`` is empty.
    """
    if not grids:
        return jnp.zeros((0,), dtype=jnp.float32)
    return jnp.concatenate(
        [identity_distance(g, num_rows=num_rows, num_cols=num_cols).reshape(-1) for g in grids],
        axis=0,
    )


__all__ = [
    "ENFORCE_CONTRACTS",
    "LinearLambdaScheduler",
    "bce_clipped",
    "bce_loss",
    "bce_with_logits_loss",
    "bilateral_grid_drift_loss",
    "binocular_disparity_l1",
    "create_ssim_window",
    "cross_entropy_loss",
    "depth_inverse_mse",
    "depth_l1_loss",
    "fused_l1_ssim_loss",
    "gaussian_density_reg",
    "gaussian_scale_reg",
    "gaussian_z_scale_reg",
    "huber_loss",
    "identity_distance",
    "l1_loss",
    "lidar_background_loss",
    "lidar_distance_loss",
    "lidar_intensity_loss",
    "lidar_raydrop_loss",
    "log_l1",
    "masked_l1",
    "masked_ssim",
    "mse_loss",
    "normal_cosine_loss",
    "opacity_reg_loss",
    "out_of_bound_loss",
    "pearson_depth_loss",
    "reduce_mean",
    "reduce_quantile",
    "reduce_sum",
    "relu_sum",
    "scale_reg_loss",
    "smooth_l1_loss",
    "ssim_loss",
    "torch_ssim_loss",
    "total_variation_loss",
    "total_variation_temporal",
    "weights_reg",
]
