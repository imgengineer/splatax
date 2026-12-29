# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Image quality evaluation metrics (PSNR, SSIM, LPIPS) in pure JAX.

``LPIPS`` supports two execution backends:

* ``"pretrained"``: Exact 5-stage Zhang et al. (CVPR 2018) AlexNet or VGG16
  feature backbones with learned 1x1 channel weights loaded from a ``.npz``
  archive (via ``weights_path``, ``SPLATAX_LPIPS_{NET}_WEIGHTS`` /
  ``SPLATAX_LPIPS_WEIGHTS``, or ``~/.cache/splatax/lpips_{net}.npz``).
  Publication-comparable LPIPS values require pretrained weights (which can be
  converted once via :func:`export_torch_lpips_weights`).
* ``"gabor"``: Zero-download deterministic multi-scale Gabor + opponent-color
  filterbank fallback for offline runs, unit tests, and relative tracking.
"""

from __future__ import annotations

import functools
import math
import os
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jax import Array

from .._src.compilation import jit
from .._src.numerics import NO_AUTOTUNING
from ._color_correct import color_correct_quadratic

#: LPIPS backbones accepted by :class:`LPIPS`, either ``"alex"`` (AlexNet) or ``"vgg"`` (VGG16).
LPIPSNet = Literal["alex", "vgg"]
#: LPIPS backends accepted by :class:`LPIPS`. ``"pretrained"`` requires pretrained weights,
#: ``"gabor"`` always uses the built-in Gabor filterbank, and ``"auto"`` uses pretrained weights
#: when they are found and the Gabor filterbank otherwise.
LPIPSBackend = Literal["auto", "pretrained", "gabor"]

# Track one-time fallback warnings per backbone so evaluation loops stay quiet.
_WARNED_FALLBACK_NETS: set[str] = set()

# Exact torchvision feature indices for Zhang et al. (2018) LPIPS backbones:
# Each stage is (pre_pool_spec, ((conv_idx, stride, pad), ...)).
_ALEX_TORCH_STAGES: tuple[tuple[tuple[int, int] | None, tuple[tuple[int, int, int], ...]], ...] = (
    (None, ((0, 4, 2),)),
    ((3, 2), ((3, 1, 2),)),
    ((3, 2), ((6, 1, 1),)),
    (None, ((8, 1, 1),)),
    (None, ((10, 1, 1),)),
)

_VGG_TORCH_STAGES: tuple[tuple[tuple[int, int] | None, tuple[tuple[int, int, int], ...]], ...] = (
    (None, ((0, 1, 1), (2, 1, 1))),
    ((2, 2), ((5, 1, 1), (7, 1, 1))),
    ((2, 2), ((10, 1, 1), (12, 1, 1), (14, 1, 1))),
    ((2, 2), ((17, 1, 1), (19, 1, 1), (21, 1, 1))),
    ((2, 2), ((24, 1, 1), (26, 1, 1), (28, 1, 1))),
)


class _ConvOp(struct.PyTreeNode):
    weight: Array | np.ndarray  # [O, I, kH, kW]
    bias: Array | np.ndarray  # [O]
    stride: int = struct.field(pytree_node=False, default=1)
    padding: int | Literal["SAME"] = struct.field(pytree_node=False, default="SAME")


class _LPIPSStage(struct.PyTreeNode):
    pool_kernel: int | None = struct.field(pytree_node=False)
    pool_stride: int | None = struct.field(pytree_node=False)
    convs: tuple[_ConvOp, ...]
    lin_weight: Array | np.ndarray  # [C_out]


def _compiled_outside_jit(fn: Callable[..., Array], **jit_options: Any) -> Callable[..., Array]:
    """``fn(image, ...)``, which compiles itself when it is called outside of ``jax.jit``.

    XLA would try several algorithms for each convolution, which takes seconds and up to 1 GB of
    memory. The option against it is only allowed for the outermost ``jax.jit``.
    """
    compiled = jax.jit(fn, compiler_options=NO_AUTOTUNING, **jit_options)

    @functools.wraps(fn)
    def call(image: Array, *args: Any) -> Array:
        # Inside of jax.jit, this is a tracer even for a constant. Under differentiation alone, it
        # is the value.
        is_inside_jit = isinstance(jax.lax.stop_gradient(image), jax.core.Tracer)
        return (fn if is_inside_jit else compiled)(image, *args)

    return call


@jax.jit
def psnr(
    pred: Array,
    target: Array,
    *,
    data_range: float = 1.0,
    mask: Array | None = None,
    eps: float = 1e-10,
) -> Array:
    """Compute Peak Signal-to-Noise Ratio (dB) on ``[H, W, C]`` or ``[B, H, W, C]`` images."""
    p = jnp.asarray(pred, dtype=jnp.float32)
    t = jnp.asarray(target, dtype=jnp.float32)
    if p.shape != t.shape:
        raise ValueError(f"pred and target shapes must match, got {p.shape} vs {t.shape}")
    diff2 = (p - t) ** 2
    if mask is not None:
        m = jnp.broadcast_to((jnp.asarray(mask) != 0).astype(jnp.float32), p.shape)
        mse = jnp.sum(diff2 * m) / jnp.maximum(jnp.sum(m), 1.0)
    else:
        mse = jnp.mean(diff2)
    return 10.0 * jnp.log10(data_range**2 / jnp.maximum(mse, eps))


def _gaussian_window(window_size: int, sigma: float = 1.5) -> np.ndarray:
    """2D Gaussian window built as in TorchMetrics (``torchmetrics.functional.image.utils._gaussian``)."""
    d = np.arange((1 - window_size) / 2, (1 + window_size) / 2, 1, dtype=np.float32)
    g = np.exp(-np.square(d / np.float32(sigma)) / 2)
    g = g / g.sum()
    return np.outer(g, g).astype(np.float32)


def ssim(
    pred: Array,
    target: Array,
    *,
    window_size: int = 11,
) -> Array:
    """Compute scalar mean SSIM similarity in ``[-1, 1]`` on ``[H, W, C]`` or ``[B, H, W, C]`` images in ``[0, 1]``.

    Matches TorchMetrics ``StructuralSimilarityIndexMeasure(data_range=1.0)``, which gsplat's trainers use for
    evaluation: a Gaussian window with sigma 1.5 (11x11 by default), images padded by reflection, local variances
    clamped at zero, and the mean over all pixels. The SSIM term of the training loss (:mod:`splatax.losses`) keeps
    the zero-padded 3DGS form.
    """
    p = jnp.asarray(pred, dtype=jnp.float32)
    t = jnp.asarray(target, dtype=jnp.float32)
    if p.shape != t.shape:
        raise ValueError(f"pred and target shapes must match, got {p.shape} vs {t.shape}")
    if p.ndim == 3:
        p, t = p[None], t[None]
    elif p.ndim != 4:
        raise ValueError(f"Expected 3D [H,W,C] or 4D [B,H,W,C] image, got shape {p.shape}")
    pad = window_size // 2
    if min(p.shape[1], p.shape[2]) <= pad:
        raise ValueError(
            f"Images must be more than {pad} pixels high and wide, got shape {p.shape}"
        )
    return _mean_ssim(p, t, window_size)


@functools.partial(_compiled_outside_jit, static_argnums=2)
def _mean_ssim(p: Array, t: Array, window_size: int) -> Array:
    pad = window_size // 2
    widths = ((0, 0), (pad, pad), (pad, pad), (0, 0))
    p, t = jnp.pad(p, widths, mode="reflect"), jnp.pad(t, widths, mode="reflect")
    channel = int(p.shape[-1])
    window = _gaussian_window(window_size)[:, :, None, None]
    kernel = jnp.asarray(np.tile(window, (1, 1, 1, channel)))

    def blur(x: Array) -> Array:
        return jax.lax.conv_general_dilated(
            x,
            kernel,
            window_strides=(1, 1),
            padding="VALID",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
            feature_group_count=channel,
            precision=jax.lax.Precision.HIGHEST,
        )

    mu_p, mu_t = blur(p), blur(t)
    var_p = jnp.maximum(blur(p * p) - mu_p * mu_p, 0.0)
    var_t = jnp.maximum(blur(t * t) - mu_t * mu_t, 0.0)
    cov = blur(p * t) - mu_p * mu_t
    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2.0 * mu_p * mu_t + c1) * (2.0 * cov + c2)) / (
        (mu_p * mu_p + mu_t * mu_t + c1) * (var_p + var_t + c2)
    )
    return jnp.mean(ssim_map)


def default_lpips_weights_path(net: LPIPSNet = "alex") -> Path:
    """Return the default cache path for pretrained LPIPS ``.npz`` weights."""
    if net not in ("alex", "vgg"):
        raise ValueError(f"Unknown LPIPS net {net!r}; expected 'alex' or 'vgg'")
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg_cache) if xdg_cache else (Path.home() / ".cache")
    return base / "splatax" / f"lpips_{net}.npz"


def _resolve_weights_path(
    net: LPIPSNet,
    weights_path: str | Path | None,
) -> Path | None:
    if weights_path is not None:
        p = Path(weights_path).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"LPIPS weights file not found: {p}")
        return p

    net_env = os.environ.get(f"SPLATAX_LPIPS_{net.upper()}_WEIGHTS")
    if net_env:
        p = Path(net_env).expanduser()
        if not p.exists():
            raise FileNotFoundError(
                f"LPIPS weights file from SPLATAX_LPIPS_{net.upper()}_WEIGHTS not found: {p}"
            )
        return p

    generic_env = os.environ.get("SPLATAX_LPIPS_WEIGHTS")
    if generic_env:
        p = Path(generic_env).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"LPIPS weights file from SPLATAX_LPIPS_WEIGHTS not found: {p}")
        return p

    cached = default_lpips_weights_path(net)
    if cached.exists():
        return cached
    return None


def _make_gabor_bank(
    in_channels: int,
    out_channels: int,
    ksize: int,
    *,
    seed: int,
) -> np.ndarray:
    """Deterministic multi-orientation Gabor + edge/opponent filterbank ``[O, I, k, k]``."""
    rng = np.random.default_rng(seed)
    half = ksize // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    sigma = max(0.35 * ksize, 0.8)
    gauss = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))

    kernels = np.zeros((out_channels, in_channels, ksize, ksize), dtype=np.float32)
    n_ori = max(4, min(8, out_channels // 2))
    for o in range(out_channels):
        theta = math.pi * (o % n_ori) / n_ori
        freq = 0.25 + 0.25 * ((o // n_ori) % 3)
        phase = 0.0 if (o % 2 == 0) else (0.5 * math.pi)
        x_rot = xx * math.cos(theta) + yy * math.sin(theta)
        base = gauss * np.cos(2.0 * math.pi * freq * x_rot + phase)
        base = base - np.mean(base)
        norm = float(np.linalg.norm(base))
        if norm > 1e-8:
            base = base / norm
        if in_channels == 3:
            # Mix luminance and opponent chromatic channels (L, R-G, Y-B)
            mode = o % 3
            if mode == 0:
                c_w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
            elif mode == 1:
                c_w = np.array([0.707, -0.707, 0.0], dtype=np.float32)
            else:
                c_w = np.array([0.408, 0.408, -0.816], dtype=np.float32)
        else:
            c_w = rng.standard_normal((in_channels,)).astype(np.float32)
            c_w = c_w / max(float(np.linalg.norm(c_w)), 1e-8)
        kernels[o] = c_w[:, None, None] * base[None, :, :]
    return kernels


def _read_lin_weight(data: Any, path: Path, stage_idx: int) -> np.ndarray:
    for key in (
        f"lin{stage_idx}_weight",
        f"lin{stage_idx}.model.1.weight",
        f"lin{stage_idx}.weight",
    ):
        if key in data:
            return np.asarray(data[key], dtype=np.float32).reshape(-1)
    raise ValueError(
        f"LPIPS weights archive {path} has no 'lin{stage_idx}_weight'. The backbone alone does "
        "not give LPIPS values; export the archive with export_torch_lpips_weights()."
    )


def _parse_pretrained_npz(
    path: Path,
    net: LPIPSNet,
) -> tuple[_LPIPSStage, ...]:
    """Parse standard AlexNet/VGG16 LPIPS ``.npz`` weights (or flat stage archives)."""
    with np.load(str(path), allow_pickle=False) as data:
        keys = set(data.files)

        # Format 1: Standard torchvision + Zhang et al. keys (`features.{i}.weight`, `lin{s}...`).
        if "features.0.weight" in keys:
            arch_val = str(data["arch"].item()) if "arch" in keys else None
            if arch_val in ("alex", "vgg"):
                arch = arch_val
            elif "features.2.weight" in keys:
                arch = "vgg"
            else:
                arch = "alex"
            if arch != net:
                raise ValueError(
                    f"LPIPS weights archive {path} is for net={arch!r}, but net={net!r} was requested"
                )
            spec = _ALEX_TORCH_STAGES if arch == "alex" else _VGG_TORCH_STAGES
            stages: list[_LPIPSStage] = []
            for s_idx, (pool_spec, conv_specs) in enumerate(spec):
                convs = []
                for feat_idx, stride, pad in conv_specs:
                    w = np.asarray(data[f"features.{feat_idx}.weight"], dtype=np.float32)
                    b = np.asarray(data[f"features.{feat_idx}.bias"], dtype=np.float32)
                    convs.append(_ConvOp(weight=w, bias=b, stride=stride, padding=pad))
                lw = _read_lin_weight(data, path, s_idx)
                pk, ps = pool_spec if pool_spec is not None else (None, None)
                stages.append(
                    _LPIPSStage(
                        pool_kernel=pk,
                        pool_stride=ps,
                        convs=tuple(convs),
                        lin_weight=lw,
                    )
                )
            return tuple(stages)

        # Format 2: Structured multi-conv stages (`stage{s}_conv{c}_weight`).
        if "stage0_conv0_weight" in keys:
            arch_val = str(data["arch"].item()) if "arch" in keys else net
            default_spec = _ALEX_TORCH_STAGES if arch_val == "alex" else _VGG_TORCH_STAGES
            stages = []
            s_idx = 0
            while f"stage{s_idx}_conv0_weight" in keys:
                convs = []
                c_idx = 0
                while f"stage{s_idx}_conv{c_idx}_weight" in keys:
                    w = np.asarray(data[f"stage{s_idx}_conv{c_idx}_weight"], dtype=np.float32)
                    b = np.asarray(data[f"stage{s_idx}_conv{c_idx}_bias"], dtype=np.float32)
                    st_key = f"stage{s_idx}_conv{c_idx}_stride"
                    pad_key = f"stage{s_idx}_conv{c_idx}_pad"
                    default_conv = (
                        default_spec[s_idx][1][c_idx]
                        if s_idx < len(default_spec) and c_idx < len(default_spec[s_idx][1])
                        else (0, 1, 1)
                    )
                    stride = int(data[st_key]) if st_key in keys else default_conv[1]
                    pad = int(data[pad_key]) if pad_key in keys else default_conv[2]
                    convs.append(_ConvOp(weight=w, bias=b, stride=stride, padding=pad))
                    c_idx += 1
                pk_key = f"stage{s_idx}_pool_kernel"
                ps_key = f"stage{s_idx}_pool_stride"
                if pk_key in keys:
                    pk = int(data[pk_key])
                    ps = int(data[ps_key]) if ps_key in keys else pk
                    if pk <= 0:
                        pk, ps = None, None
                elif s_idx < len(default_spec):
                    pool_default = default_spec[s_idx][0]
                    pk, ps = pool_default if pool_default is not None else (None, None)
                else:
                    pk, ps = None, None
                lw = _read_lin_weight(data, path, s_idx)
                stages.append(
                    _LPIPSStage(
                        pool_kernel=pk,
                        pool_stride=ps,
                        convs=tuple(convs),
                        lin_weight=lw,
                    )
                )
                s_idx += 1
            return tuple(stages)

        # Format 3: Legacy flat single-conv stages (`conv{idx}_weight`, `conv{idx}_bias`, `lin{idx}_weight`).
        if "conv0_weight" in keys:
            stages = []
            idx = 0
            while f"conv{idx}_weight" in keys:
                w = np.asarray(data[f"conv{idx}_weight"], dtype=np.float32)
                b = np.asarray(data[f"conv{idx}_bias"], dtype=np.float32)
                stride = int(data[f"conv{idx}_stride"]) if f"conv{idx}_stride" in keys else 1
                pad_f3: int | Literal["SAME"] = (
                    int(data[f"conv{idx}_pad"]) if f"conv{idx}_pad" in keys else "SAME"
                )
                lw = _read_lin_weight(data, path, idx)
                stages.append(
                    _LPIPSStage(
                        pool_kernel=None,
                        pool_stride=None,
                        convs=(_ConvOp(weight=w, bias=b, stride=stride, padding=pad_f3),),
                        lin_weight=lw,
                    )
                )
                idx += 1
            return tuple(stages)

    raise ValueError(
        f"Unrecognized LPIPS weights archive {path}; expected 'features.0.weight', "
        "'stage0_conv0_weight', or 'conv0_weight'."
    )


@functools.lru_cache(maxsize=16)
def _load_lpips_stages(
    net: LPIPSNet,
    resolved_path: str | None,
) -> tuple[tuple[_LPIPSStage, ...], bool]:
    """Load pretrained LPIPS stages from ``resolved_path``, else build Gabor fallback."""
    if resolved_path is not None:
        return _parse_pretrained_npz(Path(resolved_path), net), True

    # Pure-JAX zero-download deterministic multi-scale perceptual pyramid (5 stages).
    if net == "alex":
        specs = [
            (3, 16, 5, 1, 101),
            (16, 24, 3, 2, 202),
            (24, 32, 3, 2, 303),
            (32, 32, 3, 1, 404),
            (32, 32, 3, 1, 505),
        ]
        stage_scales = [0.22, 0.22, 0.20, 0.18, 0.18]
    elif net == "vgg":
        specs = [
            (3, 16, 3, 1, 601),
            (16, 24, 3, 2, 702),
            (24, 32, 3, 2, 803),
            (32, 40, 3, 2, 904),
            (40, 40, 3, 1, 1005),
        ]
        stage_scales = [0.20, 0.20, 0.20, 0.20, 0.20]
    else:
        raise ValueError(f"Unknown LPIPS net {net!r}; expected 'alex' or 'vgg'")

    stages_list: list[_LPIPSStage] = []
    for (c_in, c_out, ksz, stride, seed), sc in zip(specs, stage_scales, strict=True):
        w = _make_gabor_bank(c_in, c_out, ksz, seed=seed)
        b = np.zeros((c_out,), dtype=np.float32)
        stages_list.append(
            _LPIPSStage(
                pool_kernel=None,
                pool_stride=None,
                convs=(_ConvOp(weight=w, bias=b, stride=stride, padding="SAME"),),
                lin_weight=np.full((c_out,), sc, dtype=np.float32),
            )
        )
    return tuple(stages_list), False


def _max_pool_2d_nchw(x: Array, kernel: int, stride: int) -> Array:
    """2D max-pooling on ``NCHW`` tensor, safely skipping collapse on tiny inputs."""
    if x.shape[-2] < kernel or x.shape[-1] < kernel:
        return x
    return jax.lax.reduce_window(
        x,
        init_value=-jnp.inf,
        computation=jax.lax.max,
        window_dimensions=(1, 1, kernel, kernel),
        window_strides=(1, 1, stride, stride),
        padding="VALID",
    )


def _conv2d_relu_nchw(x: Array, op: _ConvOp) -> Array:
    kh, kw = op.weight.shape[2:]
    if op.padding == "SAME":
        eff_stride = (
            op.stride if (x.shape[-2] >= 2 * op.stride and x.shape[-1] >= 2 * op.stride) else 1
        )
        padding: str | tuple[tuple[int, int], tuple[int, int]] = "SAME"
    else:
        pad = int(op.padding)
        # Guard tiny synthetic images so conv output stays >= 1x1
        if x.shape[-2] + 2 * pad < kh or x.shape[-1] + 2 * pad < kw:
            eff_stride = 1
            padding = "SAME"
        else:
            eff_stride = op.stride
            padding = ((pad, pad), (pad, pad))
    return jax.nn.relu(
        jax.lax.conv_general_dilated(
            x,
            op.weight,
            window_strides=(eff_stride, eff_stride),
            padding=padding,
            dimension_numbers=("NCHW", "OIHW", "NCHW"),
        )
        + op.bias[:, None, None]
    )


@_compiled_outside_jit
def _lpips_forward(
    pred_nchw: Array,
    target_nchw: Array,
    stages: tuple[_LPIPSStage, ...],
) -> Array:
    """5-stage unit-normalized multi-scale perceptual distance in ``NCHW`` format."""
    # ImageNet channel normalization matching Zhang et al. LPIPS (inputs in [0, 1] -> [-1, 1])
    shift = jnp.array([-0.030, -0.088, -0.188], dtype=jnp.float32)[None, :, None, None]
    scale = jnp.array([0.458, 0.448, 0.450], dtype=jnp.float32)[None, :, None, None]
    x = ((pred_nchw * 2.0 - 1.0) - shift) / scale
    y = ((target_nchw * 2.0 - 1.0) - shift) / scale

    total = jnp.zeros((x.shape[0],), dtype=jnp.float32)
    eps = jnp.asarray(1e-10, dtype=jnp.float32)
    for stage in stages:
        if stage.pool_kernel is not None and stage.pool_stride is not None:
            x = _max_pool_2d_nchw(x, stage.pool_kernel, stage.pool_stride)
            y = _max_pool_2d_nchw(y, stage.pool_kernel, stage.pool_stride)
        for op in stage.convs:
            x = _conv2d_relu_nchw(x, op)
            y = _conv2d_relu_nchw(y, op)

        # Unit-normalize across channel dim at each spatial pixel
        nx = x / jnp.sqrt(jnp.sum(x * x, axis=1, keepdims=True) + eps)
        ny = y / jnp.sqrt(jnp.sum(y * y, axis=1, keepdims=True) + eps)
        diff2 = (nx - ny) ** 2
        weighted = diff2 * stage.lin_weight[:, None, None]
        stage_dist = jnp.mean(jnp.sum(weighted, axis=1), axis=(1, 2))
        total = total + stage_dist
    return jnp.mean(total)


def export_torch_lpips_weights(
    net: LPIPSNet = "alex",
    output_path: str | Path | None = None,
) -> Path:
    """Export official Zhang et al. LPIPS AlexNet/VGG16 weights to a pure-NumPy ``.npz`` file.

    Requires optional ``torch``, ``torchvision``, and ``lpips`` packages installed in
    the environment (used once to convert weights for pure-JAX inference).
    """
    if net not in ("alex", "vgg"):
        raise ValueError(f"Unknown LPIPS net {net!r}; expected 'alex' or 'vgg'")
    try:
        import lpips as torch_lpips  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "export_torch_lpips_weights() requires optional 'torch', 'torchvision', and "
            "'lpips' packages (e.g. `pip install lpips`)."
        ) from exc

    model = torch_lpips.LPIPS(net=net, verbose=False)
    spec = _ALEX_TORCH_STAGES if net == "alex" else _VGG_TORCH_STAGES
    out: dict[str, np.ndarray] = {"arch": np.asarray(net)}

    # Collect backbone conv weights by torchvision feature index
    feat_modules: dict[int, Any] = {}
    if hasattr(model.net, "features"):
        for i, m in enumerate(model.net.features):
            feat_modules[i] = m
    else:
        idx = 0
        for s_i in range(1, 6):
            sl = getattr(model.net, f"slice{s_i}")
            for m in sl:
                feat_modules[idx] = m
                idx += 1

    for s_idx, (_, conv_specs) in enumerate(spec):
        for feat_idx, _, _ in conv_specs:
            layer = feat_modules[feat_idx]
            out[f"features.{feat_idx}.weight"] = (
                layer.weight.detach().cpu().numpy().astype(np.float32)
            )
            out[f"features.{feat_idx}.bias"] = layer.bias.detach().cpu().numpy().astype(np.float32)
        lin_mod = getattr(model, f"lin{s_idx}")
        out[f"lin{s_idx}_weight"] = (
            lin_mod.model[1].weight.detach().cpu().numpy().reshape(-1).astype(np.float32)
        )

    dest = (
        Path(output_path).expanduser()
        if output_path is not None
        else default_lpips_weights_path(net)
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(dest), **out)
    return dest


class LPIPS:
    """Pure-JAX multi-scale Learned Perceptual Image Patch Similarity (AlexNet / VGG).

    On a GPU, the convolutions use TF32, as in PyTorch. This hardly changes the value, but the
    gradient for similar images by a few percent. ``jax.default_matmul_precision("highest")``
    avoids that.

    Args:
        net: Backbone architecture (``"alex"`` or ``"vgg"``).
        weights_path: Optional path to a pretrained ``.npz`` weights archive.
            When omitted, checks ``SPLATAX_LPIPS_{NET}_WEIGHTS``,
            ``SPLATAX_LPIPS_WEIGHTS``, and ``~/.cache/splatax/lpips_{net}.npz``.
        backend: ``"auto"`` (use pretrained weights if found, otherwise warn once and
            fall back to deterministic Gabor filterbank), ``"pretrained"`` (require
            pretrained weights and raise ``FileNotFoundError`` if unavailable), or
            ``"gabor"`` (always use the zero-download Gabor filterbank silently).
        warn_on_fallback: Emit a one-time ``UserWarning`` when ``backend="auto"``
            falls back to the offline Gabor filterbank.
    """

    def __init__(
        self,
        net: LPIPSNet = "alex",
        *,
        weights_path: str | Path | None = None,
        backend: LPIPSBackend = "auto",
        warn_on_fallback: bool = True,
    ) -> None:
        if net not in ("alex", "vgg"):
            raise ValueError(f"Unknown LPIPS net {net!r}; expected 'alex' or 'vgg'")
        if backend not in ("auto", "pretrained", "gabor"):
            raise ValueError(
                f"Unknown LPIPS backend {backend!r}; expected 'auto', 'pretrained', or 'gabor'"
            )
        self.net: LPIPSNet = net
        self.requested_backend: LPIPSBackend = backend

        resolved: Path | None = None
        if backend != "gabor":
            resolved = _resolve_weights_path(net, weights_path)
            if resolved is None and backend == "pretrained":
                expected = default_lpips_weights_path(net)
                raise FileNotFoundError(
                    f"Pretrained LPIPS ({net}) weights not found at {expected}. "
                    "Pass `weights_path=...`, set `SPLATAX_LPIPS_WEIGHTS`, or export "
                    f"official weights once via `splatax.metrics.export_torch_lpips_weights({net!r})`."
                )

        self.weights_path: str | None = str(resolved) if resolved is not None else None
        stages, self._is_pretrained = _load_lpips_stages(net, self.weights_path)
        # A running upload would delay the next program, such as the first timed render of `evaluate`.
        self._stages = jax.block_until_ready(jax.tree.map(jnp.asarray, stages))

        if not self._is_pretrained and backend == "auto" and warn_on_fallback:
            if net not in _WARNED_FALLBACK_NETS:
                _WARNED_FALLBACK_NETS.add(net)
                expected = default_lpips_weights_path(net)
                warnings.warn(
                    f"Pretrained LPIPS ({net}) weights not found at {expected}; falling back to "
                    "the offline Gabor filterbank. Values are suitable for relative comparisons "
                    "and CI, NOT publication-comparable Zhang et al. LPIPS. Provide pretrained "
                    "weights via `weights_path` / `SPLATAX_LPIPS_WEIGHTS` or "
                    f"`export_torch_lpips_weights({net!r})`, or pass `backend='gabor'` to silence.",
                    UserWarning,
                    stacklevel=2,
                )

    @property
    def is_pretrained(self) -> bool:
        """Whether publication-grade pretrained AlexNet/VGG16 weights are loaded."""
        return self._is_pretrained

    @property
    def backend_name(self) -> Literal["pretrained", "gabor"]:
        """Active LPIPS backend (``"pretrained"`` or ``"gabor"``)."""
        return "pretrained" if self._is_pretrained else "gabor"

    def __call__(self, pred: Array, target: Array) -> Array:
        """Compute scalar perceptual distance on ``[H, W, 3]`` or ``[B, H, W, 3]`` in ``[0, 1]``."""
        return _lpips(pred, target, self._stages)


def _lpips(pred: Array, target: Array, stages: tuple[_LPIPSStage, ...]) -> Array:
    p = jnp.asarray(pred, dtype=jnp.float32)
    t = jnp.asarray(target, dtype=jnp.float32)
    if p.shape != t.shape:
        raise ValueError(f"pred and target shapes must match, got {p.shape} vs {t.shape}")
    if p.ndim == 3:
        p_nchw = jnp.moveaxis(p, -1, 0)[None]
        t_nchw = jnp.moveaxis(t, -1, 0)[None]
    elif p.ndim == 4:
        p_nchw = jnp.moveaxis(p, -1, 1)
        t_nchw = jnp.moveaxis(t, -1, 1)
    else:
        raise ValueError(f"Expected 3D [H,W,3] or 4D [B,H,W,3] image, got shape {p.shape}")
    if p_nchw.shape[1] != 3:
        raise ValueError(f"LPIPS expects 3-channel RGB images, got {p_nchw.shape[1]} channels")
    return _lpips_forward(p_nchw, t_nchw, stages)


def lpips_shapes(net: LPIPSNet) -> tuple[_LPIPSStage, ...]:
    """The weights of ``LPIPS(net)`` as ``jax.ShapeDtypeStruct``."""
    path = _resolve_weights_path(net, None)
    stages, _ = _load_lpips_stages(net, None if path is None else str(path))
    return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), stages)


def lpips(
    pred: Array,
    target: Array,
    *,
    net: LPIPSNet = "alex",
    weights_path: str | Path | None = None,
    backend: LPIPSBackend = "auto",
    warn_on_fallback: bool = True,
) -> Array:
    """Functional LPIPS perceptual distance on ``[H, W, 3]`` or ``[B, H, W, 3]`` images."""
    return LPIPS(
        net=net,
        weights_path=weights_path,
        backend=backend,
        warn_on_fallback=warn_on_fallback,
    )(pred, target)


@functools.partial(jit, static_argnames=("color_correct",))
def image_metrics(
    pred: Array, target: Array, stages: tuple[_LPIPSStage, ...], color_correct: bool
) -> dict[str, Array]:
    """The metrics of :func:`compute_image_metrics` in one program."""
    p = jnp.clip(jnp.asarray(pred, dtype=jnp.float32), 0.0, 1.0)
    t = jnp.clip(jnp.asarray(target, dtype=jnp.float32), 0.0, 1.0)

    def metrics(p: Array, prefix: str) -> dict[str, Array]:
        values = {"psnr": psnr(p, t), "ssim": ssim(p, t), "lpips": _lpips(p, t, stages)}
        return {prefix + name: value for name, value in values.items()}

    out = metrics(p, "")
    return out | metrics(color_correct_quadratic(p, t), "cc_") if color_correct else out


def compute_image_metrics(
    pred: Array,
    target: Array,
    *,
    color_correct: bool = False,
    lpips_net: LPIPSNet = "alex",
    lpips_fn: LPIPS | None = None,
) -> dict[str, float]:
    """Compute ``psnr``, ``ssim``, ``lpips`` (and optional color-corrected ``cc_*`` metrics)."""
    lp = lpips_fn if lpips_fn is not None else LPIPS(net=lpips_net)
    out = image_metrics(pred, target, lp._stages, color_correct)
    return {name: float(value) for name, value in jax.device_get(out).items()}


__all__ = [
    "LPIPS",
    "LPIPSBackend",
    "LPIPSNet",
    "compute_image_metrics",
    "default_lpips_weights_path",
    "export_torch_lpips_weights",
    "lpips",
    "psnr",
    "ssim",
]
