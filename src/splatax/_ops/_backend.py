# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Backend selection, availability flags, and pure-JAX/Adam primitive helpers."""

from __future__ import annotations

import functools
import sys
import warnings

import jax
import jax.numpy as jnp
from jax import Array

from .._cameras import CameraModel
from .._constants import get_backend
from .._impl import _proj, _world_to_cam
from .._math import _quat_scale_to_covar_preci


def _resolve_pallas_available() -> bool:
    pkg = sys.modules.get("splatax._ops")
    fn = getattr(pkg, "_pallas_available", _pallas_available)
    return bool(fn())


def _resolve_cute_available() -> bool:
    pkg = sys.modules.get("splatax._ops")
    fn = getattr(pkg, "_cute_available", _cute_available)
    return bool(fn())


def _gpu_older_than(major: int) -> bool:
    """Whether the GPU reports a compute capability below ``major``.0."""
    try:
        cc = getattr(jax.devices("gpu")[0], "compute_capability", None)
        return bool(cc) and int(str(cc).split(".")[0]) < major
    except Exception:
        return False


@functools.cache
def _cute_available() -> bool:
    if jax.default_backend() != "gpu":
        return False
    try:
        import cutlass.jax  # noqa: F401
    except ImportError:
        return False
    # CuTe DSL compiles for Ampere (sm_80) or newer.
    return not _gpu_older_than(8)


@functools.cache
def _pallas_available() -> bool:
    if jax.default_backend() != "gpu":
        return False
    try:
        from jax.pallas import mosaic_gpu as plgpu  # noqa: F401
    except ImportError:
        return False
    # Mosaic GPU requires Hopper (sm_90a, compute capability >= 9.0) or newer
    # (e.g. Blackwell sm_100a / sm_120a); older NVIDIA GPUs fall back to CuTe DSL.
    return not _gpu_older_than(9)


def _use_pallas(dtype=jnp.float32) -> bool:
    backend = get_backend()
    if backend in ("jax", "cute"):
        return False
    if backend == "pallas":
        if not _resolve_pallas_available():
            raise RuntimeError("SPLATAX_BACKEND=pallas requested, but Pallas GPU is unavailable")
        return dtype == jnp.float32
    if backend != "auto":
        raise ValueError(
            f"Unknown SPLATAX_BACKEND={backend!r}; expected one of 'auto', 'pallas', 'cute', 'jax'."
        )
    return _resolve_pallas_available() and dtype == jnp.float32


def _require_deterministic_fallback(op: str) -> None:
    """Raise unless a non-Pallas backend of ``op`` is bitwise reproducible (pure JAX on CPU).

    The CuTe kernels and the GPU scatter-adds of the pure JAX backend add floats atomically.
    """
    if _use_cute() or jax.default_backend() != "cpu":
        raise NotImplementedError(
            f"{op}(deterministic=True) needs the Pallas backend (float32 on an sm_90+ GPU) or "
            "the pure JAX backend on CPU"
        )


@functools.cache
def _warn_cute_missing() -> None:
    """Say once that this GPU runs pure JAX because the CuTe backend is missing or unsupported."""
    warnings.warn(
        "splatax runs its slow pure JAX backend: Pallas Mosaic GPU needs an sm_90 or newer GPU, and "
        "the CuTe backend needs an sm_80 or newer GPU and nvidia-cutlass-dsl, which comes with the "
        "`cute` extra (`uv sync --extra cute` or `pip install -e '.[cute]'`).",
        RuntimeWarning,
        stacklevel=3,
    )


def _use_cute(dtype=jnp.float32) -> bool:
    backend = get_backend()
    if backend in ("jax", "pallas"):
        return False
    if backend == "cute":
        if not _resolve_cute_available():
            raise RuntimeError(
                "SPLATAX_BACKEND=cute requested, but CUDA/CUTLASS is unavailable "
                "(it needs an sm_80 or newer GPU and nvidia-cutlass-dsl from the `cute` extra)"
            )
        return dtype == jnp.float32
    if backend != "auto":
        raise ValueError(
            f"Unknown SPLATAX_BACKEND={backend!r}; expected one of 'auto', 'pallas', 'cute', 'jax'."
        )
    # Backend-level mutual exclusion: when Pallas Mosaic GPU is available (Hopper/Blackwell
    # sm_90+), auto selects Pallas exclusively across the entire operator set without per-op
    # fallback to CuTe DSL. CuTe DSL is selected only when Pallas is unavailable (e.g. pre-Hopper
    # GPUs) or when SPLATAX_BACKEND=cute is explicitly requested.
    if _resolve_pallas_available() or dtype != jnp.float32:
        return False
    if _resolve_cute_available():
        return True
    if jax.default_backend() == "gpu":
        _warn_cute_missing()
    return False


def has_3dgs() -> bool:
    """Feature availability flag for gsplat 1.6.0 API compatibility; always returns ``True``."""
    return True


def has_2dgs() -> bool:
    """Feature availability flag for gsplat 1.6.0 API compatibility; always returns ``True``."""
    return True


def has_3dgut() -> bool:
    """Feature availability flag for gsplat 1.6.0 API compatibility; always returns ``True``."""
    return True


def has_adam() -> bool:
    """Feature availability flag for gsplat 1.6.0 API compatibility; always returns ``True``."""
    return True


def has_reloc() -> bool:
    """Feature availability flag for gsplat 1.6.0 API compatibility; always returns ``True``."""
    return True


def has_losses() -> bool:
    """Feature availability flag for gsplat 1.6.0 API compatibility; always returns ``True``."""
    return True


def has_camera_wrappers() -> bool:
    """Feature availability flag for gsplat 1.6.0 API compatibility; always returns ``True``."""
    return True


def renderer_config_mixed_batch() -> str:
    return "MIXED_BATCH"


def renderer_config_parallel_batch() -> str:
    return "PARALLEL_BATCH"


def quat_scale_to_covar_preci(
    quats: Array,
    scales: Array,
    compute_covar: bool = True,
    compute_preci: bool = True,
    triu: bool = False,
) -> tuple[Array | None, Array | None]:
    """Convert quaternions and scales to 3D covariance and precision matrices.

    With ``R`` the rotation of the normalized quaternion and ``S = diag(scales)``, the covariance
    is ``R S^2 R^T`` and the precision, its inverse, is ``R S^-2 R^T``. The computation runs in
    pure JAX on every backend, and the boolean arguments are static.

    Args:
        quats: Rotations as ``(w, x, y, z)`` quaternions, ``(..., 4)``; they need not be
            normalized.
        scales: Per-axis scales, ``(..., 3)``.
        compute_covar: Whether to compute the covariances; when ``False``, ``None`` is returned
            in their place.
        compute_preci: Whether to compute the precisions; when ``False``, ``None`` is returned
            in their place.
        triu: When ``True``, return each symmetric matrix as its upper triangle
            ``(xx, xy, xz, yy, yz, zz)`` of shape ``(..., 6)`` instead of ``(..., 3, 3)``.

    Returns:
        ``(covars, precis)``, each of shape ``(..., 3, 3)``, or ``(..., 6)`` when ``triu=True``.
    """
    return _quat_scale_to_covar_preci(
        jnp.asarray(quats),
        jnp.asarray(scales),
        compute_covar=compute_covar,
        compute_preci=compute_preci,
        triu=triu,
    )


def world_to_cam(means: Array, covars: Array, viewmats: Array) -> tuple[Array, Array]:
    """Transform Gaussian means and covariances from world to camera coordinates.

    For each view matrix with rotation ``R`` and translation ``t``, the means become
    ``R mu + t`` and the covariances ``R Sigma R^T``. The computation runs in pure JAX on every
    backend.

    Args:
        means: World-space means, ``(..., N, 3)``.
        covars: World-space covariances, ``(..., N, 3, 3)``.
        viewmats: World-to-camera matrices, ``(..., C, 4, 4)``.

    Returns:
        ``(means_c, covars_c)`` of shapes ``(..., C, N, 3)`` and ``(..., C, N, 3, 3)``.
    """
    return _world_to_cam(jnp.asarray(means), jnp.asarray(covars), jnp.asarray(viewmats))


def proj(
    means: Array,
    covars: Array,
    Ks: Array,
    width: int,
    height: int,
    camera_model: CameraModel = "pinhole",
) -> tuple[Array, Array]:
    """Project camera-space Gaussians to 2D means and covariances in pixel coordinates.

    The 2D covariance is ``J Sigma J^T``, where ``J`` is the Jacobian of the camera projection
    at the mean (EWA splatting). For ``"pinhole"``, ``J`` is evaluated with ``x / z`` and
    ``y / z`` clamped to the normalized image extent widened on each side by
    ``0.15 * width / fx`` and ``0.15 * height / fy``. The computation runs in pure JAX on every
    backend.

    Args:
        means: Camera-space means, ``(..., C, N, 3)``.
        covars: Camera-space covariances, ``(..., C, N, 3, 3)``.
        Ks: Camera intrinsics, ``(..., C, 3, 3)``.
        width: Image width in pixels.
        height: Image height in pixels.
        camera_model: ``"pinhole"``, ``"ortho"`` or ``"fisheye"`` (equidistant); other models
            raise ``ValueError``.

    Returns:
        ``(means2d, covars2d)`` of shapes ``(..., C, N, 2)`` and ``(..., C, N, 2, 2)``.
    """
    return _proj(
        jnp.asarray(means),
        jnp.asarray(covars),
        jnp.asarray(Ks),
        width,
        height,
        camera_model=camera_model,
    )


def persp_proj(
    means: Array,
    covars: Array,
    Ks: Array,
    width: int,
    height: int,
) -> tuple[Array, Array]:
    """Deprecated alias for proj(..., camera_model='pinhole')."""
    return proj(means, covars, Ks, width, height, camera_model="pinhole")


def adam(
    param: Array,
    param_grad: Array,
    exp_avg: Array,
    exp_avg_sq: Array,
    valid: Array | None,
    lr: float,
    b1: float,
    b2: float,
    eps: float,
) -> tuple[Array, Array, Array]:
    """Functional selective Adam step (returns updated (param, exp_avg, exp_avg_sq)).

    Uses Pallas Mosaic GPU on Hopper/Blackwell (sm_90+), CuTe DSL on pre-Hopper GPUs, or pure JAX.
    """
    param = jnp.asarray(param)
    param_grad = jnp.asarray(param_grad, dtype=param.dtype)
    exp_avg = jnp.asarray(exp_avg, dtype=param.dtype)
    exp_avg_sq = jnp.asarray(exp_avg_sq, dtype=param.dtype)
    if _use_pallas(param.dtype):
        from ..pallas.selective_adam import selective_adam_pallas

        return selective_adam_pallas(param, param_grad, exp_avg, exp_avg_sq, valid, lr, b1, b2, eps)
    if _use_cute(param.dtype):
        from ..kernels.selective_adam import selective_adam_cute

        return selective_adam_cute(param, param_grad, exp_avg, exp_avg_sq, valid, lr, b1, b2, eps)
    m_new = b1 * exp_avg + (1.0 - b1) * param_grad
    v_new = b2 * exp_avg_sq + (1.0 - b2) * (param_grad * param_grad)
    p_new = param - lr * m_new / (jnp.sqrt(v_new) + eps)
    if valid is not None:
        mask = jnp.asarray(valid, dtype=jnp.bool_).reshape((-1,) + (1,) * (param.ndim - 1))
        return (
            jnp.where(mask, p_new, param),
            jnp.where(mask, m_new, exp_avg),
            jnp.where(mask, v_new, exp_avg_sq),
        )
    return p_new, m_new, v_new
