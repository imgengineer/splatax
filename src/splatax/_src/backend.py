# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Selection of the back end: Pallas Mosaic GPU, CuTe DSL, or pure JAX."""

from __future__ import annotations

import functools
import os
import warnings

import jax
import jax.numpy as jnp

# Backend selection priority: Pallas Mosaic GPU (sm_90+) -> CuTe DSL -> pure JAX.
# Pallas Mosaic GPU and CuTe DSL are each complete, standalone GPU backends; under
# SPLATAX_BACKEND=auto, backend selection is strictly mutually exclusive (no cross-GPU
# per-op fallback):
#   SPLATAX_BACKEND=auto   (default): Pallas Mosaic GPU exclusively on Hopper/Blackwell (sm_90+),
#                                     CuTe DSL exclusively on pre-Hopper GPUs, else pure JAX
#   SPLATAX_BACKEND=pallas : force Pallas Mosaic GPU kernels (errors if Pallas GPU unavailable)
#   SPLATAX_BACKEND=cute   : force CuTe DSL GPU kernels (errors if CUDA/CUTLASS unavailable)
#   SPLATAX_BACKEND=jax    : force pure-JAX reference implementation everywhere
DEFAULT_BACKEND_ENV = "SPLATAX_BACKEND"


def get_backend() -> str:
    return os.environ.get(DEFAULT_BACKEND_ENV, "auto").lower()


def _gpu_older_than(major: int) -> bool:
    """Whether the GPU reports a compute capability below ``major``.0."""
    try:
        cc = getattr(jax.devices("gpu")[0], "compute_capability", None)
        return bool(cc) and int(str(cc).split(".")[0]) < major
    except Exception:
        return False


@functools.cache
def cute_available() -> bool:
    if jax.default_backend() != "gpu":
        return False
    try:
        import cutlass.jax  # noqa: F401
    except ImportError:
        return False
    # CuTe DSL compiles for Ampere (sm_80) or newer.
    return not _gpu_older_than(8)


@functools.cache
def pallas_available() -> bool:
    if jax.default_backend() != "gpu":
        return False
    try:
        from jax.pallas import mosaic_gpu as plgpu  # noqa: F401
    except ImportError:
        return False
    # Mosaic GPU requires Hopper (sm_90a, compute capability >= 9.0) or newer
    # (e.g. Blackwell sm_100a / sm_120a); older NVIDIA GPUs fall back to CuTe DSL.
    return not _gpu_older_than(9)


def use_pallas(dtype=jnp.float32) -> bool:
    backend = get_backend()
    if backend in ("jax", "cute"):
        return False
    if backend == "pallas":
        if not pallas_available():
            raise RuntimeError("SPLATAX_BACKEND=pallas requested, but Pallas GPU is unavailable")
        return dtype == jnp.float32
    if backend != "auto":
        raise ValueError(
            f"Unknown SPLATAX_BACKEND={backend!r}; expected one of 'auto', 'pallas', 'cute', 'jax'."
        )
    return pallas_available() and dtype == jnp.float32


def require_deterministic_fallback(op: str) -> None:
    """Raise unless a non-Pallas backend of ``op`` is bitwise reproducible (pure JAX on CPU).

    The CuTe kernels and the GPU scatter-adds of the pure JAX backend add floats atomically.
    """
    if use_cute() or jax.default_backend() != "cpu":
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


def use_cute(dtype=jnp.float32) -> bool:
    backend = get_backend()
    if backend in ("jax", "pallas"):
        return False
    if backend == "cute":
        if not cute_available():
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
    if pallas_available() or dtype != jnp.float32:
        return False
    if cute_available():
        return True
    if jax.default_backend() == "gpu":
        _warn_cute_missing()
    return False
