# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Public functional API for Gaussian Inference scene packing."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ..sh_compression import SH_COMPRESSION_MODE_VALUES, SHCompressionMode

_VALID_SH_DEGREES = frozenset({-1, 0, 1, 2, 3})


def _require_float32(name: str, arr: Array) -> Array:
    if not isinstance(arr, Array):
        raise TypeError(f"{name} must be a jax.Array; got {type(arr).__name__}")
    if arr.dtype != jnp.float32:
        raise TypeError(f"{name} must have dtype float32; got {arr.dtype}")
    return arr


def _require_shape(name: str, arr: Array, *expected: int | None) -> None:
    if arr.ndim != len(expected):
        raise ValueError(f"{name} must have {len(expected)}D shape; got shape {tuple(arr.shape)}")
    for i, (actual, exp) in enumerate(zip(arr.shape, expected, strict=True)):
        if exp is not None and actual != exp:
            raise ValueError(f"{name} dim {i} must be {exp}; got shape {tuple(arr.shape)}")


def pack_gaussian_inference_scene(
    means: Array,
    quats: Array,
    scales: Array,
    opacities: Array,
    colors: Array,
    sh_degree: int,
    sh_compression_mode: SHCompressionMode,
) -> tuple[Array, Array, Array]:
    """Pack activated Gaussian splat arrays into the inference-internal layout.

    Returns ``(means_planar, qso_packed, colors_packed)``:
        - ``means_planar``: ``[3, N]`` float32
        - ``qso_packed``: ``[N, 8]`` float16 (``quats[0:4], scales[4:7], opacities[7]``)
        - ``colors_packed``:
            - ``[N, 4]`` float16 for RGB (``sh_degree == -1``)
            - ``[N, K, 3]`` float32 for SH0-2
            - ``[N, 16, 3]`` float16 for SH3 ``NONE``
            - ``[N, 48]`` float16 for SH3 ``PACKED_32B``, ``PACKED_16B`` and ``NVFP4``
    """
    if not isinstance(sh_degree, int) or isinstance(sh_degree, bool):
        raise TypeError(f"sh_degree must be an int; got {type(sh_degree).__name__}")
    if sh_degree not in _VALID_SH_DEGREES:
        raise ValueError(f"sh_degree must be one of {sorted(_VALID_SH_DEGREES)}; got {sh_degree}")
    if not isinstance(sh_compression_mode, SHCompressionMode):
        raise TypeError(
            "sh_compression_mode must be an SHCompressionMode; "
            f"got {type(sh_compression_mode).__name__}"
        )
    if sh_compression_mode not in SH_COMPRESSION_MODE_VALUES:
        raise ValueError(
            f"sh_compression_mode must be one of {sorted(SH_COMPRESSION_MODE_VALUES)}; "
            f"got {sh_compression_mode}"
        )
    if sh_compression_mode is not SHCompressionMode.NONE and sh_degree != 3:
        raise ValueError(
            f"sh_compression_mode={sh_compression_mode} requires sh_degree=3; "
            f"got sh_degree={sh_degree}"
        )

    means = _require_float32("means", means)
    quats = _require_float32("quats", quats)
    scales = _require_float32("scales", scales)
    opacities = _require_float32("opacities", opacities)
    colors = _require_float32("colors", colors)

    N = means.shape[0]
    _require_shape("means", means, N, 3)
    _require_shape("quats", quats, N, 4)
    _require_shape("scales", scales, N, 3)
    _require_shape("opacities", opacities, N)

    if sh_degree >= 0:
        expected_K = (sh_degree + 1) ** 2
        if colors.ndim != 3 or colors.shape != (N, expected_K, 3):
            raise ValueError(
                f"sh_degree={sh_degree} requires colors shape ({N}, {expected_K}, 3); "
                f"got {tuple(colors.shape)}"
            )
    else:
        _require_shape("colors", colors, N, 3)

    fp16_max = float(jnp.finfo(jnp.float16).max)
    means_planar = jnp.asarray(means.T, dtype=jnp.float32)
    scales_c = jnp.clip(scales, -fp16_max, fp16_max)
    qso_packed = jnp.concatenate([quats, scales_c, opacities[:, None]], axis=-1).astype(jnp.float16)

    if sh_degree == -1:
        colors_c = jnp.clip(colors, -fp16_max, fp16_max)
        pad = jnp.zeros((N, 1), dtype=jnp.float32)
        colors_packed = jnp.concatenate([colors_c, pad], axis=-1).astype(jnp.float16)
    elif sh_degree in (0, 1, 2):
        colors_packed = jnp.asarray(colors, dtype=jnp.float32)
    elif sh_degree == 3 and sh_compression_mode is SHCompressionMode.NONE:
        colors_packed = jnp.clip(colors, -fp16_max, fp16_max).astype(jnp.float16)
    else:
        colors_packed = jnp.clip(colors, -fp16_max, fp16_max).astype(jnp.float16).reshape((N, 48))

    return means_planar, qso_packed, colors_packed


__all__ = ["pack_gaussian_inference_scene"]
