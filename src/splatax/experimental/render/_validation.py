# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared request validation and single-camera normalization for inference renderers."""

from __future__ import annotations

from typing import Optional

import jax.numpy as jnp
from jax import Array

INFERENCE_UNSUPPORTED_FEATURES = frozenset(
    {
        "with_ut",
        "with_eval3d",
        "absgrad",
        "sparse_grad",
        "distributed",
        "packed",
        "segmented",
        "return_normals",
        "covars",
        "rays",
        "radial_coeffs",
        "tangential_coeffs",
        "thin_prism_coeffs",
        "ftheta_coeffs",
        "lidar_coeffs",
        "external_distortion_coeffs",
        "rolling_shutter",
        "viewmats_rs",
        "extra_signals",
        "extra_signals_sh_degree",
        "rasterize_mode",
        "channel_chunk",
        "global_z_order",
        "ut_params",
        "colors",
    }
)

RENDERER_UNSUPPORTED_KWARGS = INFERENCE_UNSUPPORTED_FEATURES | frozenset(
    {
        "render_mode",
        "camera_model",
        "backgrounds",
        "sh_compression_mode",
    }
)


def normalize_single_camera_matrix(
    single: Optional[Array],
    batched: Optional[Array],
    *,
    single_name: str,
    batched_name: str,
) -> Array:
    """Validate and squeeze either a single ``[D, D]`` or batched ``[1, D, D]`` camera matrix."""
    if single is not None and batched is not None:
        raise RuntimeError(f"pass exactly one of {single_name} or {batched_name}, not both")
    if single is None and batched is None:
        raise RuntimeError(f"pass exactly one of {single_name} or {batched_name}")
    if batched is not None:
        arr = jnp.asarray(batched)
        if arr.shape[0] > 1:
            raise RuntimeError(
                f"Inference branch supports single camera (leading dim == 1); "
                f"got {batched_name} with leading dim {arr.shape[0]}"
            )
        return arr[0]
    return jnp.asarray(single)


__all__ = [
    "INFERENCE_UNSUPPORTED_FEATURES",
    "RENDERER_UNSUPPORTED_KWARGS",
    "normalize_single_camera_matrix",
]
