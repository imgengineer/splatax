# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic TPU backend kernels for splatax (TPU v5e / v6e Trillium)."""

from __future__ import annotations

_EXPORTS = {
    "fully_fused_projection_tpu": ".projection",
    "fused_loss_and_grad_tpu": ".fused_loss",
    "isect_offset_encode_tpu": ".isect",
    "isect_tiles_tpu": ".isect",
    "rasterize_3dgs_tpu": ".rasterize",
    "selective_adam_tpu": ".selective_adam",
    "spherical_harmonics_tpu": ".sh",
}

__all__ = [
    "fully_fused_projection_tpu",
    "fused_loss_and_grad_tpu",
    "isect_offset_encode_tpu",
    "isect_tiles_tpu",
    "rasterize_3dgs_tpu",
    "selective_adam_tpu",
    "spherical_harmonics_tpu",
]


def __getattr__(name: str):
    if name in _EXPORTS:
        import importlib

        mod = importlib.import_module(_EXPORTS[name], __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
