# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU backend kernels for splatax (Priority 1 on Hopper/Blackwell sm_90+)."""

from __future__ import annotations

_EXPORTS = {
    "fused_loss_and_grad_pallas": ".fused_loss",
    "fully_fused_projection_pallas": ".projection",
    "fully_fused_projection_2dgs_pallas": ".projection_2dgs",
    "fully_fused_projection_ut_pallas": ".projection_ut",
    "fully_fused_projection_ut_pinhole_pallas": ".projection_ut",
    "infer_proj_sh_pallas": ".inference_fused",
    "infer_rasterize_macro16_pallas": ".inference_fused",
    "infer_rasterize_rgbt_f16_pallas": ".inference_fused",
    "isect_offset_encode_pallas": ".isect",
    "isect_tiles_pallas": ".isect",
    "isect_tiles_lidar_pallas": ".lidar",
    "isect_tiles_sparse_pallas": ".sparse",
    "prep_scales_opacities_pallas": ".selective_adam",
    "rasterize_3dgs_pallas": ".rasterize",
    "rasterize_2dgs_pallas": ".rasterize_2dgs",
    "rasterize_eval3d_pallas": ".rasterize_eval3d",
    "rasterize_eval3d_lidar_pallas": ".lidar",
    "rasterize_to_pixels_sparse_pallas": ".sparse",
    "rasterize_to_indices_in_range_pallas": ".sparse",
    "rasterize_to_indices_in_range_2dgs_pallas": ".sparse",
    "rasterize_num_contributing_gaussians_pallas": ".sparse",
    "rasterize_num_contributing_gaussians_sparse_pallas": ".sparse",
    "rasterize_contributing_gaussian_ids_pallas": ".sparse",
    "rasterize_contributing_gaussian_ids_sparse_pallas": ".sparse",
    "rasterize_top_contributing_gaussian_ids_pallas": ".sparse",
    "rasterize_top_contributing_gaussian_ids_sparse_pallas": ".sparse",
    "selective_adam_pallas": ".selective_adam",
    "selective_adam_fused6_pallas": ".selective_adam",
    "selective_adam_trainer_tail_pallas": ".selective_adam",
    "spherical_harmonics_pallas": ".sh",
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str):
    if name in _EXPORTS:
        import importlib

        mod = importlib.import_module(_EXPORTS[name], __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
