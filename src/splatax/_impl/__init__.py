# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pure-JAX portable reference/fallback implementations of gsplat primitives."""

from __future__ import annotations

from .isect import (
    _build_sparse_tile_layout,
    _isect_offset_encode,
    _isect_tiles,
    _isect_tiles_sparse,
)
from .lidar import _isect_tiles_lidar
from .projection import _fully_fused_projection, _proj, _world_to_cam
from .projection_ut import _fully_fused_projection_with_ut
from .rasterize import _rasterize_to_indices_in_range, _rasterize_to_pixels, accumulate
from .rasterize_2dgs import (
    _fully_fused_projection_2dgs,
    _rasterize_to_indices_in_range_2dgs,
    _rasterize_to_pixels_2dgs,
    accumulate_2dgs,
)
from .rasterize_eval3d import (
    _eval3d_rays,
    _rasterize_to_pixels_eval3d_extra,
    accumulate_eval3d,
)
from .sh import (
    _eval_sh_bases,
    _sh_view_dirs,
    _spherical_harmonics,
    _spherical_harmonics_l0,
    _spherical_harmonics_l1_plus,
)
from .sparse import (
    _rasterize_contributing_gaussian_ids,
    _rasterize_contributing_gaussian_ids_sparse,
    _rasterize_num_contributing_gaussians,
    _rasterize_num_contributing_gaussians_sparse,
    _rasterize_to_pixels_sparse,
    _rasterize_top_contributing_gaussian_ids,
    _rasterize_top_contributing_gaussian_ids_sparse,
)

__all__ = [
    "_build_sparse_tile_layout",
    "_eval3d_rays",
    "_eval_sh_bases",
    "_fully_fused_projection",
    "_fully_fused_projection_2dgs",
    "_fully_fused_projection_with_ut",
    "_isect_offset_encode",
    "_isect_tiles",
    "_isect_tiles_lidar",
    "_isect_tiles_sparse",
    "_proj",
    "_rasterize_contributing_gaussian_ids",
    "_rasterize_contributing_gaussian_ids_sparse",
    "_rasterize_num_contributing_gaussians",
    "_rasterize_num_contributing_gaussians_sparse",
    "_rasterize_to_indices_in_range",
    "_rasterize_to_indices_in_range_2dgs",
    "_rasterize_to_pixels",
    "_rasterize_to_pixels_2dgs",
    "_rasterize_to_pixels_eval3d_extra",
    "_rasterize_to_pixels_sparse",
    "_rasterize_top_contributing_gaussian_ids",
    "_rasterize_top_contributing_gaussian_ids_sparse",
    "_sh_view_dirs",
    "_spherical_harmonics",
    "_spherical_harmonics_l0",
    "_spherical_harmonics_l1_plus",
    "_world_to_cam",
    "accumulate",
    "accumulate_2dgs",
    "accumulate_eval3d",
]
