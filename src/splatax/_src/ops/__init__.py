# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Array operations that run on the selected back end, with the options that only the trainer uses."""

from .depth import depth_to_normal, depth_to_normal_cam, depth_to_points
from .intersection import (
    encode_tile_offsets,
    intersect_tiles,
    intersect_tiles_lidar,
    intersect_tiles_sparse,
    sparse_tile_layout,
)
from .projection import (
    project_2dgs,
    project_3dgs,
    project_3dgut,
    spherical_harmonics,
    spherical_harmonics_l0,
    spherical_harmonics_l1_plus,
)
from .queries import (
    contributing_gaussian_ids,
    contributing_gaussian_ids_sparse,
    count_contributing_gaussians,
    count_contributing_gaussians_sparse,
    indices_in_range_2dgs,
    indices_in_range_3dgs,
    top_contributing_gaussian_ids,
    top_contributing_gaussian_ids_sparse,
)
from .rasterization import (
    rasterize_2dgs,
    rasterize_3dgs,
    rasterize_3dgs_sparse,
    rasterize_3dgut,
    rasterize_3dgut_extra,
)
from .transforms import proj, quat_scale_to_covar_preci, world_to_cam

__all__ = [
    "contributing_gaussian_ids",
    "contributing_gaussian_ids_sparse",
    "count_contributing_gaussians",
    "count_contributing_gaussians_sparse",
    "depth_to_normal",
    "depth_to_normal_cam",
    "depth_to_points",
    "encode_tile_offsets",
    "indices_in_range_2dgs",
    "indices_in_range_3dgs",
    "intersect_tiles",
    "intersect_tiles_lidar",
    "intersect_tiles_sparse",
    "proj",
    "project_2dgs",
    "project_3dgs",
    "project_3dgut",
    "quat_scale_to_covar_preci",
    "rasterize_2dgs",
    "rasterize_3dgs",
    "rasterize_3dgs_sparse",
    "rasterize_3dgut",
    "rasterize_3dgut_extra",
    "sparse_tile_layout",
    "spherical_harmonics",
    "spherical_harmonics_l0",
    "spherical_harmonics_l1_plus",
    "top_contributing_gaussian_ids",
    "top_contributing_gaussian_ids_sparse",
    "world_to_cam",
]
