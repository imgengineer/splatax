# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Array operations that run on the selected back end, with the options that only the trainer uses."""

from .depth import depth_to_normal, depth_to_normal_cam, depth_to_points
from .intersection import encode_tile_offsets, intersect_tiles, intersect_tiles_lidar
from .projection import project_2dgs, project_3dgs, project_3dgut, spherical_harmonics
from .rasterization import rasterize_2dgs, rasterize_3dgs, rasterize_3dgut

__all__ = [
    "depth_to_normal",
    "depth_to_normal_cam",
    "depth_to_points",
    "encode_tile_offsets",
    "intersect_tiles",
    "intersect_tiles_lidar",
    "project_2dgs",
    "project_3dgs",
    "project_3dgut",
    "rasterize_2dgs",
    "rasterize_3dgs",
    "rasterize_3dgut",
    "spherical_harmonics",
]
