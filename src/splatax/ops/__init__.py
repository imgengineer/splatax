# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""The steps of rendering as separate functions, for custom pipelines.

Gaussians are projected, listed for each tile and composited. All functions work on arrays with
leading dimensions ``(..., C)`` for batches of scenes and their cameras, and run on the selected
back end.
"""

from ._depth import depth_to_normals, depth_to_points
from ._projection import (
    Projection2D,
    Projection3D,
    covariances,
    project_2dgs,
    project_3dgs,
    project_3dgut,
    project_covariances,
    spherical_harmonics,
    world_to_camera,
)
from ._queries import (
    composite_2dgs,
    composite_3dgs,
    contributing_gaussians,
    contributions_2dgs,
    contributions_3dgs,
    count_contributing,
    top_contributing_gaussians,
)
from ._rasterization import (
    RasterizedRays,
    RasterizedSurfels,
    rasterize_2dgs,
    rasterize_3dgs,
    rasterize_3dgut,
)
from ._tiles import (
    PixelSubset,
    SparseTileIntersections,
    TileIntersections,
    intersect_tiles,
    intersect_tiles_sparse,
)

__all__ = [
    "PixelSubset",
    "Projection2D",
    "Projection3D",
    "RasterizedRays",
    "RasterizedSurfels",
    "SparseTileIntersections",
    "TileIntersections",
    "composite_2dgs",
    "composite_3dgs",
    "contributing_gaussians",
    "contributions_2dgs",
    "contributions_3dgs",
    "count_contributing",
    "covariances",
    "depth_to_normals",
    "depth_to_points",
    "intersect_tiles",
    "intersect_tiles_sparse",
    "project_2dgs",
    "project_3dgs",
    "project_3dgut",
    "project_covariances",
    "rasterize_2dgs",
    "rasterize_3dgs",
    "rasterize_3dgut",
    "spherical_harmonics",
    "top_contributing_gaussians",
    "world_to_camera",
]
