# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Scene I/O loaders (COLMAP, EndoNeRF, and NVIDIA NCore v4)."""

from __future__ import annotations

from .colmap import (
    ColmapDataset,
    ColmapParser,
    compute_undistort_maps,
    load_colmap,
    load_colmap_binary,
    load_colmap_images,
    load_colmap_points,
    load_colmap_text,
)
from .endonerf import EndoNeRFDataset, EndoNeRFParser
from .ncore import (
    CameraRenderData,
    LidarGroundTruth,
    NCoreDataset,
    NCoreParser,
    RigidDynamicTrack,
    build_ncore_lidar_model_ext,
    load_ncore_lidar_gt,
    load_ncore_sequence,
)
from .ncore_utils import FrameConversion
from .normalize import (
    align_principal_axes,
    normalize,
    similarity_from_cameras,
    transform_cameras,
    transform_points,
)

__all__ = [
    "CameraRenderData",
    "ColmapDataset",
    "ColmapParser",
    "EndoNeRFDataset",
    "EndoNeRFParser",
    "FrameConversion",
    "LidarGroundTruth",
    "NCoreDataset",
    "NCoreParser",
    "RigidDynamicTrack",
    "align_principal_axes",
    "build_ncore_lidar_model_ext",
    "compute_undistort_maps",
    "load_colmap",
    "load_colmap_binary",
    "load_colmap_images",
    "load_colmap_points",
    "load_colmap_text",
    "load_ncore_lidar_gt",
    "load_ncore_sequence",
    "normalize",
    "similarity_from_cameras",
    "transform_cameras",
    "transform_points",
]
