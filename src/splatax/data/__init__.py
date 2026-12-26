# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Datasets (COLMAP, EndoNeRF, NCore v4), image loading, and scene normalization."""

from ._colmap import (
    ColmapDataset,
    ColmapParser,
    compute_undistort_maps,
    load_colmap,
    load_colmap_binary,
    load_colmap_images,
    load_colmap_points,
    load_colmap_text,
)
from ._endonerf import DatasetType, EndoNeRFDataset, EndoNeRFParser
from ._loading import (
    DEFAULT_AUTO_CACHE_MAX_BYTES,
    DEFAULT_NUM_WORKERS,
    Camera,
    ColmapCamera,
    Frame,
    OffsetIndexSampler,
    build_index_sampler,
    close_dataloader_iterator,
    estimate_frames_cache_bytes,
    image_dataset,
    parse_cache_images_arg,
    pinned_host_sharding,
    preload_frames_rgb,
    remap_image_bilinear,
    resolve_cache_images,
    training_images,
)
from ._ncore import (
    LidarGroundTruth,
    NCoreDataset,
    NCoreParser,
    RigidDynamicTrack,
    load_ncore_lidar_gt,
    load_ncore_sequence,
    ncore_spinning_lidar,
)
from ._ncore_utils import FrameConversion
from ._normalize import (
    align_principal_axes,
    normalize,
    similarity_from_cameras,
    transform_cameras,
    transform_points,
)
from ._points import knn_scale_init, multi_frame_depth_unprojection

__all__ = [
    "DEFAULT_AUTO_CACHE_MAX_BYTES",
    "DEFAULT_NUM_WORKERS",
    "Camera",
    "ColmapCamera",
    "ColmapDataset",
    "ColmapParser",
    "DatasetType",
    "EndoNeRFDataset",
    "EndoNeRFParser",
    "Frame",
    "FrameConversion",
    "LidarGroundTruth",
    "NCoreDataset",
    "NCoreParser",
    "OffsetIndexSampler",
    "RigidDynamicTrack",
    "align_principal_axes",
    "build_index_sampler",
    "close_dataloader_iterator",
    "compute_undistort_maps",
    "estimate_frames_cache_bytes",
    "image_dataset",
    "knn_scale_init",
    "load_colmap",
    "load_colmap_binary",
    "load_colmap_images",
    "load_colmap_points",
    "load_colmap_text",
    "load_ncore_lidar_gt",
    "load_ncore_sequence",
    "multi_frame_depth_unprojection",
    "ncore_spinning_lidar",
    "normalize",
    "parse_cache_images_arg",
    "pinned_host_sharding",
    "preload_frames_rgb",
    "remap_image_bilinear",
    "resolve_cache_images",
    "similarity_from_cameras",
    "training_images",
    "transform_cameras",
    "transform_points",
]
