# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Training utilities, schedulers, capacity bucketing, checkpoints, and Flax NNX trainer."""

from .bucket import (
    BucketedSplats,
    bucket_capacity,
    pad_splats_to_bucket,
    unpad_grads_from_bucket,
)
from .checkpoint import load_checkpoint, save_checkpoint
from .modules import (
    PPISP,
    BilateralGrid,
    CameraOptModule,
    PPISPConfig,
    apply_bilateral_grid,
    apply_pose_deltas_to_camtoworlds,
    apply_pose_deltas_to_viewmats,
    apply_ppisp,
    exponential_lr_decay,
    ppisp_regularization_loss,
    rotation_6d_to_matrix,
)
from .schedulers import TwoStageScheduler, TwoStageScheduleStep
from .trainer import TrainConfig, Trainer, create_splats_from_points, train

__all__ = [
    "BilateralGrid",
    "BucketedSplats",
    "CameraOptModule",
    "PPISP",
    "PPISPConfig",
    "TrainConfig",
    "Trainer",
    "TwoStageScheduleStep",
    "TwoStageScheduler",
    "apply_bilateral_grid",
    "apply_pose_deltas_to_camtoworlds",
    "apply_pose_deltas_to_viewmats",
    "apply_ppisp",
    "bucket_capacity",
    "create_splats_from_points",
    "exponential_lr_decay",
    "load_checkpoint",
    "pad_splats_to_bucket",
    "ppisp_regularization_loss",
    "rotation_6d_to_matrix",
    "save_checkpoint",
    "train",
    "unpad_grads_from_bucket",
]
