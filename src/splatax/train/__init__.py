# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Training of Gaussian scenes."""

from ._bucket import BucketedSplats, bucket_capacity, pad_splats_to_bucket, unpad_grads_from_bucket
from ._checkpoint import load_checkpoint, save_checkpoint
from ._cli import main, train
from ._compilation_cache import enable_compilation_cache
from ._config import TrainConfig, create_splats_from_points, parse_resolution_schedule_arg
from ._schedulers import TwoStageScheduler, TwoStageScheduleStep
from ._trainer import Trainer

__all__ = [
    "BucketedSplats",
    "TrainConfig",
    "Trainer",
    "TwoStageScheduleStep",
    "TwoStageScheduler",
    "bucket_capacity",
    "create_splats_from_points",
    "enable_compilation_cache",
    "load_checkpoint",
    "main",
    "pad_splats_to_bucket",
    "parse_resolution_schedule_arg",
    "save_checkpoint",
    "train",
    "unpad_grads_from_bucket",
]
