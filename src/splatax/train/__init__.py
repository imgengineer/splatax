# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Training of Gaussians on posed images."""

from ._batch import Batch
from ._checkpoint import load_checkpoint, save_checkpoint
from ._cli import main
from ._compilation_cache import enable_compilation_cache
from ._config import TrainConfig, parse_batch_schedule_arg, parse_resolution_schedule_arg
from ._eval import evaluate
from ._loop import train_and_evaluate
from ._pairs import PairBuffer
from ._pending import PendingUpdates
from ._schedulers import TwoStageScheduler, TwoStageScheduleStep
from ._state import AuxState, TrainState, create_state
from ._train_step import Metrics, train_step

__all__ = [
    "AuxState",
    "Batch",
    "Metrics",
    "PairBuffer",
    "PendingUpdates",
    "TrainConfig",
    "TrainState",
    "TwoStageScheduleStep",
    "TwoStageScheduler",
    "create_state",
    "enable_compilation_cache",
    "evaluate",
    "load_checkpoint",
    "main",
    "parse_batch_schedule_arg",
    "parse_resolution_schedule_arg",
    "save_checkpoint",
    "train_and_evaluate",
    "train_step",
]
