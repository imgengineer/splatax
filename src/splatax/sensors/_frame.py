# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Base Frame class for trainable sensor frames with learnable pose."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, TypeAlias

from flax import nnx

from ._poses import DynamicPose, Pose

#: Frame identifier, an alias of ``str``.
FrameId: TypeAlias = str


class Frame(nnx.Module, ABC):
    """Base class for sensor frames with pose and capture interval metadata.

    Attributes:
        frame_id: Unique string identifier for this frame.
        pose: Static :class:`Pose` or time-varying :class:`DynamicPose`.
        timestamp_start_us: Frame start timestamp in microseconds.
        timestamp_end_us: Frame end timestamp in microseconds.
        metadata: Optional metadata dictionary.
    """

    pose: Pose | DynamicPose = nnx.data()

    def __init__(
        self,
        frame_id: FrameId,
        pose: Pose | DynamicPose,
        timestamp_start_us: int,
        timestamp_end_us: int,
        metadata: dict[str, Any] | None = None,
    ):
        self.frame_id = str(frame_id)
        self.pose = pose
        self.timestamp_start_us = int(timestamp_start_us)
        self.timestamp_end_us = int(timestamp_end_us)
        self.metadata = dict(metadata) if metadata is not None else {}

    @abstractmethod
    def forward(self, *args, **kwargs):
        """Forward pass — implemented by subclasses if applicable."""
        raise NotImplementedError("Frame.forward() must be implemented by subclasses")

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    @property
    def is_rolling_shutter(self) -> bool:
        """Return True if start and end timestamps differ (rolling shutter)."""
        return self.timestamp_start_us != self.timestamp_end_us

    @property
    def frame_duration_us(self) -> int:
        """Get frame capture duration in microseconds."""
        return self.timestamp_end_us - self.timestamp_start_us


__all__ = ["Frame", "FrameId"]
