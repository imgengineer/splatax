# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""ImageFrame and ImageFrameGroup for camera observations."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import Array

from ..common.frame import Frame, FrameId
from ..common.pose import DynamicPose, Pose
from .camera_model import CameraModel


class ImageFrame(Frame):
    """Camera frame pairing a :class:`CameraModel` with an ``(H, W, C)`` image array."""

    def __init__(
        self,
        frame_id: FrameId,
        camera_model: CameraModel,
        pose: Pose | DynamicPose,
        timestamp_start_us: int,
        timestamp_end_us: int,
        image: Array,
        metadata: dict[str, Any] | None = None,
    ):
        img = jnp.asarray(image)
        if img.ndim != 3:
            raise ValueError(f"image must be (H, W, C), got {tuple(img.shape)}")
        super().__init__(frame_id, pose, timestamp_start_us, timestamp_end_us, metadata)
        self.camera_model = camera_model
        self.image = img

    def forward(self, *args, **kwargs):
        """Raise :exc:`NotImplementedError`.

        ``ImageFrame`` has no forward computation. Calling the frame, which delegates to this
        method, raises the same error.
        """
        raise NotImplementedError("ImageFrame.forward() is not implemented")

    @property
    def height(self) -> int:
        """Image height ``H`` in pixels."""
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        """Image width ``W`` in pixels."""
        return int(self.image.shape[1])

    @property
    def channels(self) -> int:
        """Number of image channels ``C``."""
        return int(self.image.shape[2])


#: Image frames keyed by frame ID.
ImageFrameGroup = dict[FrameId, ImageFrame]

__all__ = ["ImageFrame", "ImageFrameGroup"]
