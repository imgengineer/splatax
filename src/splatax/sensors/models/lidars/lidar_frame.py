# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Trainable LiDAR frame extending ``Frame`` with dense or sparse observations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
from jax import Array

from ..common.frame import Frame, FrameId
from ..common.pose import DynamicPose, Pose

if TYPE_CHECKING:
    from .lidar_model import LidarModel


def _validate_lidar_observations(
    distance_m: Array,
    intensity: Array,
    model_element: Array | None,
    timestamp_us: Array | None,
) -> None:
    if intensity.shape != distance_m.shape:
        raise ValueError(
            "intensity must have the same shape as distance_m, got "
            f"{tuple(intensity.shape)} and {tuple(distance_m.shape)}"
        )

    if model_element is None:
        if distance_m.ndim != 3:
            raise ValueError(f"dense distance_m must be (H, W, R), got {tuple(distance_m.shape)}")
        if timestamp_us is not None and tuple(timestamp_us.shape) != tuple(distance_m.shape[:2]):
            raise ValueError(
                "dense timestamp_us must be (H, W), got "
                f"{tuple(timestamp_us.shape)} for distance_m {tuple(distance_m.shape)}"
            )
        return

    if distance_m.ndim != 2:
        raise ValueError(f"sparse distance_m must be (N, R), got {tuple(distance_m.shape)}")
    if model_element.ndim != 2 or model_element.shape[1] != 2:
        raise ValueError(f"model_element must be (N, 2), got {tuple(model_element.shape)}")
    if model_element.shape[0] != distance_m.shape[0]:
        raise ValueError(
            "model_element first dimension must match sparse distance_m, got "
            f"{model_element.shape[0]} and {distance_m.shape[0]}"
        )
    if timestamp_us is not None and tuple(timestamp_us.shape) != (distance_m.shape[0],):
        raise ValueError(
            "sparse timestamp_us must be (N,), got "
            f"{tuple(timestamp_us.shape)} for distance_m {tuple(distance_m.shape)}"
        )


class LidarFrame(Frame):
    """LiDAR frame holding dense ``(H, W, R)`` or sparse ``(N, R)`` observations."""

    def __init__(
        self,
        frame_id: FrameId,
        lidar_model: LidarModel,
        pose: Pose | DynamicPose,
        timestamp_start_us: int,
        timestamp_end_us: int,
        distance_m: Array,
        intensity: Array,
        model_element: Array | None = None,
        timestamp_us: Array | None = None,
        optional_properties: dict[str, Array] | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        dist_arr = jnp.asarray(distance_m)
        int_arr = jnp.asarray(intensity)
        elem_arr = jnp.asarray(model_element) if model_element is not None else None
        ts_arr = jnp.asarray(timestamp_us) if timestamp_us is not None else None
        _validate_lidar_observations(dist_arr, int_arr, elem_arr, ts_arr)
        super().__init__(
            frame_id=frame_id,
            pose=pose,
            timestamp_start_us=timestamp_start_us,
            timestamp_end_us=timestamp_end_us,
            metadata=metadata,
        )
        self.lidar_model = lidar_model
        self.distance_m = dist_arr
        self.intensity = int_arr
        self.model_element = elem_arr
        self.timestamp_us = ts_arr

        self._optional_property_names: list[str] = []
        if optional_properties:
            for key, value in optional_properties.items():
                if hasattr(self, key):
                    raise ValueError(
                        f"optional property {key!r} collides with an existing "
                        "LidarFrame attribute; choose a different name."
                    )
                setattr(self, key, jnp.asarray(value))
                self._optional_property_names.append(key)

    def forward(self, *args, **kwargs):
        """Raise :exc:`NotImplementedError`.

        ``LidarFrame`` has no forward computation; uses such as point-cloud generation or pose
        optimization are left to the caller. Calling the frame, which delegates to this method,
        raises the same error.
        """
        raise NotImplementedError(
            "LidarFrame.forward() is not implemented. Specific use cases "
            "(e.g. point-cloud generation, pose optimization) are handled by callers."
        )

    @property
    def is_sparse(self) -> bool:
        """Whether the observations are sparse ``(N, R)``, indexed by ``model_element``."""
        return self.model_element is not None

    @property
    def is_dense(self) -> bool:
        """Whether the observations form a dense ``(H, W, R)`` grid without ``model_element``."""
        return self.model_element is None

    @property
    def n_points(self) -> int:
        """Number of points, ``N`` for sparse and ``H * W`` for dense observations."""
        if self.is_sparse:
            return int(self.distance_m.shape[0])
        return int(self.distance_m.shape[0] * self.distance_m.shape[1])

    @property
    def max_returns(self) -> int:
        """Maximum number of returns per point, ``R``."""
        return int(self.distance_m.shape[-1])

    @property
    def optional_properties(self) -> dict[str, Array]:
        """Arrays passed as ``optional_properties`` at construction, keyed by name.

        Each array is also available as an attribute of the frame.
        """
        return {name: getattr(self, name) for name in self._optional_property_names}


#: LiDAR frames keyed by frame ID.
LidarFrameSet = dict[FrameId, LidarFrame]

__all__ = ["LidarFrame", "LidarFrameSet"]
