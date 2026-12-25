# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Spinning-LiDAR parameter types for ``splatax.sensors``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import jax
import jax.numpy as jnp
from jax import Array


class SpinningDirection(IntEnum):
    """Spinning-LiDAR azimuth sweep direction."""

    CLOCKWISE = 0
    COUNTERCLOCKWISE = 1


@jax.tree_util.register_pytree_node_class
@dataclass
class RowOffsetStructuredSpinningLidarProjection:
    """Structured spinning-LiDAR projection parameters.

    Attributes:
        row_elevations_rad: ``(n_rows,)`` per-row elevation in radians.
        column_azimuths_rad: ``(n_columns,)`` per-column azimuth in radians.
        row_azimuth_offsets_rad: ``(n_rows,)`` per-row azimuth offset, or ``(0,)``
            when ``has_row_offsets`` is False.
        fov_vert_start_rad: Vertical FOV top start angle in radians.
        fov_vert_span_rad: Vertical FOV span in radians.
        fov_horiz_start_rad: Horizontal FOV start angle in radians.
        fov_horiz_span_rad: Horizontal FOV span in radians.
        spinning_direction: :class:`SpinningDirection` integer value.
        has_row_offsets: Whether per-row azimuth offsets are active.
    """

    row_elevations_rad: Array
    column_azimuths_rad: Array
    row_azimuth_offsets_rad: Array
    fov_vert_start_rad: float
    fov_vert_span_rad: float
    fov_horiz_start_rad: float
    fov_horiz_span_rad: float
    spinning_direction: int = SpinningDirection.CLOCKWISE
    has_row_offsets: bool = False

    def __post_init__(self) -> None:
        self.row_elevations_rad = jnp.asarray(self.row_elevations_rad)
        self.column_azimuths_rad = jnp.asarray(self.column_azimuths_rad)
        self.row_azimuth_offsets_rad = jnp.asarray(self.row_azimuth_offsets_rad)
        self.fov_vert_start_rad = float(self.fov_vert_start_rad)
        self.fov_vert_span_rad = float(self.fov_vert_span_rad)
        self.fov_horiz_start_rad = float(self.fov_horiz_start_rad)
        self.fov_horiz_span_rad = float(self.fov_horiz_span_rad)
        self.spinning_direction = int(self.spinning_direction)
        self.has_row_offsets = bool(self.has_row_offsets)

        if self.row_elevations_rad.ndim != 1 or self.row_elevations_rad.shape[0] == 0:
            raise ValueError("row_elevations_rad must be non-empty 1D array")
        if self.column_azimuths_rad.ndim != 1 or self.column_azimuths_rad.shape[0] == 0:
            raise ValueError("column_azimuths_rad must be non-empty 1D array")
        if self.has_row_offsets:
            if self.row_azimuth_offsets_rad.shape != self.row_elevations_rad.shape:
                raise ValueError(
                    "row_azimuth_offsets_rad must match row_elevations_rad shape "
                    "when has_row_offsets=True"
                )
        elif self.row_azimuth_offsets_rad.ndim != 1:
            raise ValueError("row_azimuth_offsets_rad must be 1D")

    def tree_flatten(self):
        return (
            self.row_elevations_rad,
            self.column_azimuths_rad,
            self.row_azimuth_offsets_rad,
        ), (
            self.fov_vert_start_rad,
            self.fov_vert_span_rad,
            self.fov_horiz_start_rad,
            self.fov_horiz_span_rad,
            self.spinning_direction,
            self.has_row_offsets,
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children, *aux_data)


#: Supported LiDAR projection classes.
REGISTERED_LIDAR_PROJECTIONS = (RowOffsetStructuredSpinningLidarProjection,)
#: Names of the classes in ``REGISTERED_LIDAR_PROJECTIONS``, in the same order.
REGISTERED_LIDAR_PROJECTION_NAMES = ("RowOffsetStructuredSpinningLidarProjection",)


def script_class_name(obj: object) -> str:
    """Return the LiDAR projection class name, ``type(obj).__name__``."""
    return type(obj).__name__


__all__ = [
    "REGISTERED_LIDAR_PROJECTIONS",
    "REGISTERED_LIDAR_PROJECTION_NAMES",
    "RowOffsetStructuredSpinningLidarProjection",
    "SpinningDirection",
    "script_class_name",
]
