# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Coordinate-frame helpers for NCore dataset loading."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import numpy.typing as npt


class FrameConversion:
    """Converts poses and points between canonical 3D coordinate frames.

    Encodes a combined axis-permutation, origin-shift, and uniform scale as a
    single ``(4, 4)`` float32 matrix where ``matrix[3, 3] = 1 / scale``.
    """

    def __init__(self, matrix: npt.NDArray[np.float32]) -> None:
        matrix = np.asarray(matrix, dtype=np.float32)
        if matrix.shape != (4, 4):
            raise ValueError(f"Expected (4, 4) matrix, got {matrix.shape}")
        if matrix[3, 3] <= 0.0:
            raise ValueError(f"matrix[3, 3] must be positive, got {matrix[3, 3]}")
        if not np.isclose(np.linalg.det(matrix[:3, :3]), 1.0, atol=1e-5):
            raise ValueError("Upper-left 3x3 block must have determinant +1")
        self.matrix = matrix

    @classmethod
    def from_origin_scale_axis(
        cls,
        target_origin: npt.NDArray[np.float32],
        target_scale: float,
        target_axis: Sequence[int],
    ) -> FrameConversion:
        target_axis_list = list(target_axis)
        if len(np.unique(target_axis_list)) != 3 or len(target_axis_list) != 3:
            raise ValueError(f"target_axis must be a permutation of 3 axes, got {target_axis_list}")
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3, 3] = -np.asarray(target_origin, dtype=np.float32)
        matrix[3, 3] = np.float32(1.0 / float(target_scale))
        matrix = matrix[target_axis_list + [3]]
        return cls(matrix=matrix)

    @property
    def target_scale(self) -> float:
        return 1.0 / float(self.matrix[3, 3])

    def get_transformation_matrices(
        self,
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        T = self.matrix.copy()
        T *= np.float32(self.target_scale)
        inv_s = float(self.matrix[3, 3])
        S = np.zeros((4, 4), dtype=np.float32)
        np.fill_diagonal(S, [inv_s, inv_s, inv_s, 1.0])
        return T, S

    def transform_poses(self, T_poses_source: np.ndarray) -> np.ndarray:
        T_poses = np.asarray(T_poses_source, dtype=np.float32).reshape((-1, 4, 4))
        T, S = self.get_transformation_matrices()
        T_poses = T @ T_poses @ S
        return T_poses.squeeze()


__all__ = ["FrameConversion"]
