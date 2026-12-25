# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Flax NNX modules trained together with the Gaussians, and the functions that apply them."""

from ._bilateral_grid import BilateralGrid, apply_bilateral_grid
from ._deformation import DeformNetwork
from ._hexplane import HexPlaneField
from ._pose_correction import PoseCorrection, correct_poses, rotation_6d_to_matrix
from ._ppisp import PPISP, PPISPConfig, apply_ppisp, ppisp_regularization_loss

__all__ = [
    "PPISP",
    "BilateralGrid",
    "DeformNetwork",
    "HexPlaneField",
    "PPISPConfig",
    "PoseCorrection",
    "apply_bilateral_grid",
    "apply_ppisp",
    "correct_poses",
    "ppisp_regularization_loss",
    "rotation_6d_to_matrix",
]
