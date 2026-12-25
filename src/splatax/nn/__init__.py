# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Flax NNX modules trained together with the Gaussians, and the functions that apply them."""

from ._deformation import DeformationTable, DeformNetwork
from ._hexplane import HexPlaneField
from ._hexplane_losses import hexplane_regularization, plane_smoothness, time_l1, time_smoothness
from ._image_modules import (
    PPISP,
    BilateralGrid,
    CameraOptModule,
    PPISPConfig,
    apply_bilateral_grid,
    apply_pose_deltas_to_camtoworlds,
    apply_pose_deltas_to_viewmats,
    apply_ppisp,
    ppisp_regularization_loss,
    rotation_6d_to_matrix,
)

__all__ = [
    "PPISP",
    "BilateralGrid",
    "CameraOptModule",
    "DeformNetwork",
    "DeformationTable",
    "HexPlaneField",
    "PPISPConfig",
    "apply_bilateral_grid",
    "apply_pose_deltas_to_camtoworlds",
    "apply_pose_deltas_to_viewmats",
    "apply_ppisp",
    "hexplane_regularization",
    "plane_smoothness",
    "ppisp_regularization_loss",
    "rotation_6d_to_matrix",
    "time_l1",
    "time_smoothness",
]
