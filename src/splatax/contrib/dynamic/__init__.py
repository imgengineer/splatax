# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Dynamic 4D Gaussian Splatting (HexPlane + DeformNetwork + DynamicStrategy)."""

from .deformation import DeformationTable, DeformNetwork
from .hexplane import HexPlaneField
from .regulation import (
    hexplane_regularization,
    plane_smoothness,
    time_l1,
    time_smoothness,
)
from .strategy import DynamicStrategy

__all__ = [
    "DeformNetwork",
    "DeformationTable",
    "DynamicStrategy",
    "HexPlaneField",
    "hexplane_regularization",
    "plane_smoothness",
    "time_l1",
    "time_smoothness",
]
