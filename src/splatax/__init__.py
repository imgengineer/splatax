# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""splatax: differentiable Gaussian splatting in JAX."""

from . import data, densify, geometry, io, losses, metrics, nn, optim, sensors, train
from ._src.rendering.gaussians_2d import rasterization_2dgs
from ._src.rendering.gaussians_3d import rasterization
from .version import __version__

__all__ = [
    "__version__",
    "data",
    "densify",
    "geometry",
    "io",
    "losses",
    "metrics",
    "nn",
    "optim",
    "rasterization",
    "rasterization_2dgs",
    "sensors",
    "train",
]
