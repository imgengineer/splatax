# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""splatax: differentiable Gaussian splatting in JAX."""

from . import (
    cameras,
    data,
    densify,
    geometry,
    inference,
    io,
    losses,
    metrics,
    nn,
    ops,
    optim,
    sensors,
    train,
)
from .cameras import Cameras
from .gaussians import ActivatedGaussians, Gaussians
from .rendering import RenderConfig, RenderOutput, render
from .version import __version__

__all__ = [
    "ActivatedGaussians",
    "Cameras",
    "Gaussians",
    "RenderConfig",
    "RenderOutput",
    "__version__",
    "cameras",
    "data",
    "densify",
    "geometry",
    "inference",
    "io",
    "losses",
    "metrics",
    "nn",
    "ops",
    "optim",
    "render",
    "sensors",
    "train",
]
