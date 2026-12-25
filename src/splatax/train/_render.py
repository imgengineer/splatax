# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Render settings of training steps and evaluations."""

from __future__ import annotations

from .._src.cameras import Cameras
from ..densify import DefaultStrategy
from ..rendering._config import DepthMode, RenderConfig
from ._config import TrainConfig


def render_config(
    config: TrainConfig,
    cameras: Cameras,
    sh_degree: int,
    *,
    depth: DepthMode | None = None,
    geometry: bool = False,
    max_intersections: int | None = None,
) -> RenderConfig:
    """Settings that render ``cameras`` with the method of ``config``.

    ``geometry`` asks for the normals and the depth distortion of the 2DGS losses.
    """
    method = config.method
    if not cameras.is_plain_pinhole:
        if method == "2dgs":
            raise ValueError("method='2dgs' needs pinhole cameras without distortion")
        method = "3dgut"
    near, far = (0.2, 200.0) if method == "2dgs" else (0.01, 1e10)
    strategy = config.strategy
    return RenderConfig(
        method=method,
        sh_degree=sh_degree,
        depth=depth,
        normals=geometry,
        distortion=geometry,
        near=near if config.near is None else config.near,
        far=far if config.far is None else config.far,
        antialiased=config.antialiased,
        tile_size=config.tile_size,
        max_intersections=max_intersections,
        absgrad=isinstance(strategy, DefaultStrategy) and strategy.absgrad,
        deterministic=config.deterministic,
    )
