# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Differentiable rendering of Gaussians."""

from ._config import RenderConfig, RenderInfo, RenderOutput
from ._render import render

__all__ = ["RenderConfig", "RenderInfo", "RenderOutput", "render"]
