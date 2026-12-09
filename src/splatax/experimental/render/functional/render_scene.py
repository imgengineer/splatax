# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Render dispatcher for the ``experimental`` package."""

from __future__ import annotations

from typing import Any, Optional

from splatax.scene import GaussianInferenceScene

from ..types import RenderReturn
from .gaussian_inference import rasterize_gaussian_inference_scene


def render_scene(
    scene: Any,
    *,
    out: Optional[RenderReturn] = None,
    **request: Any,
) -> RenderReturn:
    """Render a :class:`GaussianInferenceScene` and tag ``metadata['render_path'] = 'inference'``."""
    if not isinstance(scene, GaussianInferenceScene):
        raise TypeError(
            f"render_scene requires a GaussianInferenceScene; got {type(scene).__name__}"
        )
    ret = rasterize_gaussian_inference_scene(scene, out=out, **request)
    ret.metadata["render_path"] = "inference"
    return ret


__all__ = ["render_scene"]
