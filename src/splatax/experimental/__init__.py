# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

from . import render

__all__ = [
    "GaussianInferenceRenderer",
    "GaussianInferenceScene",
    "RenderReturn",
    "rasterize_gaussian_inference_scene",
    "render",
    "render_scene",
]


def __getattr__(name: str):
    if name == "GaussianInferenceScene":
        from splatax.scene import GaussianInferenceScene

        return GaussianInferenceScene
    if name == "GaussianInferenceRenderer":
        from .render.components import GaussianInferenceRenderer

        return GaussianInferenceRenderer
    if name in {"RenderReturn", "rasterize_gaussian_inference_scene", "render_scene"}:
        return getattr(render, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
