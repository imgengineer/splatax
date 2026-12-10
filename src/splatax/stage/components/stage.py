# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from splatax.scene import GaussianScene


class Stage:
    """Orchestrates :class:`GaussianScene` instances and their render functions.

    Pairs each scene with a render function and dispatches ``render(scene_id, **kwargs)``,
    passing ``splats=scene.splats`` as a keyword argument.
    """

    def __init__(self) -> None:
        self._scenes: dict[str, tuple[GaussianScene, Callable]] = {}

    def add_scene(self, scene: GaussianScene, render_fn: Callable) -> None:
        """Register a scene and its render function, keyed by ``scene.id``."""
        if scene.id in self._scenes:
            raise ValueError(f"Scene {scene.id!r} already registered on this Stage")
        self._scenes[scene.id] = (scene, render_fn)

    def scene_ids(self) -> list[str]:
        """Return the ids of all registered scenes."""
        return list(self._scenes.keys())

    def get_scene(self, scene_id: str) -> GaussianScene:
        """Return the registered :class:`GaussianScene` for ``scene_id``."""
        if scene_id not in self._scenes:
            raise KeyError(
                f"Scene {scene_id!r} not registered; available: {list(self._scenes.keys())}"
            )
        return self._scenes[scene_id][0]

    def render(self, scene_id: str, **kwargs: Any) -> Any:
        """Render a scene by id via ``render_fn(splats=scene.splats, **kwargs)``."""
        if scene_id not in self._scenes:
            raise KeyError(
                f"Scene {scene_id!r} not registered; available: {list(self._scenes.keys())}"
            )
        scene, fn = self._scenes[scene_id]
        return fn(splats=scene.splats, **kwargs)


__all__ = ["Stage"]
