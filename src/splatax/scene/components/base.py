# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from abc import ABC, abstractmethod

from jax import Array


class Scene(ABC):
    """Minimal base interface for scene-like containers.

    Subclasses pass a non-empty string ``id`` uniquely identifying the scene
    on a :class:`~splatax.stage.Stage`, and may override topology hooks called
    by strategy ops when Gaussians are added, removed, or relocated.
    """

    def __init__(self, id: str) -> None:
        self.id = id

    @property
    def id(self) -> str:
        return self._id

    @id.setter
    def id(self, value: str) -> None:
        if not isinstance(value, str) or not value:
            raise ValueError("Scene id must be a non-empty string")
        self._id = value

    @abstractmethod
    def put(self, name: str, component: object) -> None:
        """Add a named component to the scene."""

    @abstractmethod
    def get(self, component: str) -> object:
        """Return a component from the scene."""

    # -- Topology hooks (no-op defaults) --

    def on_duplicate(self, sel: Array) -> None:
        pass

    def on_split(self, sel: Array, rest: Array) -> None:
        pass

    def on_remove(self, remove_mask: Array) -> None:
        pass

    def on_relocate(self, dead_indices: Array, sampled_indices: Array) -> None:
        pass

    def on_sample_add(self, sampled_indices: Array) -> None:
        pass

    def on_permute(self, order: Array) -> None:
        pass


__all__ = ["Scene"]
