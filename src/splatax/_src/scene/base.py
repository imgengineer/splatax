# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array


def _idx_dtype() -> Any:
    """Return index integer dtype matching ``jax_enable_x64``."""
    return jnp.int64 if jax.config.jax_enable_x64 else jnp.int32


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
        """Non-empty string that identifies the scene.

        A :class:`~splatax.stage.Stage` registers scenes under this identifier. Assigning a
        value that is not a non-empty string raises ``ValueError``.
        """
        return self._id

    @id.setter
    def id(self, value: str) -> None:
        if not isinstance(value, str) or not value:
            raise ValueError("Scene id must be a non-empty string")
        self._id = value

    @abstractmethod
    def put(self, name: str, component: Any) -> None:
        """Add a named component to the scene."""

    @abstractmethod
    def get(self, component: str) -> object:
        """Return a component from the scene."""

    # -- Topology hooks (no-op defaults) --

    def on_duplicate(self, sel: Array) -> None:
        """Handle the duplication of the Gaussians at the indices ``sel``.

        Called after copies of the rows ``sel`` have been appended, in that order, to the end
        of the splat arrays. The default implementation does nothing.
        """

    def on_split(self, sel: Array, rest: Array) -> None:
        """Handle the split of the Gaussians at the indices ``sel``.

        Called after the splat arrays have been rebuilt as the rows ``rest``, followed by the
        first and then the second child of every row in ``sel``, each block in the order of
        ``sel``. The default implementation does nothing.
        """

    def on_remove(self, remove_mask: Array) -> None:
        """Handle the removal of the Gaussians where ``remove_mask`` is ``True``.

        ``remove_mask`` is a boolean array with one entry per Gaussian before the removal.
        The default implementation does nothing.
        """

    def on_relocate(self, dead_indices: Array, sampled_indices: Array) -> None:
        """Handle an MCMC relocation of the Gaussians at the indices ``dead_indices``.

        Called after row ``dead_indices[i]`` of the splat arrays has received a copy of row
        ``sampled_indices[i]``; the number of Gaussians is unchanged. The default
        implementation does nothing.
        """

    def on_sample_add(self, sampled_indices: Array) -> None:
        """Handle the MCMC addition of copies of the Gaussians at ``sampled_indices``.

        Called after copies of the rows ``sampled_indices`` have been appended, in that order,
        to the end of the splat arrays. The default implementation does nothing.
        """

    def on_permute(self, order: Array) -> None:
        """Handle a reordering of the Gaussians in which new row ``i`` is old row ``order[i]``.

        The strategies and the trainer of splatax do not call this hook. The default
        implementation does nothing.
        """


__all__ = ["Scene"]
