# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared render API types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from jax import Array


@dataclass
class RenderReturn:
    """Container returned by render surface entry points."""

    frame: Array
    metadata: dict[str, Any] = field(default_factory=dict)


__all__ = ["RenderReturn"]
