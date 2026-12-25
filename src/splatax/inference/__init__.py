# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Fast rendering of fixed Gaussians."""

from ._pack import PackedGaussians, pack
from ._render import InferenceOutput, render

__all__ = ["InferenceOutput", "PackedGaussians", "pack", "render"]
