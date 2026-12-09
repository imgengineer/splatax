# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility subpackage mirroring `gsplat.cuda.*` import paths."""

from . import _constants, _lidar, _math, _wrapper

__all__ = ["_constants", "_lidar", "_math", "_wrapper"]
