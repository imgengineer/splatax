# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility shim mirroring `gsplat.cuda._wrapper`."""

from splatax._ops import *  # noqa: F403
from splatax._ops import __all__ as _ops_all

__all__ = sorted(set(_ops_all) | {"create_camera_model"})
