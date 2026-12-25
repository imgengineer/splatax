# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Optax gradient transformations for Gaussians."""

from ._selective_adam import SelectiveAdamState, selective_adam

__all__ = ["SelectiveAdamState", "selective_adam"]
