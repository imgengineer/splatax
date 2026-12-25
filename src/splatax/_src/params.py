# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Access to parameters that may be held in Flax NNX variables."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from flax import nnx
from jax import Array


def _unwrap_array(value: Any) -> Array:
    """Return a JAX array from an ``nnx.Variable`` or array-like value."""
    if isinstance(value, nnx.Variable):
        return jnp.asarray(value.get_value())
    return jnp.asarray(value)
