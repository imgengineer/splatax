# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Invisible Gaussians that fill arrays up to a capacity."""

from __future__ import annotations

from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import numpy as np

from ..gaussians import Gaussians
from ._ops_common import _array_device, _is_gaussians, _put_on_device, find_gaussians

_Params = TypeVar("_Params")

#: Far away and transparent. Fields that are not listed are zero.
_INVISIBLE = {
    "means": 1e12,
    "quats": (1.0, 0.0, 0.0, 0.0),
    "log_scales": -10.0,
    "logit_opacities": -100.0,
}


def bucket_capacity(n: int, *, min_size: int = 1024, step: int | None = None) -> int:
    """Number of rows to :func:`pad` the arrays of ``n`` Gaussians to.

    Most numbers of Gaussians share a capacity with their neighbors, so that a compiled training
    step rarely has to be compiled again.

    Args:
        n: Number of Gaussians.
        min_size: Smallest capacity.
        step: Distance between two capacities. ``None`` selects powers of two, and above 524,288
            also three sizes in between, so that at most 20 % of the rows are unused.
    """
    if step is not None and step > 0:
        return max(min_size, -(-n // step) * step)
    if n <= max(min_size, 1):
        return max(min_size, 1)
    capacity = 1 << (n - 1).bit_length()
    if n > 524_288:
        quarter = capacity >> 3
        capacity = -(-n // quarter) * quarter
    return max(min_size, capacity)


def pad(params: _Params, opt_state: Any, capacity: int) -> tuple[_Params, Any]:
    """Append invisible Gaussians until there are ``capacity``.

    The projection leaves them out, and an optimizer that only updates the visible Gaussians, such
    as :func:`splatax.optim.selective_adam`, never changes them. A strategy must not see them::

        params, opt_state, stats = unpad((params, opt_state, stats), n)
        params, opt_state, stats, _ = strategy.refine(step, params, opt_state, stats, key)
        n = params.num_gaussians
        params, (opt_state, stats) = pad(params, (opt_state, stats), bucket_capacity(n))

    Args:
        params: :class:`~splatax.Gaussians`, or a pytree that contains them and other arrays with
            one row per Gaussian, which are padded with zeros.
        opt_state: State of an Optax optimizer of ``params``, or any other pytree. Arrays are
            padded with zeros, and scalars stay as they are.
        capacity: Number of rows of the new arrays.

    Returns:
        New parameters and new optimizer state.
    """
    find_gaussians(params)

    def zeros(x: Any) -> Any:
        if jnp.ndim(x) == 0:
            return x
        return _put_on_device(resized(np.asarray(x), capacity), _array_device(x))

    def padded(x: Any) -> Any:
        if not _is_gaussians(x):
            return zeros(x)
        device = _array_device(x.means)
        return jax.tree.map(lambda a: _put_on_device(a, device), resized_gaussians(x, capacity))

    return jax.tree.map(padded, params, is_leaf=_is_gaussians), jax.tree.map(zeros, opt_state)


def unpad(tree: _Params, num_gaussians: int) -> _Params:
    """The first ``num_gaussians`` rows of all arrays, which undoes :func:`pad`.

    Args:
        tree: Any pytree of arrays with one row per Gaussian. Scalars stay as they are.
        num_gaussians: Number of rows to keep.

    Returns:
        The same pytree with NumPy arrays, which need no compilation for a new number of rows.
    """
    return jax.tree.map(lambda x: np.asarray(x)[:num_gaussians] if jnp.ndim(x) else x, tree)


def resized(x: np.ndarray, capacity: int, fill: Any = 0.0) -> np.ndarray:
    """A copy of ``x`` with ``capacity`` rows."""
    out = np.empty((capacity, *x.shape[1:]), dtype=x.dtype)
    n = min(capacity, x.shape[0])
    out[:n] = x[:n]
    out[n:] = fill
    return out


def resized_gaussians(gaussians: Gaussians, capacity: int) -> Gaussians:
    """A copy of ``gaussians`` with ``capacity`` rows, in NumPy arrays."""
    arrays = {
        name: resized(np.asarray(x), capacity, _INVISIBLE.get(name, 0.0))
        for name, x in vars(gaussians).items()
        if x is not None
    }
    return Gaussians(**arrays)
