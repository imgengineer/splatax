"""Varying-manual-axes (VMA) typing for the Pallas and CuTe ``custom_vjp`` operators.

Inside ``jax.shard_map(check_vma=True)`` every value records the mesh axes it varies over.
Mosaic GPU kernel outputs record none, even when computed from per-device data, which
breaks the operators in two ways:

* A backward rule returns cotangents without the varying axes of their primal inputs,
  and JAX rejects them.
* A forward output is typed as identical on every device. Where it meets a varying value,
  for example in ``all_to_all`` under ``rasterization(distributed=True)``, JAX inserts an
  implicit ``pvary``, whose transpose sums the cotangents over the devices.

The wrappers below give each operator the typing JAX uses for ordinary primitives, as
``splatax.kernels._common`` does for CuTe ``cutlass_call``: outputs vary over the union of
the inputs' varying axes, and each cotangent gets exactly the varying axes of its primal
input. A cotangent is summed with ``jax.lax.psum`` over the axes it varies over but its
input does not (the transpose of the implicit ``pvary``), for example for a background
color shared by all devices. ``jax.lax.pcast(..., to="varying")`` changes only the type.
When no input varies, which includes every call outside ``shard_map``, the wrappers add
nothing to the traced program. Kernel launches inside an operator keep untyped values,
because Mosaic GPU kernels do not accept references to varying arrays.

The CuTe operators use the same wrappers. ``splatax.kernels._common`` types the outputs of
``cutlass_call`` like those of an ordinary primitive, but a backward kernel still returns a
per-device cotangent for an input that is identical on every device, such as replicated
Gaussians or a shared background. The wrappers add the ``psum`` that such a cotangent needs.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import jax
import numpy as np
from jax import Array
from jax.custom_derivatives import CustomVJPPrimal


def _axes(x: Array) -> frozenset:
    return jax.typeof(x).mat.varying


def _vary(x: Array, axes: frozenset) -> Array:
    missing = axes - _axes(x)
    return jax.lax.pcast(x, tuple(missing), to="varying") if missing else x


def _array_args(args: tuple[Any, ...]) -> list[Array]:
    # Forward rules registered with ``symbolic_zeros=True`` receive ``CustomVJPPrimal``s.
    # A NumPy constant passed as a differentiable argument, such as a captured index array,
    # arrives as an ``np.ndarray``. It must still be counted, so that the tags recorded by
    # ``vma_fwd`` line up with the cotangents returned to ``vma_bwd``.
    values = (a.value if isinstance(a, CustomVJPPrimal) else a for a in args)
    return [v for v in values if isinstance(v, (jax.Array, np.ndarray))]


def _union(arrays: list[Array]) -> frozenset:
    return frozenset().union(*map(_axes, arrays))


def vary_outputs(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Type the outputs of a primal function as varying like the union of its array inputs."""

    @functools.wraps(fn)
    def wrapped(*args: Any) -> Any:
        axes = _union(_array_args(args))
        out = fn(*args)
        return jax.tree.map(lambda o: _vary(o, axes), out) if axes else out

    return wrapped


def vma_fwd(fwd: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a forward rule: type its outputs like ``vary_outputs`` and record input axes.

    The differentiable arguments must be exactly the array arguments, in order; the
    ``nondiff_argnums`` arguments are static Python values.
    """

    @functools.wraps(fwd)
    def wrapped(*args: Any) -> Any:
        arrays = _array_args(args)
        axes = _union(arrays)
        out, res = fwd(*args)
        if not axes:
            return out, (res, None)
        out = jax.tree.map(lambda o: _vary(o, axes), out)
        # One zero-size residual per array input carries its varying axes to ``vma_bwd``.
        return out, (res, tuple(a.reshape(-1)[:0] for a in arrays))

    return wrapped


def vma_bwd(bwd: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a backward rule paired with ``vma_fwd`` to type each cotangent like its input."""

    @functools.wraps(bwd)
    def wrapped(*args: Any) -> Any:
        *nondiff, (res, tags), cts = args
        grads = bwd(*nondiff, res, cts)
        if tags is None:
            return grads
        axes = _union(list(tags))

        def _match(g: Array, tag: Array) -> Array:
            # A kernel output depends on every input, so it varies over all input axes.
            g = _vary(g, axes)
            extra = axes - _axes(tag)
            return jax.lax.psum(g, tuple(extra)) if extra else g

        return tuple(None if g is None else _match(g, t) for g, t in zip(grads, tags, strict=True))

    return wrapped
