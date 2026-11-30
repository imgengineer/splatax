"""Distributed collective helpers matching gsplat.distributed using JAX collectives."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
from jax import Array


def all_gather_int32(
    world_size: int,
    value: int | Array,
    device=None,
    *,
    axis_name: str | None = None,
) -> list[int] | list[Array]:
    """Gather an int32 scalar across devices (single-device passthrough when world_size==1)."""
    del device
    if world_size == 1:
        return [value]
    if axis_name is None:
        return [value] * world_size
    gathered = jax.lax.all_gather(jnp.asarray(value, dtype=jnp.int32), axis_name=axis_name)
    return [gathered[i] for i in range(world_size)]


def all_to_all_int32(
    world_size: int,
    values: Sequence[int | Array],
    device=None,
    *,
    axis_name: str | None = None,
) -> list[int] | list[Array]:
    """All-to-all exchange of int32 scalars across devices."""
    del device
    if len(values) != world_size:
        raise ValueError(f"Expected {world_size} values, got {len(values)}")
    if world_size == 1:
        return [values[0]]
    if axis_name is None:
        return list(values)
    stacked = jnp.asarray(values, dtype=jnp.int32)
    exchanged = jax.lax.all_to_all(stacked, axis_name=axis_name, split_axis=0, concat_axis=0)
    return [exchanged[i] for i in range(world_size)]


def all_gather_tensor_list(
    world_size: int,
    tensor_list: list[Array],
    *,
    axis_name: str | None = None,
) -> list[Array]:
    """Differentiable all-gather over a list of tensors sharing leading dimension N."""
    if world_size == 1 or axis_name is None:
        return [jnp.asarray(t) for t in tensor_list]
    if not tensor_list:
        return []
    n = tensor_list[0].shape[0]
    trailing = [t.shape[1:] for t in tensor_list]
    widths = [int(t.size // max(n, 1)) for t in tensor_list]
    packed = jnp.concatenate([t.reshape(n, w) for t, w in zip(tensor_list, widths)], axis=-1)
    gathered = jax.lax.all_gather(packed, axis_name=axis_name, tiled=True)
    out = []
    offset = 0
    for shape_tail, w in zip(trailing, widths):
        chunk = gathered[:, offset : offset + w].reshape((n * world_size, *shape_tail))
        out.append(chunk)
        offset += w
    return out


def all_to_all_tensor_list(
    world_size: int,
    tensor_list: list[Array],
    splits: Sequence[int | Array],
    output_splits: Sequence[int | Array] | None = None,
    *,
    axis_name: str | None = None,
) -> list[Array]:
    """Differentiable all-to-all over a list of tensors split along axis 0."""
    del output_splits
    if world_size == 1 or axis_name is None:
        return [jnp.asarray(t) for t in tensor_list]
    if len(splits) != world_size:
        raise ValueError(f"Expected {world_size} splits, got {len(splits)}")
    if not tensor_list:
        return []
    n = tensor_list[0].shape[0]
    trailing = [t.shape[1:] for t in tensor_list]
    widths = [int(t.size // max(n, 1)) for t in tensor_list]
    packed = jnp.concatenate([t.reshape(n, w) for t, w in zip(tensor_list, widths)], axis=-1)
    # JAX's lax.all_to_all requires equal splits along axis 0.
    exchanged = jax.lax.all_to_all(
        packed.reshape(world_size, n // world_size, -1),
        axis_name=axis_name,
        split_axis=0,
        concat_axis=0,
    ).reshape(-1, sum(widths))
    out = []
    offset = 0
    for shape_tail, w in zip(trailing, widths):
        out.append(exchanged[:, offset : offset + w].reshape((-1, *shape_tail)))
        offset += w
    return out


def cli(fn: Callable[..., Any], args: Any, verbose: bool = False) -> bool:
    """Launch `fn(local_rank, world_rank, world_size, args)` for single/multi-process JAX."""
    world_size = jax.process_count()
    world_rank = jax.process_index()
    local_rank = world_rank % max(jax.local_device_count(), 1)
    if verbose:
        print(
            f"[splatax.distributed] local_rank={local_rank} world_rank={world_rank} "
            f"world_size={world_size} local_devices={jax.local_device_count()}",
            flush=True,
        )
    fn(local_rank, world_rank, world_size, args)
    return True


__all__ = [
    "all_gather_int32",
    "all_to_all_int32",
    "all_gather_tensor_list",
    "all_to_all_tensor_list",
    "cli",
]
