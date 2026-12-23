# SPDX-FileCopyrightText: Copyright 2024 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Distributed collectives and multi-process launcher matching ``gsplat.distributed``."""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import socket
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.sharding import Mesh


def _require_axis(axis_name: str | None) -> str:
    if axis_name is None:
        raise ValueError(
            "axis_name is required when world_size > 1: it names the jax.shard_map or jax.pmap "
            "axis to communicate over"
        )
    return axis_name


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
    axis_name = _require_axis(axis_name)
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
    axis_name = _require_axis(axis_name)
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
    if world_size == 1:
        return [jnp.asarray(t) for t in tensor_list]
    axis_name = _require_axis(axis_name)
    if not tensor_list:
        return []
    tensors = [jnp.asarray(t) for t in tensor_list]
    n = int(tensors[0].shape[0])
    if any(int(t.shape[0]) != n for t in tensors):
        raise ValueError("All tensors in tensor_list must share the same leading dimension N")
    dtypes = {t.dtype for t in tensors}
    if len(dtypes) > 1:
        return [jax.lax.all_gather(t, axis_name=axis_name, tiled=True) for t in tensors]

    trailing = [t.shape[1:] for t in tensors]
    widths = [math.prod(shape) for shape in trailing]
    packed = jnp.concatenate(
        [t.reshape(n, w) for t, w in zip(tensors, widths, strict=True)], axis=-1
    )
    gathered = jax.lax.all_gather(packed, axis_name=axis_name, tiled=True)
    out = []
    offset = 0
    for shape_tail, w in zip(trailing, widths, strict=True):
        chunk = gathered[:, offset : offset + w].reshape((n * world_size, *shape_tail))
        out.append(chunk)
        offset += w
    return out


def _exchange_single_dtype_variable(
    packed: Array,
    splits_arr: Array,
    out_splits_arr: Array,
    world_size: int,
    axis_name: str,
    cap_chunk: int,
    out_len: int,
) -> Array:
    """Differentiable padded variable-length all-to-all + contiguous compaction."""
    n, total_w = int(packed.shape[0]), int(packed.shape[1])
    starts = jnp.cumsum(splits_arr, dtype=jnp.int32) - splits_arr  # [W]
    local_idx = jnp.arange(cap_chunk, dtype=jnp.int32)[None, :]  # [1, cap_chunk]
    valid_send = local_idx < splits_arr[:, None]  # [W, cap_chunk]
    src_idx = jnp.clip(starts[:, None] + local_idx, 0, max(n - 1, 0))
    gathered_send = (
        packed[src_idx] if n > 0 else jnp.zeros((world_size, cap_chunk, total_w), packed.dtype)
    )
    send_buf = jnp.where(valid_send[:, :, None], gathered_send, jnp.zeros((), dtype=packed.dtype))

    recv_buf = jax.lax.all_to_all(send_buf, axis_name=axis_name, split_axis=0, concat_axis=0)

    out_ends = jnp.cumsum(out_splits_arr, dtype=jnp.int32)  # [W]
    out_starts = out_ends - out_splits_arr  # [W]
    slots = jnp.arange(out_len, dtype=jnp.int32)
    r_idx = jnp.searchsorted(out_ends, slots, side="right")
    in_bounds = r_idx < world_size
    safe_r = jnp.minimum(r_idx, world_size - 1)
    c_idx = slots - out_starts[safe_r]
    in_bounds &= c_idx < cap_chunk
    compacted = recv_buf[safe_r, c_idx]
    return jnp.where(in_bounds[:, None], compacted, jnp.zeros((), dtype=packed.dtype))


def all_to_all_tensor_list(
    world_size: int,
    tensor_list: list[Array],
    splits: Sequence[int | Array],
    output_splits: Sequence[int | Array] | None = None,
    *,
    axis_name: str | None = None,
    max_chunk: int | None = None,
    output_size: int | None = None,
) -> list[Array]:
    """Differentiable variable-length all-to-all over tensors sharing leading dimension ``N``.

    Supports arbitrary per-rank ``splits`` (differentiable through ``jax.lax.all_to_all``):

    - When all ranks share equal static splits and ``output_size`` is omitted, takes a
      zero-padding fast path.
    - Otherwise packs each rank's variable-length chunks into ``[world_size, cap_chunk, W]``,
      exchanges via ``jax.lax.all_to_all``, and compactly gathers valid received rows into
      the prefix ``[0 : sum(output_splits))`` (zero-padded up to ``output_size`` if static
      SPMD shapes exceed a rank's received count).
    - ``splits`` must partition the input rows. ``max_chunk`` must accommodate every
      split and ``output_size`` must accommodate the received rows.
    """
    if world_size == 1:
        return [jnp.asarray(t) for t in tensor_list]
    axis_name = _require_axis(axis_name)
    if len(splits) != world_size:
        raise ValueError(f"Expected {world_size} splits, got {len(splits)}")
    if not tensor_list:
        return []

    tensors = [jnp.asarray(t) for t in tensor_list]
    n = int(tensors[0].shape[0])
    if any(int(t.shape[0]) != n for t in tensors):
        raise ValueError("All tensors in tensor_list must share the same leading dimension N")

    if max_chunk is not None and (max_chunk < 1 or max_chunk * world_size < n):
        raise ValueError("max_chunk is too small to partition the input rows")
    if output_size is not None and output_size < 0:
        raise ValueError("output_size must be non-negative")
    if output_splits is not None and len(output_splits) != world_size:
        raise ValueError(f"Expected {world_size} output_splits, got {len(output_splits)}")

    # Check if we statically know splits and output_splits are uniform equal splits.
    static_splits = (
        [int(s) for s in splits] if all(isinstance(s, (int, np.integer)) for s in splits) else None
    )
    static_out_splits = (
        [int(s) for s in output_splits]
        if (
            output_splits is not None
            and all(isinstance(s, (int, np.integer)) for s in output_splits)
        )
        else None
    )
    equal_fast = (
        max_chunk is None
        and output_size is None
        and n > 0
        and n % world_size == 0
        and static_splits is not None
        and all(s == n // world_size for s in static_splits)
        and (static_out_splits is not None and all(s == n // world_size for s in static_out_splits))
    )

    if max_chunk is not None:
        cap_chunk = max(int(max_chunk), 1)
    elif static_splits is not None and static_out_splits is not None:
        cap_chunk = max(max(static_splits), max(static_out_splits), 1)
    else:
        cap_chunk = max(n, 1)

    if output_size is not None:
        out_len = int(output_size)
    elif static_out_splits is not None:
        out_len = sum(static_out_splits)
    else:
        out_len = world_size * cap_chunk

    if static_splits is not None:
        if min(static_splits) < 0 or sum(static_splits) != n:
            raise ValueError("splits must be non-negative and sum to the input row count")
        if max(static_splits) > cap_chunk:
            raise ValueError("max_chunk is smaller than a split")
    if static_out_splits is not None:
        if min(static_out_splits) < 0 or max(static_out_splits) > cap_chunk:
            raise ValueError("output_splits must be between zero and max_chunk")
        if sum(static_out_splits) > out_len:
            raise ValueError("output_size is smaller than the received row count")

    splits_arr = jnp.asarray(splits, dtype=jnp.int32).reshape(world_size)
    if output_splits is not None:
        out_splits_arr = jnp.asarray(output_splits, dtype=jnp.int32).reshape(world_size)
    else:
        out_splits_arr = jax.lax.all_to_all(
            splits_arr, axis_name=axis_name, split_axis=0, concat_axis=0
        )

    if static_splits is None or (
        static_out_splits is None and (output_splits is not None or output_size is not None)
    ):
        invalid = (
            (jnp.sum(splits_arr) != n)
            | jnp.any((splits_arr < 0) | (splits_arr > cap_chunk))
            | jnp.any((out_splits_arr < 0) | (out_splits_arr > cap_chunk))
            | (jnp.sum(out_splits_arr) > out_len)
        )

        def fail_if_invalid(flag):
            # vmap may evaluate both arms of a batched conditional.
            if flag:
                raise ValueError(
                    "Invalid splits or insufficient max_chunk/output_size for all-to-all"
                )

        # A traced split cannot be checked in Python. Only the error path calls the host.
        jax.lax.cond(invalid, lambda: jax.debug.callback(fail_if_invalid, invalid), lambda: None)

    # Group by dtype if mixed dtypes are supplied; single concatenated collective otherwise.
    dtypes = {t.dtype for t in tensors}
    if len(dtypes) > 1:
        results: list[Array] = []
        for t in tensors:
            tail = t.shape[1:]
            w = math.prod(tail)
            flat = t.reshape(n, w)
            if equal_fast:
                ex = jax.lax.all_to_all(
                    flat.reshape(world_size, n // world_size, w),
                    axis_name=axis_name,
                    split_axis=0,
                    concat_axis=0,
                ).reshape(n, w)
            else:
                ex = _exchange_single_dtype_variable(
                    flat, splits_arr, out_splits_arr, world_size, axis_name, cap_chunk, out_len
                )
            results.append(ex.reshape((ex.shape[0], *tail)))
        return results

    trailing = [t.shape[1:] for t in tensors]
    widths = [math.prod(shape) for shape in trailing]
    packed = jnp.concatenate(
        [t.reshape(n, w) for t, w in zip(tensors, widths, strict=True)], axis=-1
    )
    if equal_fast:
        exchanged = jax.lax.all_to_all(
            packed.reshape(world_size, n // world_size, sum(widths)),
            axis_name=axis_name,
            split_axis=0,
            concat_axis=0,
        ).reshape(n, sum(widths))
    else:
        exchanged = _exchange_single_dtype_variable(
            packed, splits_arr, out_splits_arr, world_size, axis_name, cap_chunk, out_len
        )

    out: list[Array] = []
    offset = 0
    for shape_tail, w in zip(trailing, widths, strict=True):
        out.append(exchanged[:, offset : offset + w].reshape((exchanged.shape[0], *shape_tail)))
        offset += w
    return out


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def initialize_distributed(
    *,
    coordinator_address: str | None = None,
    num_processes: int | None = None,
    process_id: int | None = None,
    local_device_ids: int | Sequence[int] | None = None,
) -> tuple[int, int, int]:
    """Initialize JAX multi-process distributed runtime when cluster env/args are present.

    Returns ``(local_rank, world_rank, world_size)``. Safe no-op in single-process mode.
    """
    env = os.environ
    if num_processes is None:
        for var in ("OMPI_COMM_WORLD_SIZE", "SLURM_NTASKS", "WORLD_SIZE", "JAX_PROCESS_COUNT"):
            if var in env:
                num_processes = int(env[var])
                break
    if process_id is None:
        for var in ("OMPI_COMM_WORLD_RANK", "SLURM_PROCID", "RANK", "JAX_PROCESS_INDEX"):
            if var in env:
                process_id = int(env[var])
                break
    local_rank_env: int | None = None
    for var in ("OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID", "LOCAL_RANK"):
        if var in env:
            local_rank_env = int(env[var])
            break
    if coordinator_address is None:
        coordinator_address = env.get("JAX_COORDINATOR_ADDRESS")
        if coordinator_address is None and "MASTER_ADDR" in env:
            port = env.get("MASTER_PORT", "29500")
            coordinator_address = f"{env['MASTER_ADDR']}:{port}"

    if num_processes is not None and num_processes > 1:
        if process_id is None:
            raise ValueError("process_id must be specified when num_processes > 1")
        if coordinator_address is None:
            coordinator_address = "127.0.0.1:29500"
        if not jax.distributed.is_initialized():
            init_kwargs: dict[str, Any] = {
                "coordinator_address": coordinator_address,
                "num_processes": int(num_processes),
                "process_id": int(process_id),
            }
            if local_device_ids is not None:
                init_kwargs["local_device_ids"] = local_device_ids
            jax.distributed.initialize(**init_kwargs)

    world_size = int(jax.process_count())
    world_rank = int(jax.process_index())
    local_rank = (
        int(local_rank_env)
        if local_rank_env is not None
        else (world_rank % max(int(jax.local_device_count()), 1))
    )
    return local_rank, world_rank, world_size


def create_device_mesh(axis_name: str = "dp", devices: Sequence[Any] | None = None) -> Mesh:
    """Create a 1D JAX ``Mesh`` over all visible devices for ``jax.shard_map``."""
    dev_list = list(jax.devices() if devices is None else devices)
    return Mesh(dev_list, (axis_name,))


def _spawn_worker(
    rank: int,
    num_processes: int,
    coordinator_address: str,
    fn: Callable[..., Any],
    args: Any,
    verbose: bool,
    per_process_device: bool,
) -> None:
    local_dev_ids = [rank] if per_process_device else None
    local_rank, world_rank, world_size = initialize_distributed(
        coordinator_address=coordinator_address,
        num_processes=num_processes,
        process_id=rank,
        local_device_ids=local_dev_ids,
    )
    try:
        if verbose:
            print(
                f"[splatax.distributed] worker local_rank={local_rank} "
                f"world_rank={world_rank}/{world_size} local_devices={jax.local_device_count()}",
                flush=True,
            )
        fn(local_rank, world_rank, world_size, args)
    finally:
        if jax.distributed.is_initialized():
            jax.distributed.shutdown()


def cli(
    fn: Callable[..., Any],
    args: Any,
    verbose: bool = False,
    *,
    num_processes: int | None = None,
    coordinator_address: str | None = None,
    spawn: bool = False,
) -> bool:
    """Launch ``fn(local_rank, world_rank, world_size, args)`` for single- or multi-process JAX.

    - Under external launchers (OMPI / SLURM / ``JAX_COORDINATOR_ADDRESS``), initializes
      ``jax.distributed`` and invokes ``fn`` in the current process.
    - When ``spawn=True`` (or ``num_processes > 1`` without an external launcher), spawns
      local worker processes via ``multiprocessing.get_context("spawn")`` using a free
      localhost coordinator port and terminates children cleanly on ``KeyboardInterrupt``.
    - Otherwise runs in-process (standard JAX single-process multi-device SPMD).
    """
    external_env = any(
        k in os.environ
        for k in ("OMPI_COMM_WORLD_SIZE", "SLURM_NTASKS", "JAX_COORDINATOR_ADDRESS", "WORLD_SIZE")
    )
    if external_env:
        local_rank, world_rank, world_size = initialize_distributed(
            coordinator_address=coordinator_address,
            num_processes=num_processes,
        )
        try:
            if verbose:
                print(
                    f"[splatax.distributed] local_rank={local_rank} world_rank={world_rank} "
                    f"world_size={world_size} local_devices={jax.local_device_count()}",
                    flush=True,
                )
            fn(local_rank, world_rank, world_size, args)
        finally:
            if jax.distributed.is_initialized():
                jax.distributed.shutdown()
        return True

    n_procs = (
        int(num_processes)
        if num_processes is not None
        else (int(jax.local_device_count()) if spawn else 1)
    )
    if (spawn or num_processes is not None) and n_procs > 1:
        coord = coordinator_address or f"127.0.0.1:{_find_free_port()}"
        per_proc_dev = jax.default_backend() == "gpu"
        ctx = mp.get_context("spawn")
        procs = [
            ctx.Process(
                target=_spawn_worker,
                args=(rank, n_procs, coord, fn, args, verbose, per_proc_dev),
            )
            for rank in range(n_procs)
        ]
        try:
            for p in procs:
                p.start()
            for p in procs:
                p.join()
            failed = [p.exitcode for p in procs if p.exitcode != 0]
            if failed:
                raise RuntimeError(f"Distributed worker processes exited with codes {failed}")
        except KeyboardInterrupt:
            for p in procs:
                if p.is_alive():
                    p.terminate()
            for p in procs:
                p.join()
            raise
        return True

    local_rank, world_rank, world_size = initialize_distributed()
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
    "all_gather_tensor_list",
    "all_to_all_int32",
    "all_to_all_tensor_list",
    "cli",
    "create_device_mesh",
    "initialize_distributed",
]
