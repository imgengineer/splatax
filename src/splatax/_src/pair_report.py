# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""The number of (tile, Gaussian) pairs, which the host learns while the program is still running.

JAX returns all results of a program when it ends. To read a flag then takes the host up to 200 us:
it waits for the program, sends a copy, and waits for that. So a kernel writes the number to pinned
memory of the host as soon as it is known, before the Gaussians are rasterized.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import threading
import time
from collections.abc import Callable, Iterator
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

#: Calls that can wait for their reports at the same time
_NUM_SLOTS = 1024

_tracing = threading.local()


@contextlib.contextmanager
def reports_pairs(address: Array | None) -> Iterator[None]:
    """While tracing, let the kernels report the pairs to the :class:`Slot` with this address."""
    before, _tracing.address = getattr(_tracing, "address", None), address
    try:
        yield
    finally:
        _tracing.address = before


def report_pairs(pair_count: Array, required: Array) -> Array:
    """``pair_count``, which is only ready after ``required`` has been reported, if asked for."""
    address = getattr(_tracing, "address", None)
    if address is None:
        return pair_count
    from .pallas._pair_report import write_to_host_pallas

    return write_to_host_pallas(pair_count, required, address)


class Slot(NamedTuple):
    """64 bits of pinned host memory. A report has the pairs in its lower half and 1 in the upper."""

    memory: ctypes.c_uint64
    address: Array  # Both halves, on the device, because a copy would delay each call.


class PairReports:
    """Slots for programs that are running. Each belongs to one call until its report arrives."""

    #: Shape and type of ``Slot.address``
    ADDRESS = jax.ShapeDtypeStruct((2,), jnp.uint32)

    def __init__(self) -> None:
        pinned = jax.sharding.make_single_device_sharding(
            jax.local_devices()[0], memory_kind="pinned_host"
        )
        self._memory = jax.device_put(np.zeros(2 * _NUM_SLOTS, np.uint32), pinned)
        first = self._memory.unsafe_buffer_pointer()
        self._unused = iter(range(first, first + 8 * _NUM_SLOTS, 8))
        self._free: list[Slot] = []

    def take(self) -> Slot:
        try:
            slot = self._free.pop()
        except IndexError:
            address = next(self._unused)
            halves = np.array([address & 0xFFFFFFFF, address >> 32], np.uint32)
            slot = Slot(ctypes.c_uint64.from_address(address), jnp.asarray(halves))
        slot.memory.value = 0
        return slot

    def wait(self, slot: Slot, has_ended: Callable[[], bool]) -> int | None:
        """The pairs that the program reports, or ``None`` if it has ended without a report."""
        start = time.perf_counter()
        while True:
            is_over = has_ended()  # before the last look at the slot
            report = slot.memory.value
            if report or is_over:
                self._free.append(slot)
                return report & 0xFFFFFFFF if report else None
            # Mostly 0.1 to 0.3 ms. Other threads can go on meanwhile.
            time.sleep(0.0 if time.perf_counter() - start < 2e-3 else 5e-5)


@functools.cache
def pair_reports() -> PairReports:
    return PairReports()
