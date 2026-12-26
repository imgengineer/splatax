# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared test markers for optional CUDA and CUTLASS coverage."""

import os

import jax
import pytest

# Tests that call the CLIs must not turn on the persistent compilation cache for the rest of the
# session (it would also write to the user's cache directory).
os.environ.setdefault("SPLATAX_COMPILATION_CACHE", "0")


@pytest.fixture(autouse=True)
def compilations_end_with_the_test(monkeypatch):
    """Before ``monkeypatch`` restores the environment variable that selects the back end."""
    yield
    from _training import finish_compilations

    finish_compilations()


@pytest.fixture
def no_other_threads(monkeypatch):
    """Training on a GPU without other threads that compile, as on the CPU."""
    from splatax.train import _ahead

    monkeypatch.setattr(_ahead, "_PLATFORMS", ())


@pytest.fixture
def tight_capacities(monkeypatch, no_other_threads):
    """Training arrays without room for further Gaussians on a GPU, as on the CPU."""
    from splatax.train import _checkpoint, _state

    def first_capacity(config, n, step, device):
        return _state.training_capacity(config, n)

    for module in (_state, _checkpoint):
        monkeypatch.setattr(module, "first_capacity", first_capacity)


def pytest_collection_modifyitems(items):
    """Skip optional backend tests once, after pytest has collected them."""
    from splatax._src.backend import cute_available, pallas_available

    has_gpu = jax.default_backend() == "gpu"
    for item in items:
        if item.get_closest_marker("gpu") and not has_gpu:
            item.add_marker(pytest.mark.skip(reason="requires JAX CUDA"))
        elif item.get_closest_marker("cute") and not cute_available():
            item.add_marker(pytest.mark.skip(reason="requires NVIDIA CUTLASS DSL"))
        elif item.get_closest_marker("pallas") and not pallas_available():
            item.add_marker(pytest.mark.skip(reason="requires Pallas Mosaic GPU (sm_90+)"))
