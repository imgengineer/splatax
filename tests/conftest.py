# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared test markers for optional CUDA and CUTLASS coverage."""

import os

import jax
import pytest

# Tests that call the CLIs must not turn on the persistent compilation cache for the rest of the
# session (it would also write to the user's cache directory).
os.environ.setdefault("SPLATAX_COMPILATION_CACHE", "0")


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
