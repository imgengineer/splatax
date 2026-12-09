# SPDX-FileCopyrightText: Copyright 2024-2026 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Spatial sorting of Gaussian splats onto a 2D coherent grid for PNG compression."""

from __future__ import annotations

from typing import Dict

import jax.numpy as jnp
import numpy as np
from jax import Array

from ..exporter import sort_centers


def sort_splats(splats: Dict[str, Array], verbose: bool = True) -> Dict[str, Array]:
    """Sort splats onto a spatially coherent 2D grid.

    Uses Morton-curve spatial ordering folded onto a serpentine 2D grid so
    neighboring pixels in the compressed PNG hold spatially nearby splats.
    """
    del verbose
    means = jnp.asarray(splats["means"])
    n_gs = int(means.shape[0])
    n_sidelen = int(n_gs**0.5)
    assert n_sidelen**2 == n_gs, "Must be a perfect square"

    order = np.asarray(sort_centers(means, np.arange(n_gs)), dtype=np.int64)
    # Fold into a serpentine (boustrophedon) 2D grid to keep row boundaries coherent
    grid_order = order.reshape(n_sidelen, n_sidelen)
    grid_order[1::2] = grid_order[1::2, ::-1]
    sorted_indices = jnp.asarray(grid_order.reshape(-1), dtype=jnp.int32)

    return {k: jnp.asarray(v)[sorted_indices] for k, v in splats.items()}


__all__ = ["sort_splats"]
