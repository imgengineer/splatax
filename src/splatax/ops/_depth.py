# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Points and normals of depth images."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from .._src.backend import use_pallas
from .._src.cameras import Cameras
from .._src.ops.depth import depth_to_normal, depth_to_points as _depth_to_points, invert_poses


def depth_to_points(depth: Array, cameras: Cameras, *, ray_depth: bool = False) -> Array:
    """World-space points that depth images show.

    Args:
        depth: Depths, ``(..., C, H, W, 1)``.
        cameras: Pinhole cameras. Distortion is not removed.
        ray_depth: Whether ``depth`` is the distance along each ray instead of the ``z``
            coordinate.

    Returns:
        Points, ``(..., C, H, W, 3)``.
    """
    camtoworlds = invert_poses(jnp.asarray(cameras.viewmats))
    return _depth_to_points(depth, camtoworlds, cameras.Ks, z_depth=not ray_depth)


def depth_to_normals(depth: Array, cameras: Cameras, *, ray_depth: bool = False) -> Array:
    """World-space normals of the surfaces that depth images show.

    They follow from central differences between the points of neighboring pixels, and are zero at
    the border of the image.

    Args:
        depth: Depths, ``(..., C, H, W, 1)``.
        cameras: Pinhole cameras. Distortion is not removed.
        ray_depth: Whether ``depth`` is the distance along each ray instead of the ``z``
            coordinate.

    Returns:
        Unit vectors, ``(..., C, H, W, 3)``.
    """
    depth = jnp.asarray(depth)
    camtoworlds, Ks = invert_poses(jnp.asarray(cameras.viewmats)), jnp.asarray(cameras.Ks)
    if use_pallas(depth.dtype) and not ray_depth:
        from .._src.pallas.post_process import depth_to_normal_pallas

        return depth_to_normal_pallas(depth, camtoworlds, Ks)
    return depth_to_normal(depth, camtoworlds, Ks, z_depth=not ray_depth)
