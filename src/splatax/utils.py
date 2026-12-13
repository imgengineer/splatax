# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""General geometry, depth, and serialization helpers matching gsplat.utils."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jax.numpy as jnp
from flax import nnx
from jax import Array

from ._constants import SH_C0
from ._math import _quat_to_rotmat, _safe_normalize


def _unwrap_array(value: Any) -> Array:
    """Return a JAX array from an ``nnx.Variable`` or array-like value."""
    if isinstance(value, nnx.Variable):
        return jnp.asarray(value.get_value())
    return jnp.asarray(value)


def normalized_quat_to_rotmat(quat: Array) -> Array:
    """Convert unit wxyz quaternions [..., 4] to rotation matrices [..., 3, 3]."""
    return _quat_to_rotmat(quat)


def log_transform(x: Array) -> Array:
    """Symmetric log compression ``sign(x) * log1p(|x|)``."""
    return jnp.sign(x) * jnp.log1p(jnp.abs(x))


def inverse_log_transform(y: Array) -> Array:
    """Inverse of log_transform: ``sign(y) * expm1(|y|)``."""
    return jnp.sign(y) * jnp.expm1(jnp.abs(y))


def depth_to_points(
    depths: Array,
    camtoworlds: Array,
    Ks: Array,
    z_depth: bool = True,
) -> Array:
    """Convert depth maps [..., H, W, 1] to 3D world points [..., H, W, 3].

    Uses pixel centers (+0.5) matching gsplat.utils.depth_to_points.
    """
    depths = jnp.asarray(depths)
    camtoworlds = jnp.asarray(camtoworlds, dtype=depths.dtype)
    Ks = jnp.asarray(Ks, dtype=depths.dtype)
    if depths.shape[-1] != 1:
        raise ValueError(f"depths must have trailing dim 1, got {depths.shape}")
    height, width = depths.shape[-3], depths.shape[-2]
    dtype = depths.dtype

    xs = jnp.arange(width, dtype=dtype) + 0.5
    ys = jnp.arange(height, dtype=dtype) + 0.5
    grid_x, grid_y = jnp.meshgrid(xs, ys, indexing="xy")  # [H, W]

    fx = Ks[..., 0, 0][..., None, None]
    fy = Ks[..., 1, 1][..., None, None]
    cx = Ks[..., 0, 2][..., None, None]
    cy = Ks[..., 1, 2][..., None, None]

    dirs_cam = jnp.stack(
        [
            (grid_x - cx) / fx,
            (grid_y - cy) / fy,
            jnp.ones_like(grid_x + cx - cx),
        ],
        axis=-1,
    )  # [..., H, W, 3]

    rot = camtoworlds[..., :3, :3]  # [..., 3, 3]
    trans = camtoworlds[..., :3, 3]  # [..., 3]
    dirs_world = jnp.einsum("...ij,...hwj->...hwi", rot, dirs_cam)
    if not z_depth:
        dirs_world = _safe_normalize(dirs_world)
    return trans[..., None, None, :] + depths * dirs_world


def depth_to_normal(
    depths: Array,
    camtoworlds: Array,
    Ks: Array,
    z_depth: bool = True,
) -> Array:
    """Convert depth maps [..., H, W, 1] to unit surface normals [..., H, W, 3].

    Central finite differences on unprojected points with 1-pixel zero border.
    """
    points = depth_to_points(depths, camtoworlds, Ks, z_depth=z_depth)
    normals = jnp.zeros_like(points)
    if points.shape[-3] < 3 or points.shape[-2] < 3:
        return normals
    dx = points[..., 2:, 1:-1, :] - points[..., :-2, 1:-1, :]
    dy = points[..., 1:-1, 2:, :] - points[..., 1:-1, :-2, :]
    inner = _safe_normalize(jnp.cross(dx, dy, axis=-1))
    return normals.at[..., 1:-1, 1:-1, :].set(inner)


def get_projection_matrix(
    znear: float,
    zfar: float,
    fovX: float,
    fovY: float,
    device=None,
) -> Array:
    """OpenGL/3DGS perspective projection matrix mapping z in [znear, zfar] -> [0, 1]."""
    del device
    tan_half_fov_y = math.tan(fovY / 2.0)
    tan_half_fov_x = math.tan(fovX / 2.0)
    return jnp.array(
        [
            [1.0 / tan_half_fov_x, 0.0, 0.0, 0.0],
            [0.0, 1.0 / tan_half_fov_y, 0.0, 0.0],
            [0.0, 0.0, zfar / (zfar - znear), -(zfar * znear) / (zfar - znear)],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=jnp.float32,
    )


def save_ply(
    splats: Mapping[str, Array],
    dir: str | Path,
    colors: Array | None = None,
) -> None:
    """Deprecated legacy PLY saver matching gsplat.utils.save_ply.

    Prefer ``export_splats(..., format="ply")``.
    """
    warnings.warn(
        "save_ply is deprecated; use export_splats(..., format='ply') instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    from .exporter import export_splats

    def _val(x):
        return x.get_value() if hasattr(x, "get_value") else x

    means = jnp.asarray(_val(splats["means"]), dtype=jnp.float32)
    scales = jnp.asarray(_val(splats["scales"]), dtype=jnp.float32)
    quats = jnp.asarray(_val(splats["quats"]), dtype=jnp.float32)
    opacities = jnp.asarray(_val(splats["opacities"]), dtype=jnp.float32).reshape(-1)
    if colors is not None:
        sh0 = ((jnp.asarray(colors, dtype=jnp.float32) - 0.5) / SH_C0)[:, None, :]
        shN = jnp.zeros((means.shape[0], 0, 3), dtype=jnp.float32)
    else:
        sh0 = jnp.asarray(_val(splats["sh0"]), dtype=jnp.float32)
        shN = (
            jnp.asarray(_val(splats["shN"]), dtype=jnp.float32)
            if "shN" in splats
            else jnp.zeros((means.shape[0], 0, 3), dtype=jnp.float32)
        )
    out_path = Path(dir)
    if out_path.suffix.lower() != ".ply":
        out_path.mkdir(parents=True, exist_ok=True)
        out_path = out_path / "point_cloud.ply"
    export_splats(means, scales, quats, opacities, sh0, shN, format="ply", save_to=str(out_path))


__all__ = [
    "depth_to_normal",
    "depth_to_points",
    "get_projection_matrix",
    "inverse_log_transform",
    "log_transform",
    "normalized_quat_to_rotmat",
    "save_ply",
]
