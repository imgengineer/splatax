# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""General geometry, depth, and serialization helpers matching gsplat.utils."""

from __future__ import annotations

import math
import os
import stat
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
    dirs_world = jnp.einsum("...ij,...hwj->...hwi", rot, dirs_cam, precision="highest")
    if not z_depth:
        dirs_world = _safe_normalize(dirs_world)
    return trans[..., None, None, :] + depths * dirs_world


def depth_to_normal_cam(depths: Array, Ks: Array) -> Array:
    """Convert z-depth maps [..., H, W, 1] directly to camera-space unit normals [..., H, W, 3].

    Mathematically identical to ``depth_to_normal(depths, I_4x4, Ks, z_depth=True)`` without
    materializing the unprojected ``[..., H, W, 3]`` point cloud or world-space GEMM.
    """
    depths = jnp.asarray(depths)
    Ks = jnp.asarray(Ks, dtype=depths.dtype)
    if depths.shape[-1] != 1:
        raise ValueError(f"depths must have trailing dim 1, got {depths.shape}")
    height, width = depths.shape[-3], depths.shape[-2]
    dtype = depths.dtype
    normals = jnp.zeros((*depths.shape[:-1], 3), dtype=dtype)
    if height < 3 or width < 3:
        return normals

    d = depths[..., 0]  # [..., H, W]
    d_dn = d[..., 2:, 1:-1]
    d_up = d[..., :-2, 1:-1]
    d_rt = d[..., 1:-1, 2:]
    d_lt = d[..., 1:-1, :-2]
    dd_y = d_dn - d_up
    s_y = d_dn + d_up
    dd_x = d_rt - d_lt
    s_x = d_rt + d_lt

    inv_fx = (1.0 / Ks[..., 0, 0])[..., None, None]
    inv_fy = (1.0 / Ks[..., 1, 1])[..., None, None]
    cx = Ks[..., 0, 2][..., None, None]
    cy = Ks[..., 1, 2][..., None, None]

    xs = jnp.arange(1, width - 1, dtype=dtype) + 0.5  # [W-2]
    ys = jnp.arange(1, height - 1, dtype=dtype) + 0.5  # [H-2]
    u = (xs - cx) * inv_fx  # [..., 1, W-2]
    v = (ys[:, None] - cy) * inv_fy  # [..., H-2, 1]

    # Exact central-difference cross product dx x dy in camera space:
    # dx = (u * dd_y, v * dd_y + inv_fy * s_y, dd_y)
    # dy = (u * dd_x + inv_fx * s_x, v * dd_x, dd_x)
    c_x = inv_fy * s_y * dd_x
    c_y = inv_fx * s_x * dd_y
    c_z = -(u * c_x + v * c_y + (inv_fx * inv_fy) * s_x * s_y)
    inner = _safe_normalize(jnp.stack([c_x, c_y, c_z], axis=-1))
    return normals.at[..., 1:-1, 1:-1, :].set(inner)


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


_CACHE_OFF_VALUES = frozenset({"0", "false", "off", "no"})


def enable_compilation_cache(
    cache_dir: str | os.PathLike[str] | None = None,
    *,
    min_compile_time_secs: float = 0.02,
) -> str | None:
    """Turn on JAX's persistent compilation cache for this process.

    A training run compiles splatax's fused kernels again for every capacity bucket it passes
    through (about ten in a 30k-step run, about 1.5 s each). With the cache, later runs on the
    same machine load those executables from disk instead: on Mip-NeRF 360 garden the
    ``default`` configuration took 88 s instead of 107 s for 30k steps with a warm cache. The
    ``splatax-train`` command calls this at startup.

    Returns the cache directory in use, or ``None`` when the cache stays off. It stays off when
    the environment variable ``SPLATAX_COMPILATION_CACHE`` is ``0``, ``false``, ``off`` or
    ``no``. A directory that is already configured (``JAX_COMPILATION_CACHE_DIR`` or
    ``jax_compilation_cache_dir``) is kept. Otherwise the cache goes to ``cache_dir`` or to
    ``$XDG_CACHE_HOME/splatax/jax`` (``~/.cache/splatax/jax`` by default), created with mode
    ``0o700``. JAX runs executables loaded from the cache as they are, so a directory that
    other users can write to is refused with a warning.

    ``min_compile_time_secs`` sets ``jax_persistent_cache_min_compile_time_secs`` (JAX's default of
    1 s would skip most kernels) unless ``JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS`` is set. The
    cache grows with the distinct compilations, not with the runs; to cap it, set
    ``JAX_COMPILATION_CACHE_MAX_SIZE`` and install ``filelock``, which JAX's evicting cache needs.
    Call this before the first compilation; a cache JAX already checked in this process is reset
    so the setting applies.
    """
    import jax
    from jax.experimental.compilation_cache import compilation_cache as jax_cc

    if os.environ.get("SPLATAX_COMPILATION_CACHE", "").strip().lower() in _CACHE_OFF_VALUES:
        return None
    path = jax.config.jax_compilation_cache_dir
    if not path:
        if cache_dir is None:
            base = os.environ.get("XDG_CACHE_HOME") or os.path.join("~", ".cache")
            cache_dir = os.path.join(base, "splatax", "jax")
        p = Path(cache_dir).expanduser()
        p.mkdir(mode=0o700, parents=True, exist_ok=True)
        if p.stat().st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            warnings.warn(
                f"Not using {p} as the JAX compilation cache: other users can write to it.",
                stacklevel=2,
            )
            return None
        path = str(p)
        jax_cc.set_cache_dir(path)
    if "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS" not in os.environ:
        jax.config.update(
            "jax_persistent_cache_min_compile_time_secs", float(min_compile_time_secs)
        )
    jax_cc.reset_cache()
    return str(path)


__all__ = [
    "depth_to_normal",
    "depth_to_points",
    "enable_compilation_cache",
    "get_projection_matrix",
    "inverse_log_transform",
    "log_transform",
    "normalized_quat_to_rotmat",
    "save_ply",
]
