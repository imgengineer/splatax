# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Points and surface normals of depth maps."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ..numerics import _safe_normalize


def invert_poses(m: Array) -> Array:
    """Inverse of ``[..., 4, 4]`` matrices by cofactors.

    Unlike ``jnp.linalg.inv``, it calls no solver library, which would split the CUDA graph of a
    compiled training step.
    """
    m00, m01, m02, m03 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2], m[..., 0, 3]
    m10, m11, m12, m13 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2], m[..., 1, 3]
    m20, m21, m22, m23 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2], m[..., 2, 3]
    m30, m31, m32, m33 = m[..., 3, 0], m[..., 3, 1], m[..., 3, 2], m[..., 3, 3]

    # 2x2 sub-determinants of rows (2, 3) and rows (0, 1)
    s0 = m00 * m11 - m10 * m01
    s1 = m00 * m12 - m10 * m02
    s2 = m00 * m13 - m10 * m03
    s3 = m01 * m12 - m11 * m02
    s4 = m01 * m13 - m11 * m03
    s5 = m02 * m13 - m12 * m03

    c5 = m22 * m33 - m32 * m23
    c4 = m21 * m33 - m31 * m23
    c3 = m21 * m32 - m31 * m22
    c2 = m20 * m33 - m30 * m23
    c1 = m20 * m32 - m30 * m22
    c0 = m20 * m31 - m30 * m21

    inv_det = 1.0 / (s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0)

    r0 = jnp.stack(
        [
            (m11 * c5 - m12 * c4 + m13 * c3) * inv_det,
            (-m01 * c5 + m02 * c4 - m03 * c3) * inv_det,
            (m31 * s5 - m32 * s4 + m33 * s3) * inv_det,
            (-m21 * s5 + m22 * s4 - m23 * s3) * inv_det,
        ],
        axis=-1,
    )
    r1 = jnp.stack(
        [
            (-m10 * c5 + m12 * c2 - m13 * c1) * inv_det,
            (m00 * c5 - m02 * c2 + m03 * c1) * inv_det,
            (-m30 * s5 + m32 * s2 - m33 * s1) * inv_det,
            (m20 * s5 - m22 * s2 + m23 * s1) * inv_det,
        ],
        axis=-1,
    )
    r2 = jnp.stack(
        [
            (m10 * c4 - m11 * c2 + m13 * c0) * inv_det,
            (-m00 * c4 + m01 * c2 - m03 * c0) * inv_det,
            (m30 * s4 - m31 * s2 + m33 * s0) * inv_det,
            (-m20 * s4 + m21 * s2 - m23 * s0) * inv_det,
        ],
        axis=-1,
    )
    r3 = jnp.stack(
        [
            (-m10 * c3 + m11 * c1 - m12 * c0) * inv_det,
            (m00 * c3 - m01 * c1 + m02 * c0) * inv_det,
            (-m30 * s3 + m31 * s1 - m32 * s0) * inv_det,
            (m20 * s3 - m21 * s1 + m22 * s0) * inv_det,
        ],
        axis=-1,
    )
    return jnp.stack([r0, r1, r2, r3], axis=-2)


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
