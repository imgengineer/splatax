# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""SfM-free Gaussian initialization utilities matching gsplat.init_utils."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array


def multi_frame_depth_unprojection(
    images: Array,
    depths: Array,
    masks: Array,
    poses: Array,
    intrinsics: Array,
    max_points: int | None = None,
    *,
    key: Array | None = None,
) -> tuple[Array, Array]:
    """Unproject masked metric z-depth frames into a world-space colored point cloud.

    images: (N, H, W, 3) uint8 or float32
    depths: (N, H, W) metric z-depth (<= 0 excluded)
    masks: (N, H, W) include mask (!= 0 kept)
    poses: (N, 4, 4) camera-to-world matrices
    intrinsics: (N, 3, 3) pinhole K matrices
    Returns (xyz: (P, 3) float32, rgb: (P, 3) float32).
    """
    images_np = np.asarray(images)
    depths_np = np.asarray(depths, dtype=np.float32)
    masks_np = np.asarray(masks)
    poses_np = np.asarray(poses, dtype=np.float32)
    Ks_np = np.asarray(intrinsics, dtype=np.float32)

    n = images_np.shape[0]
    if not (
        depths_np.shape[0] == n
        and masks_np.shape[0] == n
        and poses_np.shape[0] == n
        and Ks_np.shape[0] == n
    ):
        raise ValueError("All inputs must share the same leading frame count N")

    height, width = depths_np.shape[1], depths_np.shape[2]
    v_grid, u_grid = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )

    all_xyz: list[np.ndarray] = []
    all_rgb: list[np.ndarray] = []
    for i in range(n):
        valid = (masks_np[i] != 0) & (depths_np[i] > 0.0)
        if not np.any(valid):
            continue
        d = depths_np[i][valid]
        u = u_grid[valid]
        v = v_grid[valid]
        K = Ks_np[i]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        xc = (u - cx) * d / fx
        yc = (v - cy) * d / fy
        zc = d
        pts_cam = np.stack([xc, yc, zc, np.ones_like(zc)], axis=-1)
        pts_world = (pts_cam @ poses_np[i].T)[:, :3]
        rgb = images_np[i][valid].astype(np.float32)
        if images_np.dtype == np.uint8:
            rgb = rgb / 255.0
        all_xyz.append(pts_world.astype(np.float32))
        all_rgb.append(rgb.astype(np.float32))

    if not all_xyz:
        return jnp.zeros((0, 3), dtype=jnp.float32), jnp.zeros((0, 3), dtype=jnp.float32)

    xyz = jnp.asarray(np.concatenate(all_xyz, axis=0), dtype=jnp.float32)
    rgb = jnp.asarray(np.concatenate(all_rgb, axis=0), dtype=jnp.float32)
    if max_points is not None and xyz.shape[0] > max_points:
        rng_key = jax.random.key(0) if key is None else key
        idx = jax.random.permutation(rng_key, xyz.shape[0])[:max_points]
        xyz = xyz[idx]
        rgb = rgb[idx]
    return xyz, rgb


def knn_scale_init(
    xyz: Array,
    k: int = 3,
    eps: float = 1e-7,
    chunk_size: int = 1024,
) -> Array:
    """Exact Euclidean kNN log RMS scale initialization: (N, 3) -> (N,)."""
    n = int(xyz.shape[0])
    if n <= k:
        raise ValueError(f"Number of points ({n}) must be greater than k ({k})")

    # Fast O(N log N) host KD-tree path when not under JAX tracing: zero GPU peak VRAM.
    if not isinstance(xyz, jax.core.Tracer):
        try:
            from scipy.spatial import cKDTree

            pts_np = np.asarray(xyz, dtype=np.float32)
            tree = cKDTree(pts_np)
            dists, _ = tree.query(pts_np, k=k + 1, workers=-1)
            knn_d = np.asarray(dists[:, 1:], dtype=np.float64)
            rms = np.sqrt(np.mean(knn_d * knn_d, axis=-1))
            out_np = np.log(np.maximum(rms, float(eps))).astype(np.float32)
            return jnp.asarray(out_np, dtype=jnp.float32)
        except Exception:
            pass

    xyz_j = jnp.asarray(xyz, dtype=jnp.float32)
    # Bound pairwise matrix to <= ~16 MB per chunk so GPU fallback never spikes VRAM.
    eff_chunk = max(1, min(int(chunk_size), max(64, 4_000_000 // max(n, 1))))
    pts_norm2 = jnp.sum(xyz_j * xyz_j, axis=-1)

    @jax.jit
    def _chunk_knn(chunk: Array, all_pts: Array, all_norm2: Array) -> Array:
        c_norm2 = jnp.sum(chunk * chunk, axis=-1, keepdims=True)
        dist2 = jnp.maximum(c_norm2 + all_norm2[None, :] - 2.0 * (chunk @ all_pts.T), 0.0)
        neg_top, _ = jax.lax.top_k(-dist2, k + 1)
        knn_dist2 = jnp.maximum(-neg_top[:, 1:], 0.0)
        rms = jnp.sqrt(jnp.mean(knn_dist2, axis=-1))
        return jnp.log(jnp.maximum(rms, eps))

    chunks = []
    for start in range(0, n, eff_chunk):
        end = min(start + eff_chunk, n)
        chunks.append(_chunk_knn(xyz_j[start:end], xyz_j, pts_norm2))
    return jnp.concatenate(chunks, axis=0)


__all__ = ["knn_scale_init", "multi_frame_depth_unprojection"]
