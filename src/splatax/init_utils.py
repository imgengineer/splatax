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
    """Chunked exact Euclidean kNN log RMS scale initialization: (N, 3) -> (N,)."""
    xyz = jnp.asarray(xyz, dtype=jnp.float32)
    n = xyz.shape[0]
    if n <= k:
        raise ValueError(f"Number of points ({n}) must be greater than k ({k})")

    @jax.jit
    def _chunk_knn(chunk: Array, all_pts: Array) -> Array:
        # Pairwise squared Euclidean distances: ||a - b||^2
        diff = chunk[:, None, :] - all_pts[None, :, :]
        dist2 = jnp.sum(diff * diff, axis=-1)
        # top_k largest on negated dist2 yields k+1 smallest squared distances
        neg_top, _ = jax.lax.top_k(-dist2, k + 1)
        knn_dist2 = jnp.maximum(-neg_top[:, 1:], 0.0)
        rms = jnp.sqrt(jnp.mean(knn_dist2, axis=-1))
        return jnp.log(jnp.maximum(rms, eps))

    chunks = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunks.append(_chunk_knn(xyz[start:end], xyz))
    return jnp.concatenate(chunks, axis=0)


__all__ = ["multi_frame_depth_unprojection", "knn_scale_init"]
