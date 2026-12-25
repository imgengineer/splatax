# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""World-space camera and point-cloud normalization utilities."""

from __future__ import annotations

import numpy as np


def similarity_from_cameras(
    c2w: np.ndarray,
    strict_scaling: bool = False,
    center_method: str = "focus",
) -> np.ndarray:
    """Compute a 4x4 similarity transform normalizing OpenCV ``c2w`` cameras.

    Rotates cameras so ``+z`` aligns with the estimated up axis, recenters at
    the focus point (or median pose), and rescales by the inverse median (or
    maximum) camera distance.

    Args:
        c2w: ``(N, 4, 4)`` camera-to-world matrices in OpenCV convention.
        strict_scaling: If True, normalize by max distance instead of median.
        center_method: ``"focus"`` (closest point to origin along camera rays)
            or ``"poses"`` (median of camera translations).

    Returns:
        ``(4, 4)`` float64 similarity transformation matrix.
    """
    c2w = np.asarray(c2w, dtype=np.float64)
    t = c2w[:, :3, 3]
    R = c2w[:, :3, :3]

    # (1) Estimate world up axis by averaging camera up vectors (-y in OpenCV)
    ups = np.sum(R * np.array([0.0, -1.0, 0.0]), axis=-1)
    world_up = np.mean(ups, axis=0)
    norm_up = np.linalg.norm(world_up)
    if norm_up > 1e-12:
        world_up = world_up / norm_up
    else:
        world_up = np.array([0.0, -1.0, 0.0])

    up_camspace = np.array([0.0, -1.0, 0.0])
    c = float((up_camspace * world_up).sum())
    cross = np.cross(world_up, up_camspace)
    skew = np.array(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ],
        dtype=np.float64,
    )
    if c > -1.0 + 1e-12:
        R_align = np.eye(3) + skew + (skew @ skew) / (1.0 + c)
    else:
        R_align = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

    R = R_align @ R
    fwds = np.sum(R * np.array([0.0, 0.0, 1.0]), axis=-1)
    t = (R_align @ t[..., None])[..., 0]

    # (2) Recenter the scene
    if center_method == "focus":
        nearest = t + (fwds * -t).sum(-1)[:, None] * fwds
        translate = -np.median(nearest, axis=0)
    elif center_method == "poses":
        translate = -np.median(t, axis=0)
    else:
        raise ValueError(f"Unknown center_method {center_method!r}")

    transform = np.eye(4, dtype=np.float64)
    transform[:3, 3] = translate
    transform[:3, :3] = R_align

    # (3) Rescale the scene using camera distances
    scale_fn = np.max if strict_scaling else np.median
    denom = float(scale_fn(np.linalg.norm(t + translate, axis=-1)))
    scale = 1.0 / denom if denom > 1e-12 else 1.0
    transform[:3, :] *= scale

    return transform


def align_principal_axes(point_cloud: np.ndarray) -> np.ndarray:
    """Compute a 4x4 SE(3) transform aligning point-cloud principal axes."""
    pts = np.asarray(point_cloud, dtype=np.float64)
    centroid = np.median(pts, axis=0)
    translated = pts - centroid
    covariance = np.cov(translated, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    # Sort descending so the z-axis has the smallest variance.
    sort_indices = eigenvalues.argsort()[::-1]
    eigenvectors = eigenvectors[:, sort_indices]
    if np.linalg.det(eigenvectors) < 0:
        eigenvectors[:, 0] *= -1.0

    rotation = eigenvectors.T
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = -rotation @ centroid
    return transform


def transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Transform ``(N, 3)`` points with a ``(4, 4)`` affine/similarity matrix."""
    if matrix.shape != (4, 4):
        raise ValueError(f"Expected (4, 4) matrix, got {matrix.shape}")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) points, got {points.shape}")
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def transform_cameras(matrix: np.ndarray, camtoworlds: np.ndarray) -> np.ndarray:
    """Transform ``(N, 4, 4)`` camera-to-world matrices by a 4x4 similarity."""
    if matrix.shape != (4, 4):
        raise ValueError(f"Expected (4, 4) matrix, got {matrix.shape}")
    if camtoworlds.ndim != 3 or camtoworlds.shape[1:] != (4, 4):
        raise ValueError(f"Expected (N, 4, 4) camtoworlds, got {camtoworlds.shape}")
    out = np.einsum("nij,ki->nkj", camtoworlds, matrix)
    scaling = np.linalg.norm(out[:, 0, :3], axis=1)
    out[:, :3, :3] = out[:, :3, :3] / np.maximum(scaling[:, None, None], 1e-12)
    return out


def normalize(
    camtoworlds: np.ndarray,
    points: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray]:
    """Normalize cameras (and optional points) via similarity + PCA alignment."""
    T1 = similarity_from_cameras(camtoworlds)
    camtoworlds = transform_cameras(T1, camtoworlds)
    if points is not None:
        points = transform_points(T1, points)
        T2 = align_principal_axes(points)
        camtoworlds = transform_cameras(T2, camtoworlds)
        points = transform_points(T2, points)
        return camtoworlds, points, T2 @ T1
    return camtoworlds, T1


__all__ = [
    "align_principal_axes",
    "normalize",
    "similarity_from_cameras",
    "transform_cameras",
    "transform_points",
]
