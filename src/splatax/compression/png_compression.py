# SPDX-FileCopyrightText: Copyright 2024-2026 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""PNG + K-means compression for 3D Gaussian Splats."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array
from PIL import Image

from splatax.compression.sort import sort_splats
from splatax.utils import inverse_log_transform, log_transform


def _unwrap(v: Any) -> Array:
    if isinstance(v, nnx.Variable):
        return jnp.asarray(v.get_value())
    return jnp.asarray(v)


def _dtype_name(arr: Array) -> str:
    return np.dtype(arr.dtype).name


def _resolve_jnp_dtype(name: str):
    return getattr(jnp, name)


@dataclass
class PngCompression:
    """Quantization + spatial sorting + PNG/K-means compression for Gaussian splats.

    Compresses ``means`` as split 16-bit PNGs (after ``log_transform``),
    ``scales``/``quats``/``opacities``/``sh0`` as 8-bit PNGs, ``shN`` via
    K-means quantization, and any additional keys as compressed NPZ files.
    """

    use_sort: bool = True
    verbose: bool = True

    def _get_compress_fn(self, param_name: str) -> Callable:
        compress_fn_map: dict[str, Callable[..., Any]] = {
            "means": _compress_png_16bit,
            "scales": _compress_png,
            "quats": _compress_png,
            "opacities": _compress_png,
            "sh0": _compress_png,
            "shN": _compress_kmeans,
        }
        return compress_fn_map.get(param_name, _compress_npz)

    def _get_decompress_fn(self, param_name: str) -> Callable:
        decompress_fn_map = {
            "means": _decompress_png_16bit,
            "scales": _decompress_png,
            "quats": _decompress_png,
            "opacities": _decompress_png,
            "sh0": _decompress_png,
            "shN": _decompress_kmeans,
        }
        return decompress_fn_map.get(param_name, _decompress_npz)

    def compress(self, compress_dir: str, splats: dict[str, Any]) -> None:
        """Compress ``splats`` dictionary into ``compress_dir``."""
        os.makedirs(compress_dir, exist_ok=True)
        work: dict[str, Array] = {k: _unwrap(v) for k, v in splats.items()}

        work["means"] = log_transform(work["means"])
        q = work["quats"]
        q_norm = jnp.maximum(jnp.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
        work["quats"] = q / q_norm

        n_gs = int(work["means"].shape[0])
        n_sidelen = int(n_gs**0.5)
        n_crop = n_gs - n_sidelen**2
        if n_crop != 0:
            work = _crop_n_splats(work, n_crop)
            if self.verbose:
                print(f"Warning: Number of Gaussians was not square. Removed {n_crop} Gaussians.")

        if self.use_sort and n_sidelen > 0:
            work = sort_splats(work, verbose=self.verbose)

        meta: dict[str, Any] = {}
        for param_name, arr in work.items():
            compress_fn = self._get_compress_fn(param_name)
            meta[param_name] = compress_fn(
                compress_dir,
                param_name,
                arr,
                n_sidelen=n_sidelen,
                verbose=self.verbose,
            )

        with open(os.path.join(compress_dir, "meta.json"), "w") as f:
            json.dump(meta, f)

    def decompress(self, compress_dir: str) -> dict[str, Array]:
        """Decompress splats from ``compress_dir``."""
        with open(os.path.join(compress_dir, "meta.json"), "r") as f:
            meta = json.load(f)

        splats: dict[str, Array] = {}
        for param_name, param_meta in meta.items():
            decompress_fn = self._get_decompress_fn(param_name)
            splats[param_name] = decompress_fn(compress_dir, param_name, param_meta)

        if "means" in splats:
            splats["means"] = inverse_log_transform(splats["means"])
        return splats


def _crop_n_splats(splats: dict[str, Array], n_crop: int) -> dict[str, Array]:
    opacities = splats["opacities"]
    keep_indices = jnp.argsort(-opacities)[:-n_crop]
    return {k: v[keep_indices] for k, v in splats.items()}


def _save_png(path: str, img: np.ndarray) -> None:
    if img.ndim == 3 and img.shape[-1] == 1:
        img = img[..., 0]
    Image.fromarray(img).save(path, format="PNG")


def _load_png(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im)


def _compress_png(
    compress_dir: str, param_name: str, params: Array, n_sidelen: int, **kwargs
) -> dict[str, Any]:
    del kwargs
    if params.size == 0:
        return {"shape": list(params.shape), "dtype": _dtype_name(params)}

    grid = np.asarray(params, dtype=np.float32).reshape((n_sidelen, n_sidelen, -1))
    mins = np.min(grid, axis=(0, 1))
    maxs = np.max(grid, axis=(0, 1))
    span = np.where(maxs == mins, 1.0, maxs - mins)
    img_norm = np.clip((grid - mins) / span, 0.0, 1.0)
    img = np.round(img_norm * 255.0).astype(np.uint8)
    _save_png(os.path.join(compress_dir, f"{param_name}.png"), img)
    return {
        "shape": list(params.shape),
        "dtype": _dtype_name(params),
        "mins": mins.tolist(),
        "maxs": maxs.tolist(),
    }


def _decompress_png(compress_dir: str, param_name: str, meta: dict[str, Any]) -> Array:
    if not all(meta["shape"]):
        return jnp.zeros(meta["shape"], dtype=_resolve_jnp_dtype(meta["dtype"]))

    img = _load_png(os.path.join(compress_dir, f"{param_name}.png"))
    img_norm = img.astype(np.float32) / 255.0
    if img_norm.ndim == 2:
        img_norm = img_norm[..., None]
    mins = np.asarray(meta["mins"], dtype=np.float32)
    maxs = np.asarray(meta["maxs"], dtype=np.float32)
    grid = img_norm * (maxs - mins) + mins
    return jnp.asarray(grid.reshape(meta["shape"]), dtype=_resolve_jnp_dtype(meta["dtype"]))


def _compress_png_16bit(
    compress_dir: str, param_name: str, params: Array, n_sidelen: int, **kwargs
) -> dict[str, Any]:
    del kwargs
    if params.size == 0:
        return {"shape": list(params.shape), "dtype": _dtype_name(params)}

    grid = np.asarray(params, dtype=np.float32).reshape((n_sidelen, n_sidelen, -1))
    mins = np.min(grid, axis=(0, 1))
    maxs = np.max(grid, axis=(0, 1))
    span = np.where(maxs == mins, 1.0, maxs - mins)
    img_norm = np.clip((grid - mins) / span, 0.0, 1.0)
    img = np.round(img_norm * 65535.0).astype(np.uint16)

    img_l = (img & 0xFF).astype(np.uint8)
    img_u = ((img >> 8) & 0xFF).astype(np.uint8)
    _save_png(os.path.join(compress_dir, f"{param_name}_l.png"), img_l)
    _save_png(os.path.join(compress_dir, f"{param_name}_u.png"), img_u)
    return {
        "shape": list(params.shape),
        "dtype": _dtype_name(params),
        "mins": mins.tolist(),
        "maxs": maxs.tolist(),
    }


def _decompress_png_16bit(compress_dir: str, param_name: str, meta: dict[str, Any]) -> Array:
    if not all(meta["shape"]):
        return jnp.zeros(meta["shape"], dtype=_resolve_jnp_dtype(meta["dtype"]))

    img_l = _load_png(os.path.join(compress_dir, f"{param_name}_l.png")).astype(np.uint16)
    img_u = _load_png(os.path.join(compress_dir, f"{param_name}_u.png")).astype(np.uint16)
    img = (img_u << 8) + img_l
    img_norm = img.astype(np.float32) / 65535.0
    if img_norm.ndim == 2:
        img_norm = img_norm[..., None]
    mins = np.asarray(meta["mins"], dtype=np.float32)
    maxs = np.asarray(meta["maxs"], dtype=np.float32)
    grid = img_norm * (maxs - mins) + mins
    return jnp.asarray(grid.reshape(meta["shape"]), dtype=_resolve_jnp_dtype(meta["dtype"]))


def _compress_npz(compress_dir: str, param_name: str, params: Array, **kwargs) -> dict[str, Any]:
    del kwargs
    save_fp = os.path.join(compress_dir, f"{param_name}.npz")
    os.makedirs(os.path.dirname(save_fp), exist_ok=True)
    np.savez_compressed(save_fp, arr=np.asarray(params))
    return {"shape": list(params.shape), "dtype": _dtype_name(params)}


def _decompress_npz(compress_dir: str, param_name: str, meta: dict[str, Any]) -> Array:
    arr = np.load(os.path.join(compress_dir, f"{param_name}.npz"))["arr"]
    return jnp.asarray(arr.reshape(meta["shape"]), dtype=_resolve_jnp_dtype(meta["dtype"]))


def _fit_kmeans(
    x: np.ndarray,
    n_clusters: int,
    max_iter: int = 15,
    seed: int = 0,
    max_work_bytes: int = 16 * 1024 * 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Memory-bounded Mini-Batch L1 (Manhattan) K-means using ``scipy.spatial.distance.cdist``.

    Avoids materializing 3D ``(B, K, D)`` broadcast tensors (which previously exceeded
    1.5 GB for SH3 ``D=45`` on million-point scenes): ``cdist`` computes Manhattan
    distances directly in C with O(pts_chunk * cent_chunk) peak working memory bounded
    by ``max_work_bytes`` (default 16 MiB).
    """
    from scipy.spatial.distance import cdist

    x = np.ascontiguousarray(x, dtype=np.float32)
    n_samples, dim = x.shape
    k = min(int(n_clusters), n_samples)
    if k == n_samples:
        return np.arange(n_samples, dtype=np.uint16), x.copy()

    rng = np.random.default_rng(seed)
    init_idx = rng.choice(n_samples, size=k, replace=False)
    centroids = np.ascontiguousarray(x[init_idx].copy(), dtype=np.float32)

    # cdist returns float64 (8 bytes/entry); keep (pts_chunk * cent_chunk * 8) <= max_work_bytes.
    pts_chunk = min(n_samples, 512)
    cent_chunk = max(1, min(k, max_work_bytes // max(8 * pts_chunk, 1)))
    batch_size = min(n_samples, max(pts_chunk * 8, 4096))

    def _assign(pts: np.ndarray) -> np.ndarray:
        n_pts = pts.shape[0]
        labels_out = np.empty(n_pts, dtype=np.int32)
        for p0 in range(0, n_pts, pts_chunk):
            p1 = min(p0 + pts_chunk, n_pts)
            p_blk = pts[p0:p1]
            best_dist = np.full(p1 - p0, np.inf, dtype=np.float64)
            best_lbl = np.zeros(p1 - p0, dtype=np.int32)
            for c0 in range(0, k, cent_chunk):
                c_slice = centroids[c0 : c0 + cent_chunk]
                # L1 (Manhattan) distance in C with zero 3D [B, K, D] allocation
                dists = cdist(p_blk, c_slice, metric="cityblock")
                local_idx = np.argmin(dists, axis=1)
                local_min = dists[np.arange(p1 - p0), local_idx]
                better = local_min < best_dist
                best_dist = np.where(better, local_min, best_dist)
                best_lbl = np.where(better, c0 + local_idx, best_lbl)
            labels_out[p0:p1] = best_lbl
        return labels_out

    # Sculley online Mini-Batch K-means updates preserve unvisited centroids on large N
    running_counts = np.zeros(k, dtype=np.float64)
    for _ in range(max_iter):
        if n_samples > batch_size:
            b_idx = rng.choice(n_samples, size=batch_size, replace=False)
            pts = x[b_idx]
        else:
            pts = x
        lbls = _assign(pts)
        counts = np.bincount(lbls, minlength=k).astype(np.float64)
        non_empty = counts > 0
        if np.any(non_empty):
            sums = np.zeros((k, dim), dtype=np.float64)
            np.add.at(sums, lbls, pts)
            running_counts[non_empty] += counts[non_empty]
            eta = (counts[non_empty] / running_counts[non_empty])[:, None]
            batch_means = sums[non_empty] / counts[non_empty, None]
            centroids[non_empty] = ((1.0 - eta) * centroids[non_empty] + eta * batch_means).astype(
                np.float32
            )

    # Final full assignment in bounded memory chunks
    labels = np.empty(n_samples, dtype=np.int32)
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        labels[start:end] = _assign(x[start:end])
    return labels.astype(np.uint16), centroids


def _compress_kmeans(
    compress_dir: str,
    param_name: str,
    params: Array,
    n_clusters: int = 65536,
    quantization: int = 6,
    eps: float = 1e-6,
    verbose: bool = True,
    **kwargs,
) -> dict[str, Any]:
    del verbose, kwargs
    if params.size == 0:
        return {"shape": list(params.shape), "dtype": _dtype_name(params)}

    x = np.asarray(params, dtype=np.float32).reshape(params.shape[0], -1)
    k = min(int(n_clusters), x.shape[0], 65535)
    labels, centroids = _fit_kmeans(x, n_clusters=k)

    mins = float(np.min(centroids))
    maxs = float(np.max(centroids))
    span = maxs - mins
    if span <= eps:
        centroids_norm = np.zeros_like(centroids, dtype=np.float32)
    else:
        centroids_norm = np.clip((centroids - mins) / span, 0.0, 1.0)
    centroids_quant = np.round(centroids_norm * ((1 << quantization) - 1)).astype(np.uint8)

    np.savez_compressed(
        os.path.join(compress_dir, f"{param_name}.npz"),
        centroids=centroids_quant,
        labels=labels.astype(np.uint16),
    )
    return {
        "shape": list(params.shape),
        "dtype": _dtype_name(params),
        "mins": mins,
        "maxs": maxs,
        "quantization": quantization,
    }


def _decompress_kmeans(compress_dir: str, param_name: str, meta: dict[str, Any], **kwargs) -> Array:
    del kwargs
    if not all(meta["shape"]):
        return jnp.zeros(meta["shape"], dtype=_resolve_jnp_dtype(meta["dtype"]))

    npz_dict = np.load(os.path.join(compress_dir, f"{param_name}.npz"))
    centroids_quant = npz_dict["centroids"]
    labels = npz_dict["labels"]

    centroids_norm = centroids_quant.astype(np.float32) / float(
        (1 << int(meta["quantization"])) - 1
    )
    mins = float(meta["mins"])
    maxs = float(meta["maxs"])
    centroids = centroids_norm * (maxs - mins) + mins
    params = centroids[labels].reshape(meta["shape"])
    return jnp.asarray(params, dtype=_resolve_jnp_dtype(meta["dtype"]))


__all__ = ["PngCompression"]
