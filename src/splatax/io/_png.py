# SPDX-FileCopyrightText: Copyright 2024-2026 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""PNG and K-means compression of Gaussians."""

from __future__ import annotations

import json
import math
import os
import warnings
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from PIL import Image

from ..gaussians import Gaussians
from ._ply import sort_centers


def _log_transform(x: Array) -> Array:
    """Symmetric log compression ``sign(x) * log1p(|x|)``."""
    return jnp.sign(x) * jnp.log1p(jnp.abs(x))


def _inverse_log_transform(y: Array) -> Array:
    """Inverse of :func:`_log_transform`: ``sign(y) * expm1(|y|)``."""
    return jnp.sign(y) * jnp.expm1(jnp.abs(y))


def _dtype_name(arr: Array) -> str:
    return np.dtype(arr.dtype).name


def _resolve_jnp_dtype(name: str):
    return getattr(jnp, name)


#: Fields of :class:`~splatax.Gaussians` and the names of their files.
_FILE_NAMES = {
    "means": "means",
    "log_scales": "scales",
    "quats": "quats",
    "logit_opacities": "opacities",
    "sh0": "sh0",
    "shN": "shN",
}


def save_png(
    directory: str | Path,
    gaussians: Gaussians,
    *,
    extras: Mapping[str, Array] | None = None,
    sort: bool = True,
) -> None:
    """Compress ``gaussians`` to image files.

    The means are stored as 16-bit PNG images after ``sign(x) * log1p(|x|)``, the rotations,
    scales, opacities and ``sh0`` as 8-bit PNG images, and ``shN`` by its nearest of up to 65535
    K-means centroids. The images are square: the most transparent Gaussians beyond the largest
    square number are left out, with a warning.

    Args:
        directory: Directory of the files, created if necessary.
        gaussians: ``N`` Gaussians, without batch dimensions.
        extras: Further arrays with one row per Gaussian, stored as compressed NPZ files.
        sort: Whether to put neighboring Gaussians next to each other, which makes the images
            smaller.
    """
    directory = str(directory)
    os.makedirs(directory, exist_ok=True)
    quats = gaussians.quats
    arrays: dict[str, Array] = {
        file: value
        for field, file in _FILE_NAMES.items()
        if (value := getattr(gaussians, field)) is not None
    }
    arrays |= extras or {}
    arrays["means"] = _log_transform(gaussians.means)
    arrays["quats"] = quats / jnp.maximum(jnp.linalg.norm(quats, axis=-1, keepdims=True), 1e-12)

    n = gaussians.num_gaussians
    side = math.isqrt(n)
    if side**2 != n:
        warnings.warn(
            f"{n} is not a square number: the {n - side**2} most transparent Gaussians are left "
            "out",
            stacklevel=2,
        )
        keep = jnp.argsort(-gaussians.logit_opacities)[: side**2]
        arrays = {k: jnp.asarray(v)[keep] for k, v in arrays.items()}
    if sort and side > 0:
        order = _grid_order(arrays["means"], side)
        arrays = {k: jnp.asarray(v)[order] for k, v in arrays.items()}

    meta = {
        name: _CODECS.get(name, _NPZ)[0](directory, name, x, n_sidelen=side)
        for name, x in arrays.items()
    }
    with open(os.path.join(directory, "meta.json"), "w") as f:
        json.dump(meta, f)


def load_png(directory: str | Path) -> tuple[Gaussians, dict[str, Array]]:
    """Read the Gaussians and the ``extras`` that :func:`save_png` wrote."""
    directory = str(directory)
    with open(os.path.join(directory, "meta.json")) as f:
        meta = json.load(f)
    arrays = {k: _CODECS.get(k, _NPZ)[1](directory, k, v) for k, v in meta.items()}
    arrays["means"] = _inverse_log_transform(arrays["means"])
    fields = {field: arrays.pop(file) for field, file in _FILE_NAMES.items() if file in arrays}
    return Gaussians(**fields), arrays


def _grid_order(means: Array, side: int) -> Array:
    """Order in which neighbors in space are neighbors in a square image, by Morton codes."""
    order = np.array(sort_centers(means, np.arange(side**2)), dtype=np.int64)
    # Every other row runs backwards, so that a row continues where the last one ended.
    grid = order.reshape(side, side)
    grid[1::2] = grid[1::2, ::-1]
    return jnp.asarray(grid.reshape(-1), dtype=jnp.int32)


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


@partial(jax.jit, static_argnames="batch_size")
def _nearest_centroids(x: Array, centroids: Array, batch_size: int) -> Array:
    """Return the index of the centroid with the smallest L1 distance to each row of ``x``.

    Only the distances of ``batch_size`` rows are kept in memory at a time.
    """
    return jax.lax.map(
        lambda row: jnp.argmin(jnp.sum(jnp.abs(row - centroids), axis=-1)),
        x,
        batch_size=batch_size,
    )


def _fit_kmeans(
    x: np.ndarray, n_clusters: int, max_iter: int = 10, seed: int = 0, batch_size: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """K-means with L1 (Manhattan) distances, as in gsplat, with ``max_iter`` passes over ``x``."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    n_samples = x.shape[0]
    k = min(int(n_clusters), n_samples)
    if k == n_samples:
        return np.arange(n_samples, dtype=np.uint16), x.copy()

    rng = np.random.default_rng(seed)
    centroids = x[rng.choice(n_samples, size=k, replace=False)]
    points = jnp.asarray(x)
    for _ in range(max_iter):
        labels = np.asarray(_nearest_centroids(points, jnp.asarray(centroids), batch_size))
        counts = np.bincount(labels, minlength=k)
        sums = np.stack([np.bincount(labels, column, k) for column in x.T], axis=1)
        used = counts > 0  # an empty cluster keeps its centroid
        centroids[used] = sums[used] / counts[used, None]
    labels = np.asarray(_nearest_centroids(points, jnp.asarray(centroids), batch_size))
    return labels.astype(np.uint16), centroids


def _compress_kmeans(
    compress_dir: str,
    param_name: str,
    params: Array,
    n_clusters: int = 65536,
    quantization: int = 6,
    eps: float = 1e-6,
    **kwargs,
) -> dict[str, Any]:
    del kwargs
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


def _decompress_kmeans(compress_dir: str, param_name: str, meta: dict[str, Any]) -> Array:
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


_PNG = (_compress_png, _decompress_png)
_NPZ = (_compress_npz, _decompress_npz)
_CODECS: dict[str, tuple[Callable[..., dict[str, Any]], Callable[..., Array]]] = {
    "means": (_compress_png_16bit, _decompress_png_16bit),
    "scales": _PNG,
    "quats": _PNG,
    "opacities": _PNG,
    "sh0": _PNG,
    "shN": (_compress_kmeans, _decompress_kmeans),
}

__all__ = ["load_png", "save_png"]
