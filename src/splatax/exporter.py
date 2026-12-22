# SPDX-FileCopyrightText: Copyright 2025-2026 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Export and import utilities for 3D Gaussian Splats (PLY, compressed PLY, SPLAT)."""

from __future__ import annotations

import math
from io import BytesIO
from typing import Any, Literal

import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array


def _to_numpy(x: Any, dtype=np.float32) -> np.ndarray:
    if isinstance(x, nnx.Variable):
        x = x.get_value()
    return np.asarray(x, dtype=dtype)


def sh2rgb(sh: Array) -> Array:
    """Convert degree-0 Spherical Harmonics to RGB."""
    C0 = 0.28209479177387814
    return jnp.asarray(sh) * C0 + 0.5


def part1by2_vec(x: Array | np.ndarray) -> np.ndarray:
    """Interleave 10 bits of ``x`` with two 0 bits between each bit."""
    v = np.asarray(x, dtype=np.uint32)
    v = v & np.uint32(0x000003FF)
    v = (v ^ (v << np.uint32(16))) & np.uint32(0xFF0000FF)
    v = (v ^ (v << np.uint32(8))) & np.uint32(0x0300F00F)
    v = (v ^ (v << np.uint32(4))) & np.uint32(0x030C30C3)
    v = (v ^ (v << np.uint32(2))) & np.uint32(0x09249249)
    return v


def encode_morton3_vec(
    x: Array | np.ndarray, y: Array | np.ndarray, z: Array | np.ndarray
) -> np.ndarray:
    """Compute 30-bit 3D Morton codes for quantized ``(x, y, z)`` coordinates."""
    return (part1by2_vec(z) << np.uint32(2)) + (part1by2_vec(y) << np.uint32(1)) + part1by2_vec(x)


def sort_centers(centers: Array | np.ndarray, indices: Array | np.ndarray) -> Array:
    """Sort indices by 3D Morton code of ``centers``."""
    c = _to_numpy(centers, dtype=np.float32)
    idx = np.asarray(indices, dtype=np.int64)
    if c.shape[0] == 0:
        return jnp.asarray(idx, dtype=jnp.int32)
    min_vals = np.min(c, axis=0)
    max_vals = np.max(c, axis=0)
    lengths = max_vals - min_vals
    lengths = np.where(lengths == 0.0, 1.0, lengths)
    scaled = np.minimum(np.floor((c - min_vals) / lengths * 1024.0), 1023).astype(np.int32)
    morton = encode_morton3_vec(scaled[:, 0], scaled[:, 1], scaled[:, 2])
    order = np.argsort(morton, kind="stable")
    return jnp.asarray(idx[order], dtype=jnp.int32)


def pack_unorm(value: Array | np.ndarray, bits: int) -> np.ndarray:
    """Pack floating-point values in ``[0, 1]`` into ``bits``-bit unsigned ints."""
    t = (1 << bits) - 1
    v = np.asarray(value, dtype=np.float64)
    v = np.nan_to_num(v, nan=0.0, posinf=1.0, neginf=0.0)
    packed = np.clip(np.floor(v * t + 0.5), 0, t)
    return packed.astype(np.uint32)


def pack_111011(x: Array | np.ndarray, y: Array | np.ndarray, z: Array | np.ndarray) -> np.ndarray:
    """Pack three ``[0, 1]`` floats into a 32-bit uint with 11/10/11 bits."""
    return (
        (pack_unorm(x, 11) << np.uint32(21))
        | (pack_unorm(y, 10) << np.uint32(11))
        | pack_unorm(z, 11)
    )


def pack_8888(
    x: Array | np.ndarray,
    y: Array | np.ndarray,
    z: Array | np.ndarray,
    w: Array | np.ndarray,
) -> np.ndarray:
    """Pack four ``[0, 1]`` floats into a 32-bit uint with 8 bits each."""
    return (
        (pack_unorm(x, 8) << np.uint32(24))
        | (pack_unorm(y, 8) << np.uint32(16))
        | (pack_unorm(z, 8) << np.uint32(8))
        | pack_unorm(w, 8)
    )


def pack_rotation(q: Array | np.ndarray) -> np.ndarray:
    """Pack ``(N, 4)`` quaternions into 32-bit uints (2-bit max idx + 3x10-bit)."""
    q_np = _to_numpy(q, dtype=np.float64).copy()
    norms = np.linalg.norm(q_np, axis=-1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    q_np = q_np / norms

    largest = np.argmax(np.abs(q_np), axis=-1)
    batch = np.arange(q_np.shape[0])
    flip = q_np[batch, largest] < 0.0
    q_np[flip] *= -1.0

    precomputed = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]], dtype=np.int64)
    pack_idx = precomputed[largest]
    comps = q_np[batch[:, None], pack_idx]

    scale = math.sqrt(2.0) * 0.5
    packed = pack_unorm(comps * scale + 0.5, 10)
    return (
        (largest.astype(np.uint32) << np.uint32(30))
        | (packed[:, 0] << np.uint32(20))
        | (packed[:, 1] << np.uint32(10))
        | packed[:, 2]
    )


def _safe_normalize_bounds(vals: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    span = hi - lo
    safe_span = np.where(span == 0.0, 1.0, span)
    return (vals - lo) / safe_span


def splat2ply_bytes_compressed(
    means: Array | np.ndarray,
    scales: Array | np.ndarray,
    quats: Array | np.ndarray,
    opacities: Array | np.ndarray,
    sh0: Array | np.ndarray,
    shN: Array | np.ndarray,
    chunk_max_size: int = 256,
    opacity_threshold: float = 1 / 255,
) -> bytes:
    """Return binary compressed PLY bytes (PlayCanvas / SuperSplat format)."""
    means_np = _to_numpy(means, np.float32)
    scales_np = _to_numpy(scales, np.float32)
    quats_np = _to_numpy(quats, np.float32)
    opacities_np = _to_numpy(opacities, np.float32)
    sh0_np = _to_numpy(sh0, np.float32)
    shN_np = _to_numpy(shN, np.float32)

    sig_opa = 1.0 / (1.0 + np.exp(-np.clip(opacities_np, -80.0, 80.0)))
    mask = sig_opa > opacity_threshold
    means_np = means_np[mask]
    scales_np = scales_np[mask]
    sh0_colors = (sh0_np * 0.28209479177387814 + 0.5)[mask]
    shN_np = shN_np[mask]
    quats_np = quats_np[mask]
    opacities_np = opacities_np[mask]

    num_splats = means_np.shape[0]
    n_chunks = num_splats // chunk_max_size + (1 if num_splats % chunk_max_size else 0)
    indices = np.asarray(sort_centers(means_np, np.arange(num_splats)), dtype=np.int64)

    float_properties = [
        "min_x",
        "min_y",
        "min_z",
        "max_x",
        "max_y",
        "max_z",
        "min_scale_x",
        "min_scale_y",
        "min_scale_z",
        "max_scale_x",
        "max_scale_y",
        "max_scale_z",
        "min_r",
        "min_g",
        "min_b",
        "max_r",
        "max_g",
        "max_b",
    ]
    uint_properties = [
        "packed_position",
        "packed_rotation",
        "packed_scale",
        "packed_color",
    ]

    buffer = BytesIO()
    buffer.write(b"ply\n")
    buffer.write(b"format binary_little_endian 1.0\n")
    buffer.write(f"element chunk {n_chunks}\n".encode())
    for prop in float_properties:
        buffer.write(f"property float {prop}\n".encode())
    buffer.write(f"element vertex {num_splats}\n".encode())
    for prop in uint_properties:
        buffer.write(f"property uint {prop}\n".encode())
    buffer.write(f"element sh {num_splats}\n".encode())
    for j in range(shN_np.shape[1]):
        buffer.write(f"property uchar f_rest_{j}\n".encode())
    buffer.write(b"end_header\n")

    if num_splats == 0:
        return buffer.getvalue()

    chunk_data: list[np.ndarray] = []
    splat_data: list[np.ndarray] = []
    sh_data: list[np.ndarray] = []

    for chunk_idx in range(n_chunks):
        start = chunk_idx * chunk_max_size
        end = min((chunk_idx + 1) * chunk_max_size, num_splats)
        splat_idxs = indices[start:end]

        c_means = means_np[splat_idxs]
        min_means = np.min(c_means, axis=0)
        max_means = np.max(c_means, axis=0)

        c_scales = scales_np[splat_idxs]
        min_scales = np.clip(np.min(c_scales, axis=0), -20.0, 20.0)
        max_scales = np.clip(np.max(c_scales, axis=0), -20.0, 20.0)

        c_colors = sh0_colors[splat_idxs]
        min_colors = np.min(c_colors, axis=0)
        max_colors = np.max(c_colors, axis=0)

        chunk_data.append(
            np.concatenate([min_means, max_means, min_scales, max_scales, min_colors, max_colors])
        )

        norm_means = _safe_normalize_bounds(c_means, min_means, max_means)
        means_i = pack_111011(norm_means[:, 0], norm_means[:, 1], norm_means[:, 2])

        quat_i = pack_rotation(quats_np[splat_idxs])

        norm_scales = _safe_normalize_bounds(c_scales, min_scales, max_scales)
        scales_i = pack_111011(norm_scales[:, 0], norm_scales[:, 1], norm_scales[:, 2])

        norm_colors = _safe_normalize_bounds(c_colors, min_colors, max_colors)
        c_opa = 1.0 / (1.0 + np.exp(-np.clip(opacities_np[splat_idxs], -80.0, 80.0)))
        color_i = pack_8888(norm_colors[:, 0], norm_colors[:, 1], norm_colors[:, 2], c_opa)

        splat_data.append(np.stack([means_i, quat_i, scales_i, color_i], axis=1).ravel())

        shN_chunk = shN_np[splat_idxs]
        shN_quant = np.clip(np.trunc((shN_chunk / 8.0 + 0.5) * 256.0), 0.0, 255.0).astype(np.uint8)
        sh_data.append(shN_quant.ravel())

    float_dtype = np.dtype(np.float32).newbyteorder("<")
    uint32_dtype = np.dtype(np.uint32).newbyteorder("<")

    buffer.write(np.concatenate(chunk_data).astype(float_dtype).tobytes())
    buffer.write(np.concatenate(splat_data).astype(uint32_dtype).tobytes())
    if shN_np.shape[1] > 0:
        buffer.write(np.concatenate(sh_data).astype(np.uint8).tobytes())

    return buffer.getvalue()


def splat2ply_bytes(
    means: Array | np.ndarray,
    scales: Array | np.ndarray,
    quats: Array | np.ndarray,
    opacities: Array | np.ndarray,
    sh0: Array | np.ndarray,
    shN: Array | np.ndarray,
) -> bytes:
    """Return standard binary little-endian 3DGS PLY bytes."""
    means_np = _to_numpy(means, np.float32)
    scales_np = _to_numpy(scales, np.float32)
    quats_np = _to_numpy(quats, np.float32)
    opacities_np = _to_numpy(opacities, np.float32)
    sh0_np = _to_numpy(sh0, np.float32)
    shN_np = _to_numpy(shN, np.float32)

    num_splats = means_np.shape[0]
    buffer = BytesIO()
    buffer.write(b"ply\n")
    buffer.write(b"format binary_little_endian 1.0\n")
    buffer.write(f"element vertex {num_splats}\n".encode())
    buffer.write(b"property float x\n")
    buffer.write(b"property float y\n")
    buffer.write(b"property float z\n")
    for i, data in enumerate((sh0_np, shN_np)):
        prefix = "f_dc" if i == 0 else "f_rest"
        for j in range(data.shape[1]):
            buffer.write(f"property float {prefix}_{j}\n".encode())
    buffer.write(b"property float opacity\n")
    for i in range(scales_np.shape[1]):
        buffer.write(f"property float scale_{i}\n".encode())
    for i in range(quats_np.shape[1]):
        buffer.write(f"property float rot_{i}\n".encode())
    buffer.write(b"end_header\n")

    splat_data = np.concatenate(
        [means_np, sh0_np, shN_np, opacities_np[:, None], scales_np, quats_np], axis=1
    )
    float_dtype = np.dtype(np.float32).newbyteorder("<")
    buffer.write(splat_data.astype(float_dtype).tobytes())
    return buffer.getvalue()


def unpack_111011(packed: np.ndarray) -> np.ndarray:
    """Inverse of :func:`pack_111011`: unpack 32-bit uint into ``(..., 3)`` floats in ``[0, 1]``."""
    u = np.asarray(packed, dtype=np.uint32)
    x = ((u >> np.uint32(21)) & np.uint32(0x7FF)).astype(np.float32) / np.float32(2047.0)
    y = ((u >> np.uint32(11)) & np.uint32(0x3FF)).astype(np.float32) / np.float32(1023.0)
    z = (u & np.uint32(0x7FF)).astype(np.float32) / np.float32(2047.0)
    return np.stack([x, y, z], axis=-1)


def unpack_8888(packed: np.ndarray) -> np.ndarray:
    """Inverse of :func:`pack_8888`: unpack 32-bit uint into ``(..., 4)`` floats in ``[0, 1]``."""
    u = np.asarray(packed, dtype=np.uint32)
    x = ((u >> np.uint32(24)) & np.uint32(0xFF)).astype(np.float32) / np.float32(255.0)
    y = ((u >> np.uint32(16)) & np.uint32(0xFF)).astype(np.float32) / np.float32(255.0)
    z = ((u >> np.uint32(8)) & np.uint32(0xFF)).astype(np.float32) / np.float32(255.0)
    w = (u & np.uint32(0xFF)).astype(np.float32) / np.float32(255.0)
    return np.stack([x, y, z, w], axis=-1)


def unpack_rotation(packed: np.ndarray) -> np.ndarray:
    """Inverse of :func:`pack_rotation`: unpack 32-bit uint into unit ``(N, 4)`` quaternions."""
    u = np.asarray(packed, dtype=np.uint32)
    n = int(u.shape[0])
    if n == 0:
        return np.zeros((0, 4), dtype=np.float32)
    largest = ((u >> np.uint32(30)) & np.uint32(0x3)).astype(np.int64)
    p0 = ((u >> np.uint32(20)) & np.uint32(0x3FF)).astype(np.float64) / 1023.0
    p1 = ((u >> np.uint32(10)) & np.uint32(0x3FF)).astype(np.float64) / 1023.0
    p2 = (u & np.uint32(0x3FF)).astype(np.float64) / 1023.0

    inv_scale = math.sqrt(2.0)
    c = np.stack([(p0 - 0.5) * inv_scale, (p1 - 0.5) * inv_scale, (p2 - 0.5) * inv_scale], axis=-1)
    c_max = np.sqrt(np.maximum(0.0, 1.0 - np.sum(c * c, axis=-1)))

    precomputed = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]], dtype=np.int64)
    q = np.empty((n, 4), dtype=np.float64)
    rows = np.arange(n, dtype=np.int64)
    q[rows[:, None], precomputed[largest]] = c
    q[rows, largest] = c_max
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.where(norms > 1e-12, norms, 1.0)
    return q.astype(np.float32)


def _load_compressed_ply(ply: Any, chunk_max_size: int = 256) -> dict[str, Array]:
    """Decode PlayCanvas / SuperSplat compressed PLY elements into standard splat tensors."""
    chunk_el = ply["chunk"]
    vertex_el = ply["vertex"]
    n_splats = len(vertex_el)
    n_chunks = len(chunk_el)

    sh_names: list[str] = []
    if "sh" in ply:
        sh_el = ply["sh"]
        sh_names = sorted(
            (p.name for p in sh_el.properties if p.name.startswith("f_rest_")),
            key=lambda s: int(s.split("_")[-1]),
        )
    else:
        sh_el = None

    if n_splats == 0 or n_chunks == 0:
        k_minus_1 = len(sh_names) // 3 if sh_names else 0
        return {
            "means": jnp.zeros((0, 3), dtype=jnp.float32),
            "scales": jnp.zeros((0, 3), dtype=jnp.float32),
            "quats": jnp.zeros((0, 4), dtype=jnp.float32),
            "opacities": jnp.zeros((0,), dtype=jnp.float32),
            "sh0": jnp.zeros((0, 1, 3), dtype=jnp.float32),
            "shN": jnp.zeros((0, k_minus_1, 3), dtype=jnp.float32),
        }

    def _chunk_vec(prefix: str) -> np.ndarray:
        return np.stack(
            [
                np.asarray(chunk_el[f"{prefix}_x"], dtype=np.float32),
                np.asarray(chunk_el[f"{prefix}_y"], dtype=np.float32),
                np.asarray(chunk_el[f"{prefix}_z"], dtype=np.float32),
            ],
            axis=1,
        )

    min_means = _chunk_vec("min")
    max_means = _chunk_vec("max")
    min_scales = _chunk_vec("min_scale")
    max_scales = _chunk_vec("max_scale")
    min_colors = np.stack(
        [
            np.asarray(chunk_el["min_r"], dtype=np.float32),
            np.asarray(chunk_el["min_g"], dtype=np.float32),
            np.asarray(chunk_el["min_b"], dtype=np.float32),
        ],
        axis=1,
    )
    max_colors = np.stack(
        [
            np.asarray(chunk_el["max_r"], dtype=np.float32),
            np.asarray(chunk_el["max_g"], dtype=np.float32),
            np.asarray(chunk_el["max_b"], dtype=np.float32),
        ],
        axis=1,
    )

    chunk_idx = np.minimum(np.arange(n_splats, dtype=np.int64) // chunk_max_size, n_chunks - 1)

    norm_pos = unpack_111011(np.asarray(vertex_el["packed_position"], dtype=np.uint32))
    means = min_means[chunk_idx] + norm_pos * (max_means[chunk_idx] - min_means[chunk_idx])

    quats = unpack_rotation(np.asarray(vertex_el["packed_rotation"], dtype=np.uint32))

    norm_scales = unpack_111011(np.asarray(vertex_el["packed_scale"], dtype=np.uint32))
    scales = min_scales[chunk_idx] + norm_scales * (max_scales[chunk_idx] - min_scales[chunk_idx])

    rgba = unpack_8888(np.asarray(vertex_el["packed_color"], dtype=np.uint32))
    colors = min_colors[chunk_idx] + rgba[:, :3] * (max_colors[chunk_idx] - min_colors[chunk_idx])
    sh0 = (colors - np.float32(0.5)) / np.float32(0.28209479177387814)

    sig_opa = np.clip(rgba[:, 3], 1e-6, 1.0 - 1e-6)
    opacities = np.log(sig_opa / (1.0 - sig_opa)).astype(np.float32)

    if sh_el is not None and sh_names:
        if len(sh_names) % 3 != 0:
            raise ValueError(
                f"Compressed PLY f_rest property count ({len(sh_names)}) is not a multiple of 3."
            )
        f_rest_u8 = np.stack(
            [np.asarray(sh_el[name], dtype=np.float32) for name in sh_names], axis=1
        )
        # Inverse of trunc((shN / 8.0 + 0.5) * 256.0) using bin center (u8 + 0.5) / 256.0
        f_rest_f = ((f_rest_u8 + 0.5) / 256.0 - 0.5) * 8.0
        k_minus_1 = len(sh_names) // 3
        f_rest = f_rest_f.reshape(n_splats, 3, k_minus_1).swapaxes(1, 2)
    else:
        f_rest = np.zeros((n_splats, 0, 3), dtype=np.float32)

    return {
        "means": jnp.asarray(np.ascontiguousarray(means, dtype=np.float32)),
        "scales": jnp.asarray(np.ascontiguousarray(scales, dtype=np.float32)),
        "quats": jnp.asarray(np.ascontiguousarray(quats, dtype=np.float32)),
        "opacities": jnp.asarray(np.ascontiguousarray(opacities, dtype=np.float32)),
        "sh0": jnp.asarray(np.ascontiguousarray(sh0[:, None, :], dtype=np.float32)),
        "shN": jnp.asarray(np.ascontiguousarray(f_rest, dtype=np.float32)),
    }


def load_ply_to_splats(path: str) -> dict[str, Array]:
    """Read a standard or PlayCanvas-compressed 3D Gaussian Splatting PLY file.

    Returns dict with float32 JAX arrays:
        ``means (N, 3)``, ``scales (N, 3)``, ``quats (N, 4)``,
        ``opacities (N,)``, ``sh0 (N, 1, 3)``, ``shN (N, K-1, 3)``.
    """
    from plyfile import PlyData

    ply = PlyData.read(str(path))
    if "chunk" in ply and "vertex" in ply:
        v_props = {p.name for p in ply["vertex"].properties}
        if "packed_position" in v_props:
            return _load_compressed_ply(ply)

    vertex = ply["vertex"] if "vertex" in ply else ply.elements[0]
    n_splats = len(vertex)

    means = np.stack(
        [np.asarray(vertex["x"]), np.asarray(vertex["y"]), np.asarray(vertex["z"])],
        axis=1,
    )
    opacities = np.asarray(vertex["opacity"])
    sh0 = np.stack(
        [
            np.asarray(vertex["f_dc_0"]),
            np.asarray(vertex["f_dc_1"]),
            np.asarray(vertex["f_dc_2"]),
        ],
        axis=1,
    )

    f_rest_names = sorted(
        (p.name for p in vertex.properties if p.name.startswith("f_rest_")),
        key=lambda s: int(s.split("_")[-1]),
    )
    if f_rest_names:
        if len(f_rest_names) % 3 != 0:
            raise ValueError(
                f"f_rest property count ({len(f_rest_names)}) is not a "
                "multiple of 3 (RGB channels); cannot reshape SH coefficients."
            )
        f_rest = np.stack([np.asarray(vertex[name]) for name in f_rest_names], axis=1)
        k_minus_1 = len(f_rest_names) // 3
        f_rest = f_rest.reshape(n_splats, 3, k_minus_1).swapaxes(1, 2)
    else:
        f_rest = np.zeros((n_splats, 0, 3), dtype=np.float32)

    scale_names = sorted(
        (p.name for p in vertex.properties if p.name.startswith("scale_")),
        key=lambda s: int(s.split("_")[-1]),
    )
    scales = np.stack([np.asarray(vertex[name]) for name in scale_names], axis=1)

    rot_names = sorted(
        (p.name for p in vertex.properties if p.name.startswith("rot_")),
        key=lambda s: int(s.split("_")[-1]),
    )
    quats = np.stack([np.asarray(vertex[name]) for name in rot_names], axis=1)

    return {
        "means": jnp.asarray(np.ascontiguousarray(means, dtype=np.float32)),
        "scales": jnp.asarray(np.ascontiguousarray(scales, dtype=np.float32)),
        "quats": jnp.asarray(np.ascontiguousarray(quats, dtype=np.float32)),
        "opacities": jnp.asarray(np.ascontiguousarray(opacities, dtype=np.float32)),
        "sh0": jnp.asarray(np.ascontiguousarray(sh0[:, None, :], dtype=np.float32)),
        "shN": jnp.asarray(np.ascontiguousarray(f_rest, dtype=np.float32)),
    }


def splat2splat_bytes(
    means: Array | np.ndarray,
    scales: Array | np.ndarray,
    quats: Array | np.ndarray,
    opacities: Array | np.ndarray,
    sh0: Array | np.ndarray,
) -> bytes:
    """Return binary ``.splat`` bytes (antimatter15 viewer format)."""
    means_np = _to_numpy(means, np.float32)
    scales_np = np.exp(_to_numpy(scales, np.float32))
    quats_np = _to_numpy(quats, np.float32)
    opacities_np = _to_numpy(opacities, np.float32)
    sh0_np = _to_numpy(sh0, np.float32)

    sh0_color = sh0_np * 0.28209479177387814 + 0.5
    sig_opa = 1.0 / (1.0 + np.exp(-np.clip(opacities_np, -80.0, 80.0)))
    colors = np.concatenate([sh0_color, sig_opa[:, None]], axis=1)
    colors = np.clip(colors * 255.0, 0.0, 255.0).astype(np.uint8)

    q_norms = np.linalg.norm(quats_np, axis=1, keepdims=True)
    q_norms = np.where(q_norms == 0.0, 1.0, q_norms)
    rots = np.clip((quats_np / q_norms) * 128.0 + 128.0, 0.0, 255.0).astype(np.uint8)

    num_splats = means_np.shape[0]
    indices = np.asarray(sort_centers(means_np, np.arange(num_splats)), dtype=np.int64)

    means_np = means_np[indices]
    scales_np = scales_np[indices]
    colors = colors[indices]
    rots = rots[indices]

    rec_dtype = np.dtype(
        [
            ("means", "<f4", (3,)),
            ("scales", "<f4", (3,)),
            ("colors", "u1", (4,)),
            ("rots", "u1", (4,)),
        ]
    )
    packed = np.empty(num_splats, dtype=rec_dtype)
    packed["means"] = means_np
    packed["scales"] = scales_np
    packed["colors"] = colors
    packed["rots"] = rots
    return packed.tobytes()


def export_splats(
    means: Array | np.ndarray,
    scales: Array | np.ndarray,
    quats: Array | np.ndarray,
    opacities: Array | np.ndarray,
    sh0: Array | np.ndarray,
    shN: Array | np.ndarray,
    format: Literal["ply", "splat", "ply_compressed"] = "ply",
    save_to: str | None = None,
) -> bytes:
    """Export a Gaussian Splats model to bytes (``ply``, ``splat``, or ``ply_compressed``)."""
    means_np = _to_numpy(means, np.float32)
    scales_np = _to_numpy(scales, np.float32)
    quats_np = _to_numpy(quats, np.float32)
    opacities_np = _to_numpy(opacities, np.float32)
    sh0_np = _to_numpy(sh0, np.float32)
    shN_np = _to_numpy(shN, np.float32)

    total_splats = means_np.shape[0]
    assert means_np.shape == (total_splats, 3), "Means must be of shape (N, 3)"
    assert scales_np.shape == (total_splats, 3), "Scales must be of shape (N, 3)"
    assert quats_np.shape == (total_splats, 4), "Quaternions must be of shape (N, 4)"
    assert opacities_np.shape == (total_splats,), "Opacities must be of shape (N,)"
    assert sh0_np.shape == (total_splats, 1, 3), "sh0 must be of shape (N, 1, 3)"
    assert shN_np.ndim == 3 and shN_np.shape[0] == total_splats and shN_np.shape[2] == 3, (
        f"shN must be of shape (N, K, 3), got {shN_np.shape}"
    )

    sh0_flat = sh0_np[:, 0, :]
    shN_flat = shN_np.transpose(0, 2, 1).reshape(total_splats, shN_np.shape[1] * 3)

    invalid_mask = (
        ~np.isfinite(means_np).all(axis=1)
        | ~np.isfinite(scales_np).all(axis=1)
        | ~np.isfinite(quats_np).all(axis=1)
        | ~np.isfinite(opacities_np)
        | ~np.isfinite(sh0_flat).all(axis=1)
        | (~np.isfinite(shN_flat).all(axis=1) if shN_flat.shape[1] > 0 else False)
    )
    valid_mask = ~invalid_mask
    means_np = means_np[valid_mask]
    scales_np = scales_np[valid_mask]
    quats_np = quats_np[valid_mask]
    opacities_np = opacities_np[valid_mask]
    sh0_flat = sh0_flat[valid_mask]
    shN_flat = shN_flat[valid_mask]

    if format == "ply":
        data = splat2ply_bytes(means_np, scales_np, quats_np, opacities_np, sh0_flat, shN_flat)
    elif format == "splat":
        data = splat2splat_bytes(means_np, scales_np, quats_np, opacities_np, sh0_flat)
    elif format == "ply_compressed":
        data = splat2ply_bytes_compressed(
            means_np, scales_np, quats_np, opacities_np, sh0_flat, shN_flat
        )
    else:
        raise ValueError(f"Unsupported format: {format}")

    if save_to:
        with open(save_to, "wb") as f:
            f.write(data)
    return data


__all__ = [
    "encode_morton3_vec",
    "export_splats",
    "load_ply_to_splats",
    "pack_8888",
    "pack_111011",
    "pack_rotation",
    "pack_unorm",
    "part1by2_vec",
    "sh2rgb",
    "sort_centers",
    "splat2ply_bytes",
    "splat2ply_bytes_compressed",
    "splat2splat_bytes",
    "unpack_8888",
    "unpack_111011",
    "unpack_rotation",
]
