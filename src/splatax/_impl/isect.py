# SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pure-JAX dense & sparse tile intersection and offset encoding primitives."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import Array

from .._backend_utils import _check_isects, _isect_end_offsets
from .._constants import ALPHA_THRESHOLD, bits_for_count


def _accutile_hit_jax(
    mx: Array,
    my: Array,
    c0: Array,
    c1: Array,
    c2: Array,
    opa: Array,
    tx: Array,
    ty: Array,
    tile_size: int,
) -> Array:
    """Exact vectorized convex-quadratic minimum over tile rectangle ``[x0, x1] x [y0, y1]``."""
    x0 = tx.astype(jnp.float32) * float(tile_size) + 0.5
    x1 = (tx + 1).astype(jnp.float32) * float(tile_size) - 0.5
    y0 = ty.astype(jnp.float32) * float(tile_size) + 0.5
    y1 = (ty + 1).astype(jnp.float32) * float(tile_size) - 0.5

    def _eval_q(px: Array, py: Array) -> Array:
        dx = px - mx
        dy = py - my
        return 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy

    # 1. Clamped center (0 if center lies inside tile)
    q_c = _eval_q(jnp.clip(mx, x0, x1), jnp.clip(my, y0, y1))
    # 2. Horizontal edges y = y0, y1
    safe_c0 = jnp.where(jnp.abs(c0) > 1e-12, c0, 1.0)
    x_y0 = jnp.clip(mx - (c1 / safe_c0) * (y0 - my), x0, x1)
    x_y1 = jnp.clip(mx - (c1 / safe_c0) * (y1 - my), x0, x1)
    q_h = jnp.minimum(_eval_q(x_y0, y0), _eval_q(x_y1, y1))
    # 3. Vertical edges x = x0, x1
    safe_c2 = jnp.where(jnp.abs(c2) > 1e-12, c2, 1.0)
    y_x0 = jnp.clip(my - (c1 / safe_c2) * (x0 - mx), y0, y1)
    y_x1 = jnp.clip(my - (c1 / safe_c2) * (x1 - mx), y0, y1)
    q_v = jnp.minimum(_eval_q(x0, y_x0), _eval_q(x1, y_x1))

    min_sigma = jnp.minimum(q_c, jnp.minimum(q_h, q_v))
    thresh = jnp.log(jnp.maximum(opa, 1e-12) / ALPHA_THRESHOLD)
    return (opa >= ALPHA_THRESHOLD) & (c0 > 0.0) & (c2 > 0.0) & (min_sigma <= thresh + 1e-5)


def _isect_tiles(
    means2d: Array,
    radii: Array,
    depths: Array,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    sort: bool = True,
    segmented: bool = False,
    packed: bool = False,
    n_images: int | None = None,
    image_ids: Array | None = None,
    gaussian_ids: Array | None = None,
    conics: Array | None = None,
    opacities: Array | None = None,
    *,
    max_isects: int | None = None,
    return_required: bool = False,
) -> tuple[Array, ...]:
    """Pure-JAX vectorized tile intersection (JIT/pmap-compatible, GPU+CPU, zero host NumPy)."""
    del segmented
    x64 = bool(jax.config.jax_enable_x64)
    key_dtype = jnp.int64 if x64 else jnp.uint32
    orig_shape = depths.shape

    def _done(res, required, capacity: int):
        # ``required`` is in ``max_isects`` units: the arena holds AABB candidate slots.
        if not return_required:
            return res
        required = jnp.asarray(required, dtype=jnp.int32)
        return (*res, required, required > capacity)

    if packed:
        if n_images is None or image_ids is None or gaussian_ids is None:
            raise ValueError("packed=True requires n_images, image_ids, and gaussian_ids")
        m_entries = int(depths.shape[0])
        m2d = jnp.asarray(means2d, dtype=jnp.float32).reshape(m_entries, 2)
        rad = jnp.asarray(radii, dtype=jnp.int32).reshape(m_entries, 2)
        dep = jnp.asarray(depths, dtype=jnp.float32).reshape(m_entries)
        img_ids = jnp.asarray(image_ids, dtype=jnp.uint32).reshape(m_entries)
    else:
        n_gauss = int(depths.shape[-1])
        n_imgs = int(math.prod(depths.shape[:-1])) if depths.ndim > 1 else 1
        m_entries = n_imgs * n_gauss
        m2d = jnp.asarray(means2d, dtype=jnp.float32).reshape(m_entries, 2)
        rad = jnp.asarray(radii, dtype=jnp.int32).reshape(m_entries, 2)
        dep = jnp.asarray(depths, dtype=jnp.float32).reshape(m_entries)
        img_ids = jnp.repeat(jnp.arange(n_imgs, dtype=jnp.uint32), n_gauss)

    if m_entries == 0:
        return _done(
            (
                jnp.zeros(orig_shape, dtype=jnp.int32),
                jnp.zeros((0,), dtype=key_dtype),
                jnp.zeros((0,), dtype=jnp.int32),
            ),
            0,
            0,
        )

    use_accutile = conics is not None and opacities is not None
    num_tiles = tile_width * tile_height
    tile_n_bits = bits_for_count(num_tiles)
    raw_dep_u32 = jax.lax.bitcast_convert_type(dep, jnp.uint32)
    depth_u32 = raw_dep_u32 ^ jnp.where(
        (raw_dep_u32 >> jnp.uint32(31)) != jnp.uint32(0),
        jnp.uint32(0xFFFFFFFF),
        jnp.uint32(0x80000000),
    )

    valid = (rad[:, 0] > 0) & (rad[:, 1] > 0)
    rf = rad.astype(jnp.float32)
    tx_min = jnp.clip(
        jnp.floor((m2d[:, 0] - rf[:, 0]) / float(tile_size)).astype(jnp.int32), 0, tile_width
    )
    tx_max = jnp.clip(
        jnp.ceil((m2d[:, 0] + rf[:, 0]) / float(tile_size)).astype(jnp.int32), 0, tile_width
    )
    ty_min = jnp.clip(
        jnp.floor((m2d[:, 1] - rf[:, 1]) / float(tile_size)).astype(jnp.int32), 0, tile_height
    )
    ty_max = jnp.clip(
        jnp.ceil((m2d[:, 1] + rf[:, 1]) / float(tile_size)).astype(jnp.int32), 0, tile_height
    )
    w_tiles = jnp.maximum(tx_max - tx_min, 0)
    h_tiles = jnp.maximum(ty_max - ty_min, 0)
    aabb_counts = jnp.where(valid, w_tiles * h_tiles, 0)
    cum = _isect_end_offsets(aabb_counts, num_tiles)
    starts = cum - aabb_counts

    is_traced = isinstance(cum, jax.core.Tracer)
    is_padded = max_isects is not None or is_traced
    if max_isects is not None:
        alloc = int(max_isects)
        if alloc <= 0:
            return _done(
                (
                    aabb_counts.reshape(orig_shape),
                    jnp.zeros((0,), dtype=key_dtype),
                    jnp.zeros((0,), dtype=jnp.int32),
                ),
                cum[-1],
                0,
            )
    elif is_traced:
        alloc = min(m_entries * num_tiles, max(m_entries * 64, 4096))
    else:
        total = _check_isects(int(cum[-1]))
        if total == 0:
            return _done(
                (
                    aabb_counts.reshape(orig_shape),
                    jnp.zeros((0,), dtype=key_dtype),
                    jnp.zeros((0,), dtype=jnp.int32),
                ),
                0,
                0,
            )
        alloc = total

    slots = jnp.arange(alloc, dtype=jnp.int32)
    g_idx = jnp.searchsorted(cum, slots, side="right")
    in_bounds = g_idx < m_entries
    safe_g = jnp.minimum(g_idx, m_entries - 1)
    local = slots - starts[safe_g]
    wt = jnp.maximum(w_tiles[safe_g], 1)
    ty = ty_min[safe_g] + local // wt
    tx = tx_min[safe_g] + local % wt
    tid = (ty * tile_width + tx).astype(jnp.uint32)

    if use_accutile:
        con = jnp.asarray(conics, dtype=jnp.float32).reshape(m_entries, 3)
        opa = jnp.asarray(opacities, dtype=jnp.float32).reshape(m_entries)
        hit = in_bounds & _accutile_hit_jax(
            m2d[safe_g, 0],
            m2d[safe_g, 1],
            con[safe_g, 0],
            con[safe_g, 1],
            con[safe_g, 2],
            opa[safe_g],
            tx,
            ty,
            tile_size,
        )
        tiles_per_gauss = (
            jnp.zeros((m_entries,), dtype=jnp.int32).at[safe_g].add(hit.astype(jnp.int32))
        )
    else:
        hit = in_bounds
        tiles_per_gauss = aabb_counts

    tile_keys = jnp.where(
        hit,
        (img_ids[safe_g] << jnp.uint32(tile_n_bits)) | tid,
        jnp.uint32(0xFFFFFFFF),
    )
    depth_keys = jnp.where(hit, depth_u32[safe_g], jnp.uint32(0xFFFFFFFF))
    flatten_ids = jnp.where(hit, safe_g, jnp.int32(-1))

    if not is_padded and use_accutile:
        # Compact exact AccuTile intersections when running eagerly
        keep = jnp.flatnonzero(hit)
        tile_keys = tile_keys[keep]
        depth_keys = depth_keys[keep]
        flatten_ids = flatten_ids[keep]

    if sort and int(tile_keys.shape[0]) > 0:
        tile_keys, depth_keys, flatten_ids = jax.lax.sort(
            (tile_keys, depth_keys, flatten_ids), num_keys=2, is_stable=True
        )
    if x64:
        isect_out = (tile_keys.astype(jnp.int64) << jnp.int64(32)) | depth_keys.astype(jnp.int64)
    else:
        isect_out = tile_keys
    return _done((tiles_per_gauss.reshape(orig_shape), isect_out, flatten_ids), cum[-1], alloc)


def _isect_offset_encode(
    isect_ids: Array,
    n_images: int,
    tile_width: int,
    tile_height: int,
) -> Array:
    """Compute exclusive start offset per (image, ty, tx) tile -> [n_images, TH, TW]."""
    num_tiles = tile_width * tile_height
    tile_n_bits = bits_for_count(num_tiles)
    if isect_ids.dtype in (jnp.int64, jnp.uint64):
        tile_keys_present = jnp.right_shift(isect_ids.astype(jnp.uint64), jnp.uint64(32))
        img_idx = jnp.arange(n_images, dtype=jnp.uint64)[:, None]
        tile_idx = jnp.arange(num_tiles, dtype=jnp.uint64)[None, :]
        query_keys = ((img_idx << jnp.uint64(tile_n_bits)) | tile_idx).reshape(-1)
    else:
        tile_keys_present = isect_ids.astype(jnp.uint32)
        img_idx = jnp.arange(n_images, dtype=jnp.uint32)[:, None]
        tile_idx = jnp.arange(num_tiles, dtype=jnp.uint32)[None, :]
        query_keys = ((img_idx << jnp.uint32(tile_n_bits)) | tile_idx).reshape(-1)
    out_dtype = jnp.int64 if jax.config.jax_enable_x64 else jnp.int32
    offsets = jnp.searchsorted(tile_keys_present, query_keys, side="left").astype(out_dtype)
    return offsets.reshape(n_images, tile_height, tile_width)


def _build_sparse_tile_layout(
    pixels: Array,
    image_ids: Array,
    n_images: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
) -> tuple[Array, Array, Array, Array, Array]:
    """Pure-JAX active-tile bitmasks and pixel ordering for sparse rasterization."""
    pix = jnp.asarray(pixels, dtype=jnp.int32)  # [P, 2] (row, col)
    img = jnp.asarray(image_ids, dtype=jnp.int32).reshape(-1)
    P = int(pix.shape[0])
    use_u64 = bool(jax.config.jax_enable_x64)
    word_bits = 64 if use_u64 else 32
    jnp_mask_dtype = jnp.uint64 if use_u64 else jnp.uint32
    n_words = (tile_size * tile_size + word_bits - 1) // word_bits
    total_tiles = n_images * tile_height * tile_width

    if P == 0:
        return (
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.zeros((n_images, tile_height, tile_width), dtype=jnp.bool_),
            jnp.zeros((0, n_words), dtype=jnp_mask_dtype),
            jnp.zeros((1,), dtype=jnp.int32),
            jnp.zeros((0,), dtype=jnp.int32),
        )

    rows = pix[:, 0]
    cols = pix[:, 1]
    ty = rows // tile_size
    tx = cols // tile_size
    tile_id = img * (tile_height * tile_width) + ty * tile_width + tx
    pit = (rows % tile_size) * tile_size + (cols % tile_size)
    sorted_tids, sorted_pits, pixel_map = jax.lax.sort(
        (tile_id.astype(jnp.uint32), pit.astype(jnp.uint32), jnp.arange(P, dtype=jnp.int32)),
        num_keys=2,
        is_stable=True,
    )
    sorted_tids_i32 = sorted_tids.astype(jnp.int32)
    sorted_pits_i32 = sorted_pits.astype(jnp.int32)

    active_tile_mask = (
        jnp.zeros((total_tiles,), dtype=jnp.bool_)
        .at[sorted_tids_i32]
        .set(True)
        .reshape(n_images, tile_height, tile_width)
    )
    is_new_tile = jnp.concatenate([jnp.array([True]), sorted_tids_i32[1:] != sorted_tids_i32[:-1]])
    t_idx_per_pix = jnp.cumsum(is_new_tile.astype(jnp.int32)) - 1
    if isinstance(active_tile_mask, jax.core.Tracer):
        max_at = min(P, total_tiles)
        active_tiles = jnp.flatnonzero(
            active_tile_mask.reshape(-1), size=max_at, fill_value=-1
        ).astype(jnp.int32)
    else:
        active_tiles = jnp.flatnonzero(active_tile_mask.reshape(-1)).astype(jnp.int32)
    at = int(active_tiles.shape[0])

    counts = jnp.zeros((at,), dtype=jnp.int32).at[t_idx_per_pix].add(1)
    tile_pixel_cumsum = jnp.cumsum(counts, dtype=jnp.int32)

    bit_grid = (
        jnp.zeros((at, n_words * word_bits), dtype=jnp.bool_)
        .at[t_idx_per_pix, sorted_pits_i32]
        .set(True)
        .reshape(at, n_words, word_bits)
    )
    shifts = jnp.arange(word_bits, dtype=jnp_mask_dtype)
    tile_pixel_mask = jnp.sum(
        jnp.left_shift(bit_grid.astype(jnp_mask_dtype), shifts[None, None, :]),
        axis=-1,
        dtype=jnp_mask_dtype,
    )
    return active_tiles, active_tile_mask, tile_pixel_mask, tile_pixel_cumsum, pixel_map


def _bisect(count_below, target: Array, lo: Array, hi: Array, max_len: int) -> Array:
    """Largest index in ``[lo, hi)`` with at most ``target`` items below it."""
    for _ in range(max_len.bit_length()):
        mid = (lo + hi) // 2
        right = count_below(mid) <= target
        lo, hi = jnp.where(right, mid, lo), jnp.where(right, hi, mid)
    return lo


def _isect_tiles_sparse(
    means2d: Array,
    radii: Array,
    depths: Array,
    tile_mask: Array,
    active_tiles: Array,
    n_images: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    image_ids: Array | None = None,
    *,
    max_isects: int | None = None,
) -> tuple[Array, Array]:
    """Pure-JAX tile intersection restricted to active tiles -> (tile_offsets [AT+1], flatten_ids).

    As in the GPU backends, ``max_isects`` counts pairs with active tiles only, and a capacity
    that is too small drops the pairs of the most distant Gaussians.
    """
    del tile_mask
    at = int(active_tiles.shape[0])
    dep = jnp.asarray(depths, dtype=jnp.float32).reshape(-1)
    m_entries = int(dep.shape[0])
    empty = jnp.zeros((at + 1,), dtype=jnp.int32), jnp.zeros((0,), dtype=jnp.int32)
    if at == 0 or m_entries == 0:
        return empty

    # Bounding boxes [x0, x1) x [y0, y1) in tiles, in order of depth
    order = jnp.argsort(dep, stable=True).astype(jnp.int32)
    m2d = jnp.asarray(means2d, dtype=jnp.float32).reshape(-1, 2)[order]
    rad = jnp.asarray(radii, dtype=jnp.int32).reshape(-1, 2)[order].astype(jnp.float32)
    size = jnp.array([tile_width, tile_height], dtype=jnp.int32)
    start = jnp.clip(jnp.floor((m2d - rad) / tile_size).astype(jnp.int32), 0, size)
    end = jnp.clip(jnp.ceil((m2d + rad) / tile_size).astype(jnp.int32), 0, size)
    end = jnp.where(jnp.all(rad > 0, axis=-1, keepdims=True), jnp.maximum(start, end), start)
    (x0, y0), (x1, y1) = start.T, end.T
    img = order // (m_entries // n_images) if image_ids is None else jnp.asarray(image_ids)[order]

    # Active tiles left of column x in row y, and left of column x above row y
    n_tiles = n_images * tile_height * tile_width
    ids = jnp.asarray(active_tiles, dtype=jnp.int32)
    ids = jnp.where((ids >= 0) & (ids < n_tiles), ids, n_tiles)
    active = jnp.zeros((n_tiles + 1,), dtype=jnp.int32).at[ids].set(1)[:n_tiles]
    active = active.reshape(n_images, tile_height, tile_width)
    left = jnp.pad(jnp.cumsum(active, axis=2), ((0, 0), (0, 0), (1, 0)))
    above = jnp.pad(jnp.cumsum(left, axis=1), ((0, 0), (1, 0), (0, 0)))

    def in_rows(g, y):
        """Number of active tiles in the rows of bounding box ``g`` above row ``y``."""
        lo, hi, i, top = x0[g], x1[g], img[g], y0[g]
        return above[i, y, hi] - above[i, y, lo] - above[i, top, hi] + above[i, top, lo]

    counts = in_rows(jnp.arange(m_entries), y1)
    cum = _isect_end_offsets(counts, at)
    if max_isects is not None:
        alloc = int(max_isects)
    elif isinstance(cum, jax.core.Tracer):
        alloc = min(m_entries * at, 4_000_000)
    else:
        alloc = _check_isects(int(cum[-1]))
    if alloc <= 0:
        return empty

    # Each slot holds the k-th active tile (in raster order) of bounding box g
    slots = jnp.arange(alloc, dtype=jnp.int32)
    g = jnp.searchsorted(cum, slots, side="right")
    used = g < m_entries
    g = jnp.minimum(g, m_entries - 1)
    k = slots - (cum[g] - counts[g])
    y = _bisect(lambda row: in_rows(g, row), k, y0[g], y1[g], tile_height)
    k = k - in_rows(g, y) + left[img[g], y, x0[g]]
    x = _bisect(lambda col: left[img[g], y, col], k, x0[g], x1[g], tile_width)

    index = jnp.zeros((n_tiles + 1,), dtype=jnp.int32).at[ids].set(jnp.arange(at, dtype=jnp.int32))
    tile = jnp.where(used, index[(img[g] * tile_height + y) * tile_width + x], at)
    tile, flatten_ids = jax.lax.sort(
        (tile, jnp.where(used, order[g], jnp.int32(-1))), num_keys=1, is_stable=True
    )
    offsets = jnp.searchsorted(tile, jnp.arange(at + 1, dtype=jnp.int32), side="left")
    return offsets.astype(jnp.int32), flatten_ids
