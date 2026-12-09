# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pure-JAX LiDAR tile intersection matching gsplat.cuda._torch_impl_lidar."""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .._constants import ANGLE_TO_PIXEL_SCALING_FACTOR, bits_for_count
from .._lidar import (
    LidarTiling,
    RowOffsetStructuredSpinningLidarModelParametersExt,
    SpinningDirection,
)


class LidarSampleTileIdReturn(NamedTuple):
    tile_ids_el: Array
    tile_ids_az: Array
    valid: Array


def has_any_rays_in_tile(
    cdf_dense_ray_mask: Array,
    beg_el: int | Array,
    end_el: int | Array,
    beg_az: int | Array,
    end_az: int | Array,
    full_az_cover: bool | Array = False,
) -> Array | bool:
    """O(1) occupancy query via 2D integral image `cdf_dense_ray_mask`."""
    cdf = jnp.asarray(cdf_dense_ray_mask, dtype=jnp.int32)
    res_el = cdf.shape[0] - 1
    res_az = cdf.shape[1] - 1
    b_el = jnp.clip(jnp.asarray(beg_el, dtype=jnp.int32), 0, res_el)
    e_el = jnp.clip(jnp.asarray(end_el, dtype=jnp.int32), 0, res_el)
    b_az = jnp.clip(jnp.asarray(beg_az, dtype=jnp.int32), 0, res_az)
    e_az = jnp.clip(jnp.asarray(end_az, dtype=jnp.int32), 0, res_az)
    count = cdf[e_el, e_az] - cdf[b_el, e_az] - cdf[e_el, b_az] + cdf[b_el, b_az]
    non_empty = (e_el > b_el) & (e_az > b_az) & (count > 0)
    res = jnp.where(jnp.asarray(full_az_cover), e_el > b_el, non_empty)
    if (
        isinstance(beg_el, int)
        and isinstance(end_el, int)
        and isinstance(beg_az, int)
        and isinstance(end_az, int)
        and isinstance(full_az_cover, bool)
        and not isinstance(res, jax.core.Tracer)
    ):
        return bool(res)
    return res


def lidar_sample_tileid(
    angles_rad: Array,
    lidar: RowOffsetStructuredSpinningLidarModelParametersExt,
) -> LidarSampleTileIdReturn:
    """Map [..., 2] (azimuth, elevation) angles in radians to coarse tile indices."""
    tiling: LidarTiling = lidar.tiling
    az = angles_rad[..., 0]
    el = angles_rad[..., 1]
    if lidar.fov_horiz_rad.direction == SpinningDirection.COUNTER_CLOCKWISE:
        rel_az = jnp.mod(az - lidar.fov_horiz_rad.start, 2.0 * math.pi)
    else:
        rel_az = jnp.mod(lidar.fov_horiz_rad.start - az, 2.0 * math.pi)
    if lidar.fov_vert_rad.direction == SpinningDirection.COUNTER_CLOCKWISE:
        rel_el = jnp.mod(el - lidar.fov_vert_rad.start, 2.0 * math.pi)
    else:
        rel_el = jnp.mod(lidar.fov_vert_rad.start - el, 2.0 * math.pi)
    valid = (rel_az <= lidar.fov_horiz_rad.span) & (rel_el <= lidar.fov_vert_rad.span)

    res_el = tiling.cdf_resolution_elevation
    fine_el = jnp.clip(
        jnp.floor(rel_el / max(lidar.fov_vert_rad.span, 1e-8) * res_el).astype(jnp.int32),
        0,
        res_el - 1,
    )
    tile_el = jnp.clip(tiling.cdf_elevation[fine_el], 0, tiling.n_bins_elevation - 1)
    tile_az = jnp.clip(
        jnp.floor(rel_az / max(lidar.fov_horiz_rad.span, 1e-8) * tiling.n_bins_azimuth).astype(
            jnp.int32
        ),
        0,
        tiling.n_bins_azimuth - 1,
    )
    return LidarSampleTileIdReturn(tile_ids_el=tile_el, tile_ids_az=tile_az, valid=valid)


def _isect_tiles_lidar(
    lidar: RowOffsetStructuredSpinningLidarModelParametersExt,
    means2d: Array,
    radii: Array,
    depths: Array,
    sort: bool = True,
    segmented: bool = False,
    packed: bool = False,
    n_images: int | None = None,
    image_ids: Array | None = None,
    gaussian_ids: Array | None = None,
    *,
    max_isects: int | None = None,
) -> tuple[Array, Array, Array]:
    """Pure-JAX spinning LiDAR angular tile intersection (JIT-compatible, GPU+CPU)."""
    del segmented
    x64 = bool(jax.config.jax_enable_x64)
    key_dtype = jnp.int64 if x64 else jnp.uint32
    orig_shape = depths.shape
    tiling = lidar.tiling
    n_az = int(tiling.n_bins_azimuth)
    n_el = int(tiling.n_bins_elevation)
    res_el = int(tiling.cdf_resolution_elevation)
    res_az = int(tiling.cdf_resolution_azimuth)
    cdf_el = jnp.asarray(tiling.cdf_elevation, dtype=jnp.int32)
    cdf_mask = jnp.asarray(tiling.cdf_dense_ray_mask, dtype=jnp.int32)

    if packed:
        if n_images is None or image_ids is None or gaussian_ids is None:
            raise ValueError("packed=True requires n_images, image_ids, and gaussian_ids")
        m2d = jnp.asarray(means2d, dtype=jnp.float32)
        rad = jnp.asarray(radii, dtype=jnp.int32)
        dep = jnp.asarray(depths, dtype=jnp.float32)
        img_ids = jnp.asarray(image_ids, dtype=jnp.uint32)
        m_entries = int(dep.shape[0])
    else:
        n_gauss = int(depths.shape[-1])
        n_imgs = int(math.prod(depths.shape[:-1])) if depths.ndim > 1 else 1
        m_entries = n_imgs * n_gauss
        m2d = jnp.asarray(means2d, dtype=jnp.float32).reshape(m_entries, 2)
        rad = jnp.asarray(radii, dtype=jnp.int32).reshape(m_entries, 2)
        dep = jnp.asarray(depths, dtype=jnp.float32).reshape(m_entries)
        img_ids = jnp.repeat(jnp.arange(n_imgs, dtype=jnp.uint32), n_gauss)

    if m_entries == 0:
        return (
            jnp.zeros(orig_shape, dtype=jnp.int32),
            jnp.zeros((0,), dtype=key_dtype),
            jnp.zeros((0,), dtype=jnp.int32),
        )

    scale = float(ANGLE_TO_PIXEL_SCALING_FACTOR)
    two_pi_s = 2.0 * math.pi * scale
    fov_az_span_s = max(float(lidar.fov_horiz_rad.span) * scale, 1e-6)
    fov_el_span_s = max(float(lidar.fov_vert_rad.span) * scale, 1e-6)
    num_tiles = n_az * n_el
    tile_n_bits = bits_for_count(num_tiles)
    raw_dep_u32 = jax.lax.bitcast_convert_type(dep, jnp.uint32)
    depth_u32 = raw_dep_u32 ^ jnp.where(
        (raw_dep_u32 >> jnp.uint32(31)) != jnp.uint32(0),
        jnp.uint32(0xFFFFFFFF),
        jnp.uint32(0x80000000),
    )

    valid = (rad[:, 0] > 0) & (rad[:, 1] > 0)
    az_s = m2d[:, 0]
    el_s = m2d[:, 1]
    rx = rad[:, 0].astype(jnp.float32)
    ry = rad[:, 1].astype(jnp.float32)

    if lidar.fov_horiz_rad.direction == SpinningDirection.COUNTER_CLOCKWISE:
        rel_az = jnp.mod(az_s - float(lidar.fov_horiz_rad.start) * scale, two_pi_s)
    else:
        rel_az = jnp.mod(float(lidar.fov_horiz_rad.start) * scale - az_s, two_pi_s)
    if lidar.fov_vert_rad.direction == SpinningDirection.COUNTER_CLOCKWISE:
        rel_el = jnp.mod(el_s - float(lidar.fov_vert_rad.start) * scale, two_pi_s)
    else:
        rel_el = jnp.mod(float(lidar.fov_vert_rad.start) * scale - el_s, two_pi_s)
    rel_el = jnp.where(rel_el > two_pi_s - ry, rel_el - two_pi_s, rel_el)

    el_beg = jnp.maximum(0.0, rel_el - ry)
    el_end = jnp.minimum(fov_el_span_s, rel_el + ry)
    d_el_beg = jnp.clip(jnp.floor(el_beg / fov_el_span_s * res_el).astype(jnp.int32), 0, res_el)
    d_el_end = jnp.clip(jnp.ceil(el_end / fov_el_span_s * res_el).astype(jnp.int32), 0, res_el)
    el_ok = valid & (el_end > el_beg) & (d_el_end > d_el_beg)
    bin_el_beg = cdf_el[jnp.minimum(d_el_beg, res_el - 1)]
    bin_el_end = jnp.minimum(cdf_el[jnp.maximum(d_el_end - 1, 0)] + 1, n_el)
    el_ok = el_ok & (bin_el_end > bin_el_beg)

    # Periodic azimuth wraparound -> up to 2 regions [rb0, re0) and [rb1, re1)
    az_beg_raw = rel_az - rx
    az_end_raw = rel_az + rx
    full_cover = (az_beg_raw <= 0.0) & (az_end_raw >= fov_az_span_s)
    neg_wrap = (~full_cover) & (az_beg_raw < 0.0)
    pos_wrap = (~full_cover) & (~neg_wrap) & (az_end_raw > two_pi_s)

    rb0 = jnp.where(
        full_cover | neg_wrap,
        0.0,
        jnp.where(pos_wrap, jnp.maximum(0.0, az_beg_raw), jnp.maximum(0.0, az_beg_raw)),
    )
    re0 = jnp.where(
        full_cover,
        fov_az_span_s,
        jnp.where(
            neg_wrap,
            jnp.minimum(fov_az_span_s, az_end_raw),
            jnp.where(
                pos_wrap,
                jnp.minimum(fov_az_span_s, two_pi_s),
                jnp.minimum(fov_az_span_s, az_end_raw),
            ),
        ),
    )
    rb1 = jnp.where(
        neg_wrap,
        az_beg_raw + two_pi_s,
        jnp.where(pos_wrap, 0.0, 0.0),
    )
    re1 = jnp.where(
        neg_wrap,
        fov_az_span_s,
        jnp.where(pos_wrap, jnp.minimum(fov_az_span_s, az_end_raw - two_pi_s), 0.0),
    )

    az_bins = jnp.arange(n_az, dtype=jnp.int32)[None, :]  # [1, n_az]

    def _region_az_mask(rb: Array, re: Array) -> Array:
        non_empty = el_ok & (re > rb)
        d_b = jnp.clip(jnp.floor(rb / fov_az_span_s * res_az).astype(jnp.int32), 0, res_az)
        d_e = jnp.clip(jnp.ceil(re / fov_az_span_s * res_az).astype(jnp.int32), 0, res_az)
        has_rays = has_any_rays_in_tile(cdf_mask, d_el_beg, d_el_end, d_b, d_e, full_cover)
        ok = non_empty & has_rays
        b_b = jnp.clip(jnp.floor(rb / fov_az_span_s * n_az).astype(jnp.int32), 0, n_az)
        b_e = jnp.clip(jnp.ceil(re / fov_az_span_s * n_az).astype(jnp.int32), 0, n_az)
        return ok[:, None] & (az_bins >= b_b[:, None]) & (az_bins < b_e[:, None])

    az_mask = _region_az_mask(rb0, re0) | _region_az_mask(rb1, re1)  # [M, n_az]
    el_bins = jnp.arange(n_el, dtype=jnp.int32)[None, :]
    el_mask = el_ok[:, None] & (el_bins >= bin_el_beg[:, None]) & (el_bins < bin_el_end[:, None])

    tile_hit = el_mask[:, :, None] & az_mask[:, None, :]  # [M, n_el, n_az]
    tile_hit_flat = tile_hit.reshape(m_entries, num_tiles)
    tiles_per_gauss = jnp.sum(tile_hit_flat.astype(jnp.int32), axis=-1)
    cum = jnp.cumsum(tiles_per_gauss, dtype=jnp.int32)
    starts = cum - tiles_per_gauss

    is_padded = max_isects is not None
    if max_isects is None:
        if isinstance(cum, jax.core.Tracer):
            alloc = min(m_entries * num_tiles, max(m_entries * 64, 4096))
            is_padded = True
        else:
            total = int(cum[-1])
            if total == 0:
                return (
                    tiles_per_gauss.reshape(orig_shape),
                    jnp.zeros((0,), dtype=key_dtype),
                    jnp.zeros((0,), dtype=jnp.int32),
                )
            alloc = total
    else:
        alloc = int(max_isects)
        if alloc <= 0:
            return (
                tiles_per_gauss.reshape(orig_shape),
                jnp.zeros((0,), dtype=key_dtype),
                jnp.zeros((0,), dtype=jnp.int32),
            )

    # Compact per-Gaussian hit tile indices via cumsum rank lookup
    slots = jnp.arange(alloc, dtype=jnp.int32)
    g_idx = jnp.searchsorted(cum, slots, side="right")
    in_bounds = g_idx < m_entries
    safe_g = jnp.minimum(g_idx, m_entries - 1)
    local_rank = slots - starts[safe_g]

    row_hits = tile_hit_flat[safe_g]  # [alloc, num_tiles]
    row_rank = jnp.cumsum(row_hits.astype(jnp.int32), axis=-1) - 1
    tids = jnp.argmax(row_hits & (row_rank == local_rank[:, None]), axis=-1).astype(jnp.uint32)

    tile_keys = jnp.where(
        in_bounds,
        (img_ids[safe_g] << jnp.uint32(tile_n_bits)) | tids,
        jnp.uint32(0xFFFFFFFF),
    )
    depth_keys = jnp.where(in_bounds, depth_u32[safe_g], jnp.uint32(0xFFFFFFFF))
    flatten_ids = jnp.where(in_bounds, safe_g, jnp.int32(-1))

    if sort:
        tile_keys, depth_keys, flatten_ids = jax.lax.sort(
            (tile_keys, depth_keys, flatten_ids), num_keys=2, is_stable=True
        )
    if x64:
        isect_out = (tile_keys.astype(jnp.int64) << jnp.int64(32)) | depth_keys.astype(jnp.int64)
    else:
        isect_out = tile_keys
    del is_padded
    return tiles_per_gauss.reshape(orig_shape), isect_out, flatten_ids
