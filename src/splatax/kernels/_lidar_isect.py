# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL spinning-LiDAR tile intersection kernels."""

from __future__ import annotations

import functools
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.math as cmath
import jax
import jax.numpy as jnp
from jax import Array

from .._backend_utils import _check_isects, _isect_end_offsets
from .._constants import (
    ANGLE_TO_PIXEL_SCALING_FACTOR,
    bits_for_count,
)
from .._lidar import (
    RowOffsetStructuredSpinningLidarModelParametersExt,
    SpinningDirection,
)
from .isect import _bucket_pairs
from .pair_sort import sort_pairs_by_tile

_TWO_PI = 6.283185307179586


@cute.jit
def _pos_mod_f32(x, period):
    return x - period * cmath.floor(x / period)


@cute.jit
def _region_az_bins_cute(
    rb,
    re,
    el_ok,
    full_cover,
    d_el_beg,
    d_el_end,
    cdf_mask: cute.Tensor,
    fov_az_span_s,
    res_az: int,
    n_az: int,
):
    b_b = cutlass.Int32(0)
    b_e = cutlass.Int32(0)
    if el_ok and re > rb:
        f_res_az = cute.Float32(res_az)
        inv_span = cute.Float32(1.0) / fov_az_span_s
        d_b = cutlass.Int32(cmath.floor(rb * inv_span * f_res_az))
        d_e = cutlass.Int32(cmath.ceil(re * inv_span * f_res_az))
        d_b = cute.max(cutlass.Int32(0), cute.min(cutlass.Int32(res_az), d_b))
        d_e = cute.max(cutlass.Int32(0), cute.min(cutlass.Int32(res_az), d_e))
        has_rays = False
        if full_cover:
            has_rays = d_el_end > d_el_beg
        elif d_el_end > d_el_beg and d_e > d_b:
            stride = res_az + 1
            cnt = (
                cdf_mask[d_el_end * stride + d_e]
                - cdf_mask[d_el_beg * stride + d_e]
                - cdf_mask[d_el_end * stride + d_b]
                + cdf_mask[d_el_beg * stride + d_b]
            )
            has_rays = cnt > cutlass.Int32(0)
        if has_rays:
            f_n_az = cute.Float32(n_az)
            bb = cutlass.Int32(cmath.floor(rb * inv_span * f_n_az))
            be = cutlass.Int32(cmath.ceil(re * inv_span * f_n_az))
            bb = cute.max(cutlass.Int32(0), cute.min(cutlass.Int32(n_az), bb))
            be = cute.max(cutlass.Int32(0), cute.min(cutlass.Int32(n_az), be))
            if be > bb:
                b_b = bb
                b_e = be
    return b_b, b_e


@cute.kernel
def _lidar_isect_count_kernel(
    means2d: cute.Tensor,  # [M * 2] f32
    radii: cute.Tensor,  # [M * 2] i32
    cdf_el: cute.Tensor,  # [res_el] i32
    cdf_mask: cute.Tensor,  # [(res_el + 1) * (res_az + 1)] i32
    out_counts: cute.Tensor,  # [M] i32
    out_bounds: cute.Tensor,  # [M * 6] i32: [el_b, el_e, az0_b, az0_e, az1_b, az1_e]
    m_entries: int,
    n_el: int,
    n_az: int,
    res_el: int,
    res_az: int,
    fov_az_start_s: float,
    fov_az_span_s: float,
    fov_el_start_s: float,
    fov_el_span_s: float,
    is_ccw: cutlass.Constexpr,
    el_ccw: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    idx = bidx * 256 + tid
    if idx < m_entries:
        rx_i = radii[idx * 2]
        ry_i = radii[idx * 2 + 1]
        el_b_out = cutlass.Int32(0)
        el_e_out = cutlass.Int32(0)
        a0_b = cutlass.Int32(0)
        a0_e = cutlass.Int32(0)
        a1_b = cutlass.Int32(0)
        a1_e = cutlass.Int32(0)
        cnt_out = cutlass.Int32(0)

        if rx_i > cutlass.Int32(0) and ry_i > cutlass.Int32(0):
            az_s = means2d[idx * 2]
            el_s = means2d[idx * 2 + 1]
            rx = cute.Float32(rx_i)
            ry = cute.Float32(ry_i)
            two_pi_s = cute.Float32(_TWO_PI * ANGLE_TO_PIXEL_SCALING_FACTOR)
            zero = cute.Float32(0.0)

            rel_az = _pos_mod_f32(
                az_s - fov_az_start_s if cutlass.const_expr(is_ccw) else fov_az_start_s - az_s,
                two_pi_s,
            )
            rel_el = _pos_mod_f32(
                el_s - fov_el_start_s if cutlass.const_expr(el_ccw) else fov_el_start_s - el_s,
                two_pi_s,
            )
            if rel_el > two_pi_s - ry:
                rel_el = rel_el - two_pi_s

            el_beg = cute.max(zero, rel_el - ry)
            el_end = cute.min(fov_el_span_s, rel_el + ry)
            f_res_el = cute.Float32(res_el)
            inv_el = cute.Float32(1.0) / fov_el_span_s
            d_el_beg = cutlass.Int32(cmath.floor(el_beg * inv_el * f_res_el))
            d_el_end = cutlass.Int32(cmath.ceil(el_end * inv_el * f_res_el))
            d_el_beg = cute.max(cutlass.Int32(0), cute.min(cutlass.Int32(res_el), d_el_beg))
            d_el_end = cute.max(cutlass.Int32(0), cute.min(cutlass.Int32(res_el), d_el_end))
            el_ok = el_end > el_beg and d_el_end > d_el_beg
            if el_ok:
                el_lo = cdf_el[cute.min(d_el_beg, cutlass.Int32(res_el - 1))]
                el_hi = cute.min(
                    cdf_el[cute.max(d_el_end - cutlass.Int32(1), cutlass.Int32(0))]
                    + cutlass.Int32(1),
                    cutlass.Int32(n_el),
                )
                if el_hi > el_lo:
                    az_beg_raw = rel_az - rx
                    az_end_raw = rel_az + rx
                    full_cover = az_beg_raw <= zero and az_end_raw >= fov_az_span_s
                    neg_wrap = (not full_cover) and (az_beg_raw < zero)
                    pos_wrap = (not full_cover) and (not neg_wrap) and (az_end_raw > two_pi_s)

                    rb0 = zero if (full_cover or neg_wrap) else cute.max(zero, az_beg_raw)
                    re0 = fov_az_span_s
                    if full_cover:
                        re0 = fov_az_span_s
                    elif neg_wrap:
                        re0 = cute.min(fov_az_span_s, az_end_raw)
                    elif pos_wrap:
                        re0 = cute.min(fov_az_span_s, two_pi_s)
                    else:
                        re0 = cute.min(fov_az_span_s, az_end_raw)

                    rb1 = zero
                    re1 = zero
                    if neg_wrap:
                        rb1 = az_beg_raw + two_pi_s
                        re1 = fov_az_span_s
                    elif pos_wrap:
                        rb1 = zero
                        re1 = cute.min(fov_az_span_s, az_end_raw - two_pi_s)

                    b0_b, b0_e = _region_az_bins_cute(
                        rb0,
                        re0,
                        True,
                        full_cover,
                        d_el_beg,
                        d_el_end,
                        cdf_mask,
                        fov_az_span_s,
                        res_az,
                        n_az,
                    )
                    b1_b, b1_e = _region_az_bins_cute(
                        rb1,
                        re1,
                        True,
                        full_cover,
                        d_el_beg,
                        d_el_end,
                        cdf_mask,
                        fov_az_span_s,
                        res_az,
                        n_az,
                    )

                    # Canonicalize union [b0_b, b0_e) U [b1_b, b1_e) into <= 2 disjoint sorted spans.
                    has0 = b0_e > b0_b
                    has1 = b1_e > b1_b
                    if has0 and has1:
                        lo_b = b0_b if b0_b <= b1_b else b1_b
                        lo_e = b0_e if b0_b <= b1_b else b1_e
                        hi_b = b1_b if b0_b <= b1_b else b0_b
                        hi_e = b1_e if b0_b <= b1_b else b0_e
                        if hi_b <= lo_e:
                            a0_b = lo_b
                            a0_e = cute.max(lo_e, hi_e)
                        else:
                            a0_b = lo_b
                            a0_e = lo_e
                            a1_b = hi_b
                            a1_e = hi_e
                    elif has0:
                        a0_b = b0_b
                        a0_e = b0_e
                    elif has1:
                        a0_b = b1_b
                        a0_e = b1_e

                    n_az_hit = (a0_e - a0_b) + (a1_e - a1_b)
                    if n_az_hit > cutlass.Int32(0):
                        el_b_out = el_lo
                        el_e_out = el_hi
                        cnt_out = (el_hi - el_lo) * n_az_hit

        out_counts[idx] = cnt_out
        bb = idx * 6
        out_bounds[bb] = el_b_out
        out_bounds[bb + 1] = el_e_out
        out_bounds[bb + 2] = a0_b
        out_bounds[bb + 3] = a0_e
        out_bounds[bb + 4] = a1_b
        out_bounds[bb + 5] = a1_e


@cute.kernel
def _lidar_isect_emit_kernel(
    bounds: cute.Tensor,  # [M * 6] i32
    img_ids: cute.Tensor,  # [M] i32 or [1]
    order: cute.Tensor,  # [M] i32 or [1]
    counts_ord: cute.Tensor,  # [M] i32
    end_offsets_ord: cute.Tensor,  # [M] i32
    out_keys: cute.Tensor,  # [alloc] u32
    out_fids: cute.Tensor,  # [alloc] i32
    m_entries: int,
    n_gauss_per_img: int,
    n_az: int,
    tile_n_bits: cutlass.Constexpr,
    alloc_pairs: int,
    packed: cutlass.Constexpr,
    use_radix: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    ord_i = bidx * 256 + tid
    if ord_i < m_entries:
        cnt = counts_ord[ord_i]
        if cnt > cutlass.Int32(0):
            g = order[ord_i] if cutlass.const_expr(use_radix) else ord_i
            img_id = img_ids[g] if cutlass.const_expr(packed) else (g // n_gauss_per_img)
            img_prefix = cutlass.Uint32(img_id) << cutlass.Uint32(tile_n_bits)
            bb = g * 6
            el_b = bounds[bb]
            el_e = bounds[bb + 1]
            a0_b = bounds[bb + 2]
            a0_e = bounds[bb + 3]
            a1_b = bounds[bb + 4]
            a1_e = bounds[bb + 5]
            slot = end_offsets_ord[ord_i] - cnt
            for el_i in range(el_b, el_e):
                row_base = el_i * n_az
                for az_i in range(a0_b, a0_e):
                    if slot >= cutlass.Int32(0) and slot < alloc_pairs:
                        out_keys[slot] = img_prefix | cutlass.Uint32(row_base + az_i)
                        out_fids[slot] = cutlass.Int32(g)
                    slot += 1
                for az_i in range(a1_b, a1_e):
                    if slot >= cutlass.Int32(0) and slot < alloc_pairs:
                        out_keys[slot] = img_prefix | cutlass.Uint32(row_base + az_i)
                        out_fids[slot] = cutlass.Int32(g)
                    slot += 1


@cute.jit
def _launch_lidar_count(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    radii: cute.Tensor,
    cdf_el: cute.Tensor,
    cdf_mask: cute.Tensor,
    out_counts: cute.Tensor,
    out_bounds: cute.Tensor,
    *,
    m_entries: int,
    n_el: int,
    n_az: int,
    res_el: int,
    res_az: int,
    fov_az_start_s: float,
    fov_az_span_s: float,
    fov_el_start_s: float,
    fov_el_span_s: float,
    is_ccw: cutlass.Constexpr,
    el_ccw: cutlass.Constexpr,
):
    if m_entries > 0:
        _lidar_isect_count_kernel(
            means2d,
            radii,
            cdf_el,
            cdf_mask,
            out_counts,
            out_bounds,
            m_entries,
            n_el,
            n_az,
            res_el,
            res_az,
            fov_az_start_s,
            fov_az_span_s,
            fov_el_start_s,
            fov_el_span_s,
            is_ccw,
            el_ccw,
        ).launch(grid=[(m_entries + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@cute.jit
def _launch_lidar_emit(
    stream: cuda.CUstream,
    bounds: cute.Tensor,
    img_ids: cute.Tensor,
    order: cute.Tensor,
    counts_ord: cute.Tensor,
    end_offsets_ord: cute.Tensor,
    out_keys: cute.Tensor,
    out_fids: cute.Tensor,
    *,
    m_entries: int,
    n_gauss_per_img: int,
    n_az: int,
    tile_n_bits: cutlass.Constexpr,
    alloc_pairs: int,
    packed: cutlass.Constexpr,
    use_radix: cutlass.Constexpr,
):
    if m_entries > 0 and alloc_pairs > 0:
        _lidar_isect_emit_kernel(
            bounds,
            img_ids,
            order,
            counts_ord,
            end_offsets_ord,
            out_keys,
            out_fids,
            m_entries,
            n_gauss_per_img,
            n_az,
            tile_n_bits,
            alloc_pairs,
            packed,
            use_radix,
        ).launch(grid=[(m_entries + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=128)
def _get_lidar_count_call(
    m_entries: int,
    n_el: int,
    n_az: int,
    res_el: int,
    res_az: int,
    fov_az_start_s: float,
    fov_az_span_s: float,
    fov_el_start_s: float,
    fov_el_span_s: float,
    is_ccw: bool,
    el_ccw: bool,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        _launch_lidar_count,
        compile_key=_launch_lidar_count,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((m_entries,), jnp.int32),
            jax.ShapeDtypeStruct((m_entries * 6,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        m_entries=m_entries,
        n_el=n_el,
        n_az=n_az,
        res_el=res_el,
        res_az=res_az,
        fov_az_start_s=fov_az_start_s,
        fov_az_span_s=fov_az_span_s,
        fov_el_start_s=fov_el_start_s,
        fov_el_span_s=fov_el_span_s,
        is_ccw=is_ccw,
        el_ccw=el_ccw,
    )


@functools.lru_cache(maxsize=128)
def _get_lidar_emit_call(
    m_entries: int,
    n_gauss_per_img: int,
    n_az: int,
    tile_n_bits: int,
    alloc_pairs: int,
    packed: bool,
    use_radix: bool,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        _launch_lidar_emit,
        compile_key=_launch_lidar_emit,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((alloc_pairs,), jnp.uint32),
            jax.ShapeDtypeStruct((alloc_pairs,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        m_entries=m_entries,
        n_gauss_per_img=n_gauss_per_img,
        n_az=n_az,
        tile_n_bits=tile_n_bits,
        alloc_pairs=alloc_pairs,
        packed=packed,
        use_radix=use_radix,
    )


def isect_tiles_lidar_cute(
    lidar: RowOffsetStructuredSpinningLidarModelParametersExt,
    means2d: Array,
    radii: Array,
    depths: Array,
    sort: bool = True,
    packed: bool = False,
    n_images: int | None = None,
    image_ids: Array | None = None,
    *,
    max_isects: int | None = None,
    skip_tail: bool = False,
    return_pair_count: bool = False,
    return_required: bool = False,
):
    """O(M + alloc) CuTe DSL GPU Spinning LiDAR tile intersection."""
    x64 = bool(jax.config.jax_enable_x64)
    key_dtype = jnp.int64 if x64 else jnp.uint32
    orig_shape = depths.shape
    tiling = lidar.tiling
    n_az = int(tiling.n_bins_azimuth)
    n_el = int(tiling.n_bins_elevation)
    res_el = int(tiling.cdf_resolution_elevation)
    res_az = int(tiling.cdf_resolution_azimuth)
    cdf_el = jnp.asarray(tiling.cdf_elevation, dtype=jnp.int32).reshape(-1)
    cdf_mask = jnp.asarray(tiling.cdf_dense_ray_mask, dtype=jnp.int32).reshape(-1)

    if packed:
        if n_images is None or image_ids is None:
            raise ValueError("packed=True requires n_images and image_ids")
        n_imgs = int(n_images)
        n_gauss_per_img = 1
        m_entries = int(depths.shape[0])
        img_1d = jnp.asarray(image_ids, dtype=jnp.int32).reshape(-1)
    else:
        n_gauss_per_img = int(depths.shape[-1])
        n_imgs = int(math.prod(depths.shape[:-1])) if depths.ndim > 1 else 1
        m_entries = n_imgs * n_gauss_per_img
        img_1d = jnp.zeros((1,), dtype=jnp.int32)

    if m_entries == 0:
        res_empty = (
            jnp.zeros(orig_shape, dtype=jnp.int32),
            jnp.zeros((0,), dtype=key_dtype),
            jnp.zeros((0,), dtype=jnp.int32),
        )
        if return_required:
            return (*res_empty, jnp.zeros((1,), dtype=jnp.int32), jnp.zeros((1,), dtype=jnp.int32))
        if return_pair_count:
            return (*res_empty, jnp.zeros((1,), dtype=jnp.int32))
        return res_empty

    m2d_1d = jnp.asarray(means2d, dtype=jnp.float32).reshape(-1)
    rad_1d = jnp.asarray(radii, dtype=jnp.int32).reshape(-1)
    dep_1d = jnp.asarray(depths, dtype=jnp.float32).reshape(-1)

    scale = float(ANGLE_TO_PIXEL_SCALING_FACTOR)
    fov_az_start_s = float(lidar.fov_horiz_rad.start) * scale
    fov_az_span_s = max(float(lidar.fov_horiz_rad.span) * scale, 1e-6)
    fov_el_start_s = float(lidar.fov_vert_rad.start) * scale
    fov_el_span_s = max(float(lidar.fov_vert_rad.span) * scale, 1e-6)
    is_ccw = lidar.fov_horiz_rad.direction == SpinningDirection.COUNTER_CLOCKWISE
    el_ccw = lidar.fov_vert_rad.direction == SpinningDirection.COUNTER_CLOCKWISE

    count_call = _get_lidar_count_call(
        m_entries,
        n_el,
        n_az,
        res_el,
        res_az,
        fov_az_start_s,
        fov_az_span_s,
        fov_el_start_s,
        fov_el_span_s,
        is_ccw,
        el_ccw,
    )
    counts, bounds = count_call(m2d_1d, rad_1d, cdf_el, cdf_mask)

    num_tiles = n_el * n_az
    tile_n_bits = bits_for_count(num_tiles)
    num_tile_keys = n_imgs << tile_n_bits
    use_radix = bool(sort) and (not x64) and (num_tile_keys <= 16_777_216)

    if use_radix:
        order = jnp.argsort(dep_1d, stable=True).astype(jnp.int32)
        counts_ord = counts[order]
    else:
        order = jnp.zeros((1,), dtype=jnp.int32)
        counts_ord = counts

    end_offsets_ord = _isect_end_offsets(counts_ord, num_tiles)
    pair_count = end_offsets_ord[-1]

    slice_exact: int | None = None
    is_padded = max_isects is not None
    if max_isects is None:
        if isinstance(end_offsets_ord, jax.core.Tracer):
            alloc_pairs = min(m_entries * num_tiles, max(m_entries * 64, 8192))
            is_padded = True
        else:
            total = _check_isects(int(pair_count))
            if total == 0:
                res_zero = (
                    counts.reshape(orig_shape),
                    jnp.zeros((0,), dtype=key_dtype),
                    jnp.zeros((0,), dtype=jnp.int32),
                )
                if return_required:
                    return (
                        *res_zero,
                        jnp.zeros((1,), dtype=jnp.int32),
                        jnp.zeros((1,), dtype=jnp.int32),
                    )
                if return_pair_count:
                    return (*res_zero, jnp.zeros((1,), dtype=jnp.int32))
                return res_zero
            alloc_pairs = _bucket_pairs(total)
            slice_exact = total
            is_padded = alloc_pairs > total
    else:
        alloc_pairs = int(max_isects)
        if alloc_pairs <= 0:
            res_zero = (
                counts.reshape(orig_shape),
                jnp.zeros((0,), dtype=key_dtype),
                jnp.zeros((0,), dtype=jnp.int32),
            )
            if return_required:
                return (*res_zero, jnp.zeros((1,), dtype=jnp.int32), pair_count.reshape(1))
            if return_pair_count:
                return (*res_zero, jnp.zeros((1,), dtype=jnp.int32))
            return res_zero

    clamped_pair_count = jnp.minimum(pair_count, jnp.int32(alloc_pairs))

    emit_call = _get_lidar_emit_call(
        m_entries,
        n_gauss_per_img,
        n_az,
        tile_n_bits,
        alloc_pairs,
        packed,
        use_radix,
    )
    tile_keys, flatten_ids = emit_call(bounds, img_1d, order, counts_ord, end_offsets_ord)

    def _sortable_depth_u32(d: Array) -> Array:
        raw = jax.lax.bitcast_convert_type(d.astype(jnp.float32), jnp.uint32)
        return raw ^ jnp.where(
            (raw >> jnp.uint32(31)) != jnp.uint32(0),
            jnp.uint32(0xFFFFFFFF),
            jnp.uint32(0x80000000),
        )

    if use_radix:
        need_fill_tail = is_padded and slice_exact is None and not (skip_tail and not x64)
        tile_keys, flatten_ids = sort_pairs_by_tile(
            tile_keys,
            flatten_ids,
            clamped_pair_count,
            num_tile_keys,
            fill_tail=need_fill_tail,
        )
    elif sort:
        slots = jnp.arange(alloc_pairs, dtype=jnp.int32)
        in_range = slots < clamped_pair_count
        tile_keys = jnp.where(in_range, tile_keys, jnp.uint32(0xFFFFFFFF))
        flatten_ids = jnp.where(in_range, flatten_ids, jnp.int32(-1))
        depth_u32 = _sortable_depth_u32(dep_1d)
        safe_g = jnp.maximum(flatten_ids, 0)
        depth_keys = jnp.where(in_range, depth_u32[safe_g], jnp.uint32(0xFFFFFFFF))
        tile_keys, depth_keys, flatten_ids = jax.lax.sort(
            (tile_keys, depth_keys, flatten_ids), num_keys=2, is_stable=True
        )
        if x64:
            tile_keys = (tile_keys.astype(jnp.int64) << jnp.int64(32)) | depth_keys.astype(
                jnp.int64
            )
    else:
        slots = jnp.arange(alloc_pairs, dtype=jnp.int32)
        in_range = slots < clamped_pair_count
        tile_keys = jnp.where(in_range, tile_keys, jnp.uint32(0xFFFFFFFF))
        flatten_ids = jnp.where(in_range, flatten_ids, jnp.int32(-1))
        if x64:
            depth_u32 = _sortable_depth_u32(dep_1d)
            safe_g = jnp.maximum(flatten_ids, 0)
            depth_keys = jnp.where(in_range, depth_u32[safe_g], jnp.uint32(0xFFFFFFFF))
            tile_keys = (tile_keys.astype(jnp.int64) << jnp.int64(32)) | depth_keys.astype(
                jnp.int64
            )

    if slice_exact is not None:
        tile_keys = tile_keys[:slice_exact]
        flatten_ids = flatten_ids[:slice_exact]

    res = (counts.reshape(orig_shape), tile_keys, flatten_ids)
    if return_required:
        # Unclamped pair count == the ``max_isects`` this input needs to avoid truncation.
        return (*res, clamped_pair_count.reshape(1), pair_count.reshape(1))
    if return_pair_count:
        return (*res, clamped_pair_count.reshape(1))
    return res
