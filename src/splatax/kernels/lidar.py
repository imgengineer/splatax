# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL GPU kernels for Spinning LiDAR tile intersection and Eval3D LiDAR rasterization."""

from __future__ import annotations

import functools
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.math as cmath
import jax
import jax.numpy as jnp
from cutlass.memory import SmemAllocator
from jax import Array

from .._constants import (
    ALPHA_THRESHOLD,
    ANGLE_TO_PIXEL_SCALING_FACTOR,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    TRANSMITTANCE_THRESHOLD,
    bits_for_count,
)
from .._lidar import RowOffsetStructuredSpinningLidarModelParametersExt, SpinningDirection
from .._math import _normalize_backgrounds, _normalize_tile_masks
from ..pallas._vma import vary_outputs, vma_bwd, vma_fwd
from ._common import (
    _NEG_HALF_LOG2E,
    _fill_vec4_f32,
    _fill_vec4_i32,
    _red_add_gpu,
    _syncthreads_or,
    _warp_sum,
    _zero_vec4,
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

    end_offsets_ord = jnp.cumsum(counts_ord, dtype=jnp.int32)
    pair_count = end_offsets_ord[-1]

    slice_exact: int | None = None
    is_padded = max_isects is not None
    if max_isects is None:
        if isinstance(end_offsets_ord, jax.core.Tracer):
            alloc_pairs = min(m_entries * num_tiles, max(m_entries * 64, 8192))
            is_padded = True
        else:
            total = int(pair_count)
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


# ---------------------------------------------------------------------------
# CuTe DSL GPU Eval3D Spinning LiDAR Rasterizer (Forward + Analytical Backward)
# ---------------------------------------------------------------------------


@cute.kernel
def _init_lidar_fwd_kernel(
    out_rgb: cute.Tensor,
    out_alpha: cute.Tensor,
    out_final_t: cute.Tensor,
    out_last_local: cute.Tensor,
    out_counts: cute.Tensor,
    out_normals: cute.Tensor,
    n_rgb: int,
    n_pix: int,
    n_nor: int,
    return_normals: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    z_f = cute.Float32(0.0)
    one_f = cute.Float32(1.0)
    neg1_i = cutlass.Int32(-1)
    zero_i = cutlass.Int32(0)
    _zero_vec4(out_rgb, n_rgb, i, z_f)
    _zero_vec4(out_alpha, n_pix, i, z_f)
    _fill_vec4_f32(out_final_t, n_pix, i, one_f)
    _fill_vec4_i32(out_last_local, n_pix, i, neg1_i)
    _fill_vec4_i32(out_counts, n_pix, i, zero_i)
    if cutlass.const_expr(return_normals):
        _zero_vec4(out_normals, n_nor, i, z_f)


@cute.kernel
def _zero_lidar_bwd_grads_kernel(
    out_gm: cute.Tensor,
    out_gq: cute.Tensor,
    out_gs: cute.Tensor,
    out_gcol: cute.Tensor,
    out_gop: cute.Tensor,
    out_gbg: cute.Tensor,
    out_gro: cute.Tensor,
    out_grd: cute.Tensor,
    n_bn3: int,
    n_bn4: int,
    n_gcol: int,
    n_gop: int,
    n_gbg: int,
    n_ray3: int,
    has_bg: cutlass.Constexpr,
    compute_ray_grad: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    z = cute.Float32(0.0)
    _zero_vec4(out_gm, n_bn3, i, z)
    _zero_vec4(out_gq, n_bn4, i, z)
    _zero_vec4(out_gs, n_bn3, i, z)
    _zero_vec4(out_gcol, n_gcol, i, z)
    _zero_vec4(out_gop, n_gop, i, z)
    if cutlass.const_expr(has_bg):
        _zero_vec4(out_gbg, n_gbg, i, z)
    if cutlass.const_expr(compute_ray_grad):
        _zero_vec4(out_gro, n_ray3, i, z)
        _zero_vec4(out_grd, n_ray3, i, z)


@cute.kernel
def _eval3d_lidar_fwd_kernel(
    means: cute.Tensor,  # [B * N * 3]
    quats: cute.Tensor,  # [B * N * 4]
    scales: cute.Tensor,  # [B * N * 3]
    colors: cute.Tensor,  # [I * N * D]
    opacities: cute.Tensor,  # [I * N]
    ray_o: cute.Tensor,  # [I * H * W * 3]
    ray_d: cute.Tensor,  # [I * H * W * 3]
    ray_valid: cute.Tensor,  # [I * H * W] i8
    tiles_pack_info: cute.Tensor,  # [n_tiles * 2] i32
    tiles_to_elems: cute.Tensor,  # [n_elems * 2] i32 (col, row)
    offsets: cute.Tensor,  # [I * n_tiles] i32
    flatten_ids: cute.Tensor,  # [n_isects] i32
    backgrounds: cute.Tensor,  # [I * D] or [1]
    masks: cute.Tensor,  # [I * n_tiles] i8 or [1]
    pair_count: cute.Tensor,  # [1] i32
    out_rgb: cute.Tensor,  # [I * H * W * D]
    out_alpha: cute.Tensor,  # [I * H * W]
    out_normals: cute.Tensor,  # [I * H * W * 3] or [1]
    out_final_t: cute.Tensor,  # [I * H * W]
    out_last_local: cute.Tensor,  # [I * H * W] i32
    out_counts: cute.Tensor,  # [I * H * W] i32
    n_images: int,
    n_cameras: int,
    n_gauss_per_batch: int,
    width: int,
    height: int,
    n_tiles_per_img: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    use_hit_distance: cutlass.Constexpr,
    return_normals: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()

    fwd_batch: cutlass.Constexpr = 128 if cdim <= 8 else 64
    cache_col: cutlass.Constexpr = cdim <= 16
    smem = SmemAllocator()
    s_fgid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(fwd_batch))
    s_rs = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch * 9))
    s_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch * 3))
    s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
    s_s = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(fwd_batch * 3 if use_hit_distance else 1)
    )
    s_rn = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(fwd_batch * 3 if return_normals else 1)
    )
    s_col = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(fwd_batch * cdim if cache_col else 1)
    )

    img_id = tile_global // n_tiles_per_img
    b_idx = img_id // n_cameras
    local_tile = tile_global - img_id * n_tiles_per_img

    elem_offset = tiles_pack_info[local_tile * 2]
    elem_count = tiles_pack_info[local_tile * 2 + 1]

    if elem_count > cutlass.Int32(0):
        tile_enabled = True
        if cutlass.const_expr(has_mask):
            tile_enabled = masks[tile_global] != 0

        total_isects = (
            cute.min(cute.max(pair_count[0], cutlass.Int32(0)), cutlass.Int32(n_isects))
            if cutlass.const_expr(has_pair_count)
            else cutlass.Int32(n_isects)
        )
        start = cute.min(
            cute.max(cutlass.Int32(offsets[tile_global]), cutlass.Int32(0)), total_isects
        )
        end = (
            cute.min(cutlass.Int32(offsets[tile_global + 1]), total_isects)
            if (tile_global + 1 < n_images * n_tiles_per_img)
            else total_isects
        )
        if not tile_enabled or end < start:
            end = start

        stripe = cutlass.Int32(0)
        while stripe < elem_count:
            loc_e = stripe + tid
            in_elem = loc_e < elem_count
            px = cutlass.Int32(0)
            py = cutlass.Int32(0)
            pix_idx = cutlass.Int32(0)
            ro0 = cute.Float32(0.0)
            ro1 = cute.Float32(0.0)
            ro2 = cute.Float32(0.0)
            rd0 = cute.Float32(0.0)
            rd1 = cute.Float32(0.0)
            rd2 = cute.Float32(1.0)
            r_ok = False
            if in_elem:
                e_idx = elem_offset + loc_e
                px = tiles_to_elems[e_idx * 2]
                py = tiles_to_elems[e_idx * 2 + 1]
                pix_idx = (img_id * height + py) * width + px
                ro0 = ray_o[pix_idx * 3]
                ro1 = ray_o[pix_idx * 3 + 1]
                ro2 = ray_o[pix_idx * 3 + 2]
                rd0 = ray_d[pix_idx * 3]
                rd1 = ray_d[pix_idx * 3 + 1]
                rd2 = ray_d[pix_idx * 3 + 2]
                r_ok = ray_valid[pix_idx] != 0

            acc = cute.make_rmem_tensor(cdim, cutlass.Float32)
            for c in cutlass.range_constexpr(cdim):
                acc[c] = cute.Float32(0.0)
            n_acc0 = cute.Float32(0.0)
            n_acc1 = cute.Float32(0.0)
            n_acc2 = cute.Float32(0.0)
            T = cute.Float32(1.0)
            last_local = cutlass.Int32(-1)
            cnt = cutlass.Int32(0)
            done = (not in_elem) or (not r_ok)

            batch_start = start
            block_active = True
            while batch_start < end and block_active:
                batch_len = cute.min(cutlass.Int32(fwd_batch), end - batch_start)
                if tid < batch_len:
                    flat_g = flatten_ids[batch_start + tid]
                    s_fgid[tid] = flat_g
                    if flat_g >= cutlass.Int32(0):
                        bg_idx = b_idx * n_gauss_per_batch + (
                            flat_g - (flat_g // n_gauss_per_batch) * n_gauss_per_batch
                        )
                        qw = quats[bg_idx * 4]
                        qx = quats[bg_idx * 4 + 1]
                        qy = quats[bg_idx * 4 + 2]
                        qz = quats[bg_idx * 4 + 3]
                        qn_inv = cute.rsqrt(
                            cute.arch.fmax(
                                qw * qw + qx * qx + qy * qy + qz * qz, cute.Float32(1e-12)
                            )
                        )
                        w = qw * qn_inv
                        x = qx * qn_inv
                        y = qy * qn_inv
                        z = qz * qn_inv
                        r00 = cute.Float32(1.0) - cute.Float32(2.0) * (y * y + z * z)
                        r01 = cute.Float32(2.0) * (x * y - w * z)
                        r02 = cute.Float32(2.0) * (x * z + w * y)
                        r10 = cute.Float32(2.0) * (x * y + w * z)
                        r11 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + z * z)
                        r12 = cute.Float32(2.0) * (y * z - w * x)
                        r20 = cute.Float32(2.0) * (x * z - w * y)
                        r21 = cute.Float32(2.0) * (y * z + w * x)
                        r22 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + y * y)

                        s0 = scales[bg_idx * 3]
                        s1 = scales[bg_idx * 3 + 1]
                        s2 = scales[bg_idx * 3 + 2]
                        is0 = cute.arch.rcp_approx(cute.arch.fmax(s0, cute.Float32(1e-8)))
                        is1 = cute.arch.rcp_approx(cute.arch.fmax(s1, cute.Float32(1e-8)))
                        is2 = cute.arch.rcp_approx(cute.arch.fmax(s2, cute.Float32(1e-8)))
                        rb = tid * 9
                        s_rs[rb] = r00 * is0
                        s_rs[rb + 1] = r10 * is0
                        s_rs[rb + 2] = r20 * is0
                        s_rs[rb + 3] = r01 * is1
                        s_rs[rb + 4] = r11 * is1
                        s_rs[rb + 5] = r21 * is1
                        s_rs[rb + 6] = r02 * is2
                        s_rs[rb + 7] = r12 * is2
                        s_rs[rb + 8] = r22 * is2
                        s_m[tid * 3] = means[bg_idx * 3]
                        s_m[tid * 3 + 1] = means[bg_idx * 3 + 1]
                        s_m[tid * 3 + 2] = means[bg_idx * 3 + 2]
                        s_op[tid] = opacities[flat_g]
                        if cutlass.const_expr(use_hit_distance):
                            s_s[tid * 3] = s0
                            s_s[tid * 3 + 1] = s1
                            s_s[tid * 3 + 2] = s2
                        if cutlass.const_expr(return_normals):
                            s_rn[tid * 3] = r02
                            s_rn[tid * 3 + 1] = r12
                            s_rn[tid * 3 + 2] = r22
                        if cutlass.const_expr(cache_col):
                            for c in cutlass.range_constexpr(cdim):
                                s_col[tid * cdim + c] = colors[flat_g * cdim + c]
                cute.arch.sync_threads()

                if not done:
                    for k in range(batch_len):
                        if not done:
                            flat_g = s_fgid[k]
                            if flat_g < cutlass.Int32(0):
                                done = True
                            else:
                                rb = k * 9
                                d0 = ro0 - s_m[k * 3]
                                d1 = ro1 - s_m[k * 3 + 1]
                                d2_v = ro2 - s_m[k * 3 + 2]
                                gro0 = s_rs[rb] * d0 + s_rs[rb + 1] * d1 + s_rs[rb + 2] * d2_v
                                gro1 = s_rs[rb + 3] * d0 + s_rs[rb + 4] * d1 + s_rs[rb + 5] * d2_v
                                gro2 = s_rs[rb + 6] * d0 + s_rs[rb + 7] * d1 + s_rs[rb + 8] * d2_v
                                grd_r0 = s_rs[rb] * rd0 + s_rs[rb + 1] * rd1 + s_rs[rb + 2] * rd2
                                grd_r1 = (
                                    s_rs[rb + 3] * rd0 + s_rs[rb + 4] * rd1 + s_rs[rb + 5] * rd2
                                )
                                grd_r2 = (
                                    s_rs[rb + 6] * rd0 + s_rs[rb + 7] * rd1 + s_rs[rb + 8] * rd2
                                )
                                grd_inv = cute.rsqrt(
                                    cute.arch.fmax(
                                        grd_r0 * grd_r0 + grd_r1 * grd_r1 + grd_r2 * grd_r2,
                                        cute.Float32(1e-16),
                                    )
                                )
                                grd0 = grd_r0 * grd_inv
                                grd1 = grd_r1 * grd_inv
                                grd2 = grd_r2 * grd_inv
                                t_hit = -(grd0 * gro0 + grd1 * gro1 + grd2 * gro2)
                                if t_hit >= cute.Float32(0.0):
                                    cx = grd1 * gro2 - grd2 * gro1
                                    cy = grd2 * gro0 - grd0 * gro2
                                    cz = grd0 * gro1 - grd1 * gro0
                                    dist2 = cx * cx + cy * cy + cz * cz
                                    vis = cute.exp2(cute.Float32(_NEG_HALF_LOG2E) * dist2)
                                    alpha = cute.arch.fmin(cute.Float32(MAX_ALPHA), s_op[k] * vis)
                                    if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                        next_T = T * (cute.Float32(1.0) - alpha)
                                        if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                            done = True
                                        else:
                                            fac = alpha * T
                                            for c in cutlass.range_constexpr(cdim):
                                                if cutlass.const_expr(
                                                    use_hit_distance and c == cdim - 1
                                                ):
                                                    hv0 = s_s[k * 3] * grd0 * t_hit
                                                    hv1 = s_s[k * 3 + 1] * grd1 * t_hit
                                                    hv2 = s_s[k * 3 + 2] * grd2 * t_hit
                                                    hd = cute.sqrt(
                                                        hv0 * hv0 + hv1 * hv1 + hv2 * hv2
                                                    )
                                                    acc[c] = acc[c] + fac * hd
                                                else:
                                                    col_c = (
                                                        s_col[k * cdim + c]
                                                        if cutlass.const_expr(cache_col)
                                                        else colors[flat_g * cdim + c]
                                                    )
                                                    acc[c] = acc[c] + fac * col_c
                                            if cutlass.const_expr(return_normals):
                                                rn0 = s_rn[k * 3]
                                                rn1 = s_rn[k * 3 + 1]
                                                rn2 = s_rn[k * 3 + 2]
                                                sgn = (
                                                    cute.Float32(-1.0)
                                                    if (rn0 * rd0 + rn1 * rd1 + rn2 * rd2)
                                                    > cute.Float32(0.0)
                                                    else cute.Float32(1.0)
                                                )
                                                n_acc0 = n_acc0 + fac * sgn * rn0
                                                n_acc1 = n_acc1 + fac * sgn * rn1
                                                n_acc2 = n_acc2 + fac * sgn * rn2
                                            T = next_T
                                            last_local = (batch_start - start) + k
                                            cnt += 1

                block_active = _syncthreads_or(
                    cutlass.Int32(0) if done else cutlass.Int32(1)
                ) != cutlass.Int32(0)
                batch_start += fwd_batch

            if in_elem:
                for c in cutlass.range_constexpr(cdim):
                    val = acc[c]
                    if cutlass.const_expr(has_bg):
                        val = val + T * backgrounds[img_id * cdim + c]
                    out_rgb[pix_idx * cdim + c] = val
                out_alpha[pix_idx] = cute.Float32(1.0) - T
                out_final_t[pix_idx] = T
                out_last_local[pix_idx] = last_local
                out_counts[pix_idx] = cnt
                if cutlass.const_expr(return_normals):
                    out_normals[pix_idx * 3] = n_acc0
                    out_normals[pix_idx * 3 + 1] = n_acc1
                    out_normals[pix_idx * 3 + 2] = n_acc2

            cute.arch.sync_threads()
            stripe += cutlass.Int32(256)


@cute.kernel
def _eval3d_lidar_bwd_kernel(
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    ray_o: cute.Tensor,
    ray_d: cute.Tensor,
    ray_valid: cute.Tensor,
    tiles_pack_info: cute.Tensor,
    tiles_to_elems: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    v_normals: cute.Tensor,
    out_gm: cute.Tensor,
    out_gq: cute.Tensor,
    out_gs: cute.Tensor,
    out_gcol: cute.Tensor,
    out_gop: cute.Tensor,
    out_gbg: cute.Tensor,
    out_gro: cute.Tensor,
    out_grd: cute.Tensor,
    n_images: int,
    n_cameras: int,
    n_gauss_per_batch: int,
    width: int,
    height: int,
    n_tiles_per_img: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    use_hit_distance: cutlass.Constexpr,
    return_normals: cutlass.Constexpr,
    compute_ray_grad: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5

    bwd_batch: cutlass.Constexpr = 64
    cache_col: cutlass.Constexpr = cdim <= 16
    smem = SmemAllocator()
    s_fgid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(bwd_batch))
    s_r = smem.allocate_tensor(cutlass.Float32, cute.make_layout(bwd_batch * 9))
    s_is = smem.allocate_tensor(cutlass.Float32, cute.make_layout(bwd_batch * 3))
    s_s = smem.allocate_tensor(cutlass.Float32, cute.make_layout(bwd_batch * 3))
    s_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout(bwd_batch * 3))
    s_q = smem.allocate_tensor(cutlass.Float32, cute.make_layout(bwd_batch * 5))
    s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(bwd_batch))
    s_col = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(bwd_batch * cdim if cache_col else 1)
    )
    s_wmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8))

    img_id = tile_global // n_tiles_per_img
    b_idx = img_id // n_cameras
    local_tile = tile_global - img_id * n_tiles_per_img

    elem_offset = tiles_pack_info[local_tile * 2]
    elem_count = tiles_pack_info[local_tile * 2 + 1]

    if elem_count > cutlass.Int32(0):
        tile_enabled = True
        if cutlass.const_expr(has_mask):
            tile_enabled = masks[tile_global] != 0
        start = cutlass.Int32(offsets[tile_global])

        bg_reg = cute.make_rmem_tensor(cdim if has_bg else 1, cutlass.Float32)
        if cutlass.const_expr(has_bg):
            for c in cutlass.range_constexpr(cdim):
                bg_reg[c] = backgrounds[img_id * cdim + c]

        stripe = cutlass.Int32(0)
        while stripe < elem_count:
            loc_e = stripe + tid
            in_elem = loc_e < elem_count
            pix_idx = cutlass.Int32(0)
            ro0 = cute.Float32(0.0)
            ro1 = cute.Float32(0.0)
            ro2 = cute.Float32(0.0)
            rd0 = cute.Float32(0.0)
            rd1 = cute.Float32(0.0)
            rd2 = cute.Float32(1.0)
            T_final = cute.Float32(1.0)
            last_loc = cutlass.Int32(-1)
            v_a = cute.Float32(0.0)
            bg_dot = cute.Float32(0.0)
            vn0 = cute.Float32(0.0)
            vn1 = cute.Float32(0.0)
            vn2 = cute.Float32(0.0)
            vr = cute.make_rmem_tensor(cdim, cutlass.Float32)
            buf = cute.make_rmem_tensor(cdim, cutlass.Float32)
            for c in cutlass.range_constexpr(cdim):
                vr[c] = cute.Float32(0.0)
                buf[c] = cute.Float32(0.0)
            buf_n0 = cute.Float32(0.0)
            buf_n1 = cute.Float32(0.0)
            buf_n2 = cute.Float32(0.0)
            gro_acc0 = cute.Float32(0.0)
            gro_acc1 = cute.Float32(0.0)
            gro_acc2 = cute.Float32(0.0)
            grd_acc0 = cute.Float32(0.0)
            grd_acc1 = cute.Float32(0.0)
            grd_acc2 = cute.Float32(0.0)

            active_pix = False
            if in_elem:
                e_idx = elem_offset + loc_e
                px = tiles_to_elems[e_idx * 2]
                py = tiles_to_elems[e_idx * 2 + 1]
                pix_idx = (img_id * height + py) * width + px
                T_final = final_t[pix_idx]
                for c in cutlass.range_constexpr(cdim):
                    v_c = v_rgb[pix_idx * cdim + c]
                    vr[c] = v_c
                    if cutlass.const_expr(has_bg):
                        bg_dot += bg_reg[c] * v_c
                if ray_valid[pix_idx] != 0 and tile_enabled:
                    active_pix = True
                    ro0 = ray_o[pix_idx * 3]
                    ro1 = ray_o[pix_idx * 3 + 1]
                    ro2 = ray_o[pix_idx * 3 + 2]
                    rd0 = ray_d[pix_idx * 3]
                    rd1 = ray_d[pix_idx * 3 + 1]
                    rd2 = ray_d[pix_idx * 3 + 2]
                    last_loc = last_local_buf[pix_idx]
                    v_a = v_alpha[pix_idx]
                    if cutlass.const_expr(return_normals):
                        vn0 = v_normals[pix_idx * 3]
                        vn1 = v_normals[pix_idx * 3 + 1]
                        vn2 = v_normals[pix_idx * 3 + 2]

            if cutlass.const_expr(has_bg):
                for c in cutlass.range_constexpr(cdim):
                    bg_contrib = T_final * vr[c] if in_elem else cute.Float32(0.0)
                    bg_sum = _warp_sum(bg_contrib)
                    if lane == 0 and bg_sum != cute.Float32(0.0):
                        _red_add_gpu(out_gbg.iterator + (img_id * cdim + c), bg_sum)

            # CTA-wide max last_loc (8 warps for block=256)
            w_max = cute.arch.warp_redux_sync(last_loc if active_pix else cutlass.Int32(-1), "max")
            if lane == 0:
                s_wmax[warp] = w_max
            cute.arch.sync_threads()

            tile_max = cutlass.Int32(-1)
            for w_i in cutlass.range_constexpr(8):
                tile_max = cute.max(tile_max, s_wmax[w_i])

            T = T_final
            chunk_end = tile_max + cutlass.Int32(1)
            while chunk_end > cutlass.Int32(0):
                chunk_start = cute.max(cutlass.Int32(0), chunk_end - cutlass.Int32(bwd_batch))
                chunk_len = chunk_end - chunk_start
                if tid < chunk_len:
                    flat_g = flatten_ids[start + chunk_start + tid]
                    s_fgid[tid] = flat_g
                    if flat_g >= cutlass.Int32(0):
                        bg_idx = b_idx * n_gauss_per_batch + (
                            flat_g - (flat_g // n_gauss_per_batch) * n_gauss_per_batch
                        )
                        qw = quats[bg_idx * 4]
                        qx = quats[bg_idx * 4 + 1]
                        qy = quats[bg_idx * 4 + 2]
                        qz = quats[bg_idx * 4 + 3]
                        q_inv = cute.rsqrt(
                            cute.arch.fmax(
                                qw * qw + qx * qx + qy * qy + qz * qz, cute.Float32(1e-12)
                            )
                        )
                        w = qw * q_inv
                        x = qx * q_inv
                        y = qy * q_inv
                        z = qz * q_inv
                        rb = tid * 9
                        s_r[rb] = cute.Float32(1.0) - cute.Float32(2.0) * (y * y + z * z)
                        s_r[rb + 1] = cute.Float32(2.0) * (x * y - w * z)
                        s_r[rb + 2] = cute.Float32(2.0) * (x * z + w * y)
                        s_r[rb + 3] = cute.Float32(2.0) * (x * y + w * z)
                        s_r[rb + 4] = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + z * z)
                        s_r[rb + 5] = cute.Float32(2.0) * (y * z - w * x)
                        s_r[rb + 6] = cute.Float32(2.0) * (x * z - w * y)
                        s_r[rb + 7] = cute.Float32(2.0) * (y * z + w * x)
                        s_r[rb + 8] = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + y * y)
                        s0 = scales[bg_idx * 3]
                        s1 = scales[bg_idx * 3 + 1]
                        s2 = scales[bg_idx * 3 + 2]
                        s_s[tid * 3] = s0
                        s_s[tid * 3 + 1] = s1
                        s_s[tid * 3 + 2] = s2
                        s_is[tid * 3] = cute.arch.rcp_approx(cute.arch.fmax(s0, cute.Float32(1e-8)))
                        s_is[tid * 3 + 1] = cute.arch.rcp_approx(
                            cute.arch.fmax(s1, cute.Float32(1e-8))
                        )
                        s_is[tid * 3 + 2] = cute.arch.rcp_approx(
                            cute.arch.fmax(s2, cute.Float32(1e-8))
                        )
                        s_m[tid * 3] = means[bg_idx * 3]
                        s_m[tid * 3 + 1] = means[bg_idx * 3 + 1]
                        s_m[tid * 3 + 2] = means[bg_idx * 3 + 2]
                        s_q[tid * 5] = w
                        s_q[tid * 5 + 1] = x
                        s_q[tid * 5 + 2] = y
                        s_q[tid * 5 + 3] = z
                        s_q[tid * 5 + 4] = q_inv
                        s_op[tid] = opacities[flat_g]
                        if cutlass.const_expr(cache_col):
                            for c in cutlass.range_constexpr(cdim):
                                s_col[tid * cdim + c] = colors[flat_g * cdim + c]
                cute.arch.sync_threads()

                k = (
                    cute.min(chunk_len - cutlass.Int32(1), w_max - chunk_start)
                    if chunk_start <= w_max
                    else cutlass.Int32(-1)
                )
                while k >= cutlass.Int32(0):
                    flat_g = s_fgid[k]
                    loc_idx = chunk_start + k
                    hit = False
                    alpha = cute.Float32(0.0)
                    raw_alpha = cute.Float32(0.0)
                    vis = cute.Float32(0.0)
                    t_hit = cute.Float32(0.0)
                    d0 = cute.Float32(0.0)
                    d1 = cute.Float32(0.0)
                    d2_v = cute.Float32(0.0)
                    gro0 = cute.Float32(0.0)
                    gro1 = cute.Float32(0.0)
                    gro2 = cute.Float32(0.0)
                    grd_r0 = cute.Float32(0.0)
                    grd_r1 = cute.Float32(0.0)
                    grd_r2 = cute.Float32(0.0)
                    grd_inv = cute.Float32(0.0)
                    grd0 = cute.Float32(0.0)
                    grd1 = cute.Float32(0.0)
                    grd2 = cute.Float32(0.0)
                    cx = cute.Float32(0.0)
                    cy = cute.Float32(0.0)
                    cz = cute.Float32(0.0)
                    r00 = cute.Float32(0.0)
                    r01 = cute.Float32(0.0)
                    r02 = cute.Float32(0.0)
                    r10 = cute.Float32(0.0)
                    r11 = cute.Float32(0.0)
                    r12 = cute.Float32(0.0)
                    r20 = cute.Float32(0.0)
                    r21 = cute.Float32(0.0)
                    r22 = cute.Float32(0.0)
                    is0 = cute.Float32(0.0)
                    is1 = cute.Float32(0.0)
                    is2 = cute.Float32(0.0)

                    if flat_g >= cutlass.Int32(0):
                        rb = k * 9
                        r00 = s_r[rb]
                        r01 = s_r[rb + 1]
                        r02 = s_r[rb + 2]
                        r10 = s_r[rb + 3]
                        r11 = s_r[rb + 4]
                        r12 = s_r[rb + 5]
                        r20 = s_r[rb + 6]
                        r21 = s_r[rb + 7]
                        r22 = s_r[rb + 8]
                        is0 = s_is[k * 3]
                        is1 = s_is[k * 3 + 1]
                        is2 = s_is[k * 3 + 2]
                        if active_pix and loc_idx <= last_loc:
                            d0 = ro0 - s_m[k * 3]
                            d1 = ro1 - s_m[k * 3 + 1]
                            d2_v = ro2 - s_m[k * 3 + 2]
                            gro0 = (r00 * d0 + r10 * d1 + r20 * d2_v) * is0
                            gro1 = (r01 * d0 + r11 * d1 + r21 * d2_v) * is1
                            gro2 = (r02 * d0 + r12 * d1 + r22 * d2_v) * is2
                            grd_r0 = (r00 * rd0 + r10 * rd1 + r20 * rd2) * is0
                            grd_r1 = (r01 * rd0 + r11 * rd1 + r21 * rd2) * is1
                            grd_r2 = (r02 * rd0 + r12 * rd1 + r22 * rd2) * is2
                            grd_inv = cute.rsqrt(
                                cute.arch.fmax(
                                    grd_r0 * grd_r0 + grd_r1 * grd_r1 + grd_r2 * grd_r2,
                                    cute.Float32(1e-16),
                                )
                            )
                            grd0 = grd_r0 * grd_inv
                            grd1 = grd_r1 * grd_inv
                            grd2 = grd_r2 * grd_inv
                            t_hit = -(grd0 * gro0 + grd1 * gro1 + grd2 * gro2)
                            if t_hit >= cute.Float32(0.0):
                                cx = grd1 * gro2 - grd2 * gro1
                                cy = grd2 * gro0 - grd0 * gro2
                                cz = grd0 * gro1 - grd1 * gro0
                                dist2 = cx * cx + cy * cy + cz * cz
                                vis = cute.exp2(cute.Float32(_NEG_HALF_LOG2E) * dist2)
                                raw_alpha = s_op[k] * vis
                                alpha = cute.arch.fmin(cute.Float32(MAX_ALPHA), raw_alpha)
                                if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                    hit = True

                    if cute.arch.vote_any_sync(hit):
                        bg_idx = b_idx * n_gauss_per_batch + (
                            flat_g - (flat_g // n_gauss_per_batch) * n_gauss_per_batch
                        )
                        gm0 = cute.Float32(0.0)
                        gm1 = cute.Float32(0.0)
                        gm2 = cute.Float32(0.0)
                        gq0 = cute.Float32(0.0)
                        gq1 = cute.Float32(0.0)
                        gq2 = cute.Float32(0.0)
                        gq3 = cute.Float32(0.0)
                        gs0 = cute.Float32(0.0)
                        gs1 = cute.Float32(0.0)
                        gs2 = cute.Float32(0.0)
                        g_op = cute.Float32(0.0)
                        gc_local = cute.make_rmem_tensor(cdim, cutlass.Float32)
                        for c in cutlass.range_constexpr(cdim):
                            gc_local[c] = cute.Float32(0.0)

                        if hit:
                            s0 = s_s[k * 3]
                            s1 = s_s[k * 3 + 1]
                            s2 = s_s[k * 3 + 2]
                            w = s_q[k * 5]
                            x = s_q[k * 5 + 1]
                            y = s_q[k * 5 + 2]
                            z = s_q[k * 5 + 3]
                            q_inv = s_q[k * 5 + 4]

                            ra = cute.arch.rcp_approx(
                                cute.arch.fmax(
                                    cute.Float32(MIN_ONE_MINUS_ALPHA),
                                    cute.Float32(1.0) - alpha,
                                )
                            )
                            T_b = T * ra
                            fac = alpha * T_b
                            T = T_b

                            va_term = T_final * ra * (v_a - bg_dot)
                            hd = cute.Float32(0.0)
                            hv0 = cute.Float32(0.0)
                            hv1 = cute.Float32(0.0)
                            hv2 = cute.Float32(0.0)
                            for c in cutlass.range_constexpr(cdim):
                                if cutlass.const_expr(use_hit_distance and c == cdim - 1):
                                    hv0 = s0 * grd0 * t_hit
                                    hv1 = s1 * grd1 * t_hit
                                    hv2 = s2 * grd2 * t_hit
                                    hd = cute.sqrt(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
                                    va_term += (hd * T_b - buf[c] * ra) * vr[c]
                                    buf[c] += hd * fac
                                else:
                                    col_c = (
                                        s_col[k * cdim + c]
                                        if cutlass.const_expr(cache_col)
                                        else colors[flat_g * cdim + c]
                                    )
                                    gc_local[c] = fac * vr[c]
                                    va_term += (col_c * T_b - buf[c] * ra) * vr[c]
                                    buf[c] += col_c * fac

                            sign_n = cute.Float32(1.0)
                            if cutlass.const_expr(return_normals):
                                n_dot = r02 * rd0 + r12 * rd1 + r22 * rd2
                                if n_dot > cute.Float32(0.0):
                                    sign_n = cute.Float32(-1.0)
                                nv0 = sign_n * r02
                                nv1 = sign_n * r12
                                nv2 = sign_n * r22
                                va_term += (
                                    (nv0 * T_b - buf_n0 * ra) * vn0
                                    + (nv1 * T_b - buf_n1 * ra) * vn1
                                    + (nv2 * T_b - buf_n2 * ra) * vn2
                                )
                                buf_n0 += nv0 * fac
                                buf_n1 += nv1 * fac
                                buf_n2 += nv2 * fac

                            v_grd0 = cute.Float32(0.0)
                            v_grd1 = cute.Float32(0.0)
                            v_grd2 = cute.Float32(0.0)
                            v_gro0 = cute.Float32(0.0)
                            v_gro1 = cute.Float32(0.0)
                            v_gro2 = cute.Float32(0.0)

                            if raw_alpha <= cute.Float32(MAX_ALPHA):
                                g_op = vis * va_term
                                v_d2 = cute.Float32(-0.5) * raw_alpha * va_term
                                vcx = cute.Float32(2.0) * v_d2 * cx
                                vcy = cute.Float32(2.0) * v_d2 * cy
                                vcz = cute.Float32(2.0) * v_d2 * cz
                                v_grd0 += gro1 * vcz - gro2 * vcy
                                v_grd1 += gro2 * vcx - gro0 * vcz
                                v_grd2 += gro0 * vcy - gro1 * vcx
                                v_gro0 += vcy * grd2 - vcz * grd1
                                v_gro1 += vcz * grd0 - vcx * grd2
                                v_gro2 += vcx * grd1 - vcy * grd0

                            if cutlass.const_expr(use_hit_distance):
                                v_hd = fac * vr[cdim - 1]
                                if hd > cute.Float32(1e-12):
                                    inv_hd = v_hd * cute.arch.rcp_approx(hd)
                                    vhv0 = hv0 * inv_hd
                                    vhv1 = hv1 * inv_hd
                                    vhv2 = hv2 * inv_hd
                                    gs0 += vhv0 * grd0 * t_hit
                                    gs1 += vhv1 * grd1 * t_hit
                                    gs2 += vhv2 * grd2 * t_hit
                                    v_grd0 += vhv0 * s0 * t_hit
                                    v_grd1 += vhv1 * s1 * t_hit
                                    v_grd2 += vhv2 * s2 * t_hit
                                    v_thit = vhv0 * s0 * grd0 + vhv1 * s1 * grd1 + vhv2 * s2 * grd2
                                    v_grd0 -= v_thit * gro0
                                    v_grd1 -= v_thit * gro1
                                    v_grd2 -= v_thit * gro2
                                    v_gro0 -= v_thit * grd0
                                    v_gro1 -= v_thit * grd1
                                    v_gro2 -= v_thit * grd2

                            dot_vg = v_grd0 * grd0 + v_grd1 * grd1 + v_grd2 * grd2
                            v_grdr0 = (v_grd0 - dot_vg * grd0) * grd_inv
                            v_grdr1 = (v_grd1 - dot_vg * grd1) * grd_inv
                            v_grdr2 = (v_grd2 - dot_vg * grd2) * grd_inv

                            if s0 > cute.Float32(1e-8):
                                gs0 -= (v_gro0 * gro0 + v_grdr0 * grd_r0) * is0
                            if s1 > cute.Float32(1e-8):
                                gs1 -= (v_gro1 * gro1 + v_grdr1 * grd_r1) * is1
                            if s2 > cute.Float32(1e-8):
                                gs2 -= (v_gro2 * gro2 + v_grdr2 * grd_r2) * is2

                            vrtd0 = v_gro0 * is0
                            vrtd1 = v_gro1 * is1
                            vrtd2 = v_gro2 * is2
                            vrtr0 = v_grdr0 * is0
                            vrtr1 = v_grdr1 * is1
                            vrtr2 = v_grdr2 * is2

                            gm0 = -(r00 * vrtd0 + r01 * vrtd1 + r02 * vrtd2)
                            gm1 = -(r10 * vrtd0 + r11 * vrtd1 + r12 * vrtd2)
                            gm2 = -(r20 * vrtd0 + r21 * vrtd1 + r22 * vrtd2)

                            if cutlass.const_expr(compute_ray_grad):
                                gro_acc0 -= gm0
                                gro_acc1 -= gm1
                                gro_acc2 -= gm2
                                grd_acc0 += r00 * vrtr0 + r01 * vrtr1 + r02 * vrtr2
                                grd_acc1 += r10 * vrtr0 + r11 * vrtr1 + r12 * vrtr2
                                grd_acc2 += r20 * vrtr0 + r21 * vrtr1 + r22 * vrtr2

                            vr00 = d0 * vrtd0 + rd0 * vrtr0
                            vr01 = d0 * vrtd1 + rd0 * vrtr1
                            vr02 = d0 * vrtd2 + rd0 * vrtr2
                            vr10 = d1 * vrtd0 + rd1 * vrtr0
                            vr11 = d1 * vrtd1 + rd1 * vrtr1
                            vr12 = d1 * vrtd2 + rd1 * vrtr2
                            vr20 = d2_v * vrtd0 + rd2 * vrtr0
                            vr21 = d2_v * vrtd1 + rd2 * vrtr1
                            vr22 = d2_v * vrtd2 + rd2 * vrtr2
                            if cutlass.const_expr(return_normals):
                                vr02 += sign_n * fac * vn0
                                vr12 += sign_n * fac * vn1
                                vr22 += sign_n * fac * vn2

                            vw = cute.Float32(2.0) * (
                                -z * vr01 + y * vr02 + z * vr10 - x * vr12 - y * vr20 + x * vr21
                            )
                            vx = cute.Float32(2.0) * (
                                y * vr01
                                + z * vr02
                                + y * vr10
                                - cute.Float32(2.0) * x * vr11
                                - w * vr12
                                + z * vr20
                                + w * vr21
                                - cute.Float32(2.0) * x * vr22
                            )
                            vy = cute.Float32(2.0) * (
                                -cute.Float32(2.0) * y * vr00
                                + x * vr01
                                + w * vr02
                                + x * vr10
                                + z * vr12
                                - w * vr20
                                + z * vr21
                                - cute.Float32(2.0) * y * vr22
                            )
                            vz = cute.Float32(2.0) * (
                                -cute.Float32(2.0) * z * vr00
                                - w * vr01
                                + x * vr02
                                + w * vr10
                                - cute.Float32(2.0) * z * vr11
                                + y * vr12
                                + x * vr20
                                + y * vr21
                            )
                            dot_vq = vw * w + vx * x + vy * y + vz * z
                            gq0 = (vw - dot_vq * w) * q_inv
                            gq1 = (vx - dot_vq * x) * q_inv
                            gq2 = (vy - dot_vq * y) * q_inv
                            gq3 = (vz - dot_vq * z) * q_inv

                        gm0 = _warp_sum(gm0)
                        gm1 = _warp_sum(gm1)
                        gm2 = _warp_sum(gm2)
                        gq0 = _warp_sum(gq0)
                        gq1 = _warp_sum(gq1)
                        gq2 = _warp_sum(gq2)
                        gq3 = _warp_sum(gq3)
                        gs0 = _warp_sum(gs0)
                        gs1 = _warp_sum(gs1)
                        gs2 = _warp_sum(gs2)
                        g_op = _warp_sum(g_op)
                        if lane == 0:
                            if gm0 != cute.Float32(0.0):
                                _red_add_gpu(out_gm.iterator + bg_idx * 3, gm0)
                            if gm1 != cute.Float32(0.0):
                                _red_add_gpu(out_gm.iterator + bg_idx * 3 + 1, gm1)
                            if gm2 != cute.Float32(0.0):
                                _red_add_gpu(out_gm.iterator + bg_idx * 3 + 2, gm2)
                            if gq0 != cute.Float32(0.0):
                                _red_add_gpu(out_gq.iterator + bg_idx * 4, gq0)
                            if gq1 != cute.Float32(0.0):
                                _red_add_gpu(out_gq.iterator + bg_idx * 4 + 1, gq1)
                            if gq2 != cute.Float32(0.0):
                                _red_add_gpu(out_gq.iterator + bg_idx * 4 + 2, gq2)
                            if gq3 != cute.Float32(0.0):
                                _red_add_gpu(out_gq.iterator + bg_idx * 4 + 3, gq3)
                            if gs0 != cute.Float32(0.0):
                                _red_add_gpu(out_gs.iterator + bg_idx * 3, gs0)
                            if gs1 != cute.Float32(0.0):
                                _red_add_gpu(out_gs.iterator + bg_idx * 3 + 1, gs1)
                            if gs2 != cute.Float32(0.0):
                                _red_add_gpu(out_gs.iterator + bg_idx * 3 + 2, gs2)
                            if g_op != cute.Float32(0.0):
                                _red_add_gpu(out_gop.iterator + flat_g, g_op)
                        for c in cutlass.range_constexpr(cdim):
                            if cutlass.const_expr(not (use_hit_distance and c == cdim - 1)):
                                gc_s = _warp_sum(gc_local[c])
                                if lane == 0 and gc_s != cute.Float32(0.0):
                                    _red_add_gpu(out_gcol.iterator + flat_g * cdim + c, gc_s)

                    k -= 1
                cute.arch.sync_threads()
                chunk_end = chunk_start

            if cutlass.const_expr(compute_ray_grad):
                if active_pix:
                    out_gro[pix_idx * 3] = gro_acc0
                    out_gro[pix_idx * 3 + 1] = gro_acc1
                    out_gro[pix_idx * 3 + 2] = gro_acc2
                    out_grd[pix_idx * 3] = grd_acc0
                    out_grd[pix_idx * 3 + 1] = grd_acc1
                    out_grd[pix_idx * 3 + 2] = grd_acc2

            cute.arch.sync_threads()
            stripe += cutlass.Int32(256)


@cute.jit
def _launch_eval3d_lidar_fwd(
    stream: cuda.CUstream,
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    ray_o: cute.Tensor,
    ray_d: cute.Tensor,
    ray_valid: cute.Tensor,
    tiles_pack_info: cute.Tensor,
    tiles_to_elems: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    pair_count: cute.Tensor,
    out_rgb: cute.Tensor,
    out_alpha: cute.Tensor,
    out_normals: cute.Tensor,
    out_final_t: cute.Tensor,
    out_last_local: cute.Tensor,
    out_counts: cute.Tensor,
    *,
    n_images: int,
    n_cameras: int,
    n_gauss_per_batch: int,
    width: int,
    height: int,
    n_tiles_per_img: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    use_hit_distance: cutlass.Constexpr,
    return_normals: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
):
    n_pix = n_images * height * width
    if n_pix > 0:
        n_rgb = n_pix * cdim
        n_nor = n_pix * 3 if cutlass.const_expr(return_normals) else 0
        max_n = max(n_rgb, n_pix, n_nor)
        n_v4 = (max_n + 3) // 4
        _init_lidar_fwd_kernel(
            out_rgb,
            out_alpha,
            out_final_t,
            out_last_local,
            out_counts,
            out_normals,
            n_rgb,
            n_pix,
            n_nor,
            return_normals,
        ).launch(grid=[(n_v4 + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
    n_blocks = n_images * n_tiles_per_img
    if n_blocks > 0:
        _eval3d_lidar_fwd_kernel(
            means,
            quats,
            scales,
            colors,
            opacities,
            ray_o,
            ray_d,
            ray_valid,
            tiles_pack_info,
            tiles_to_elems,
            offsets,
            flatten_ids,
            backgrounds,
            masks,
            pair_count,
            out_rgb,
            out_alpha,
            out_normals,
            out_final_t,
            out_last_local,
            out_counts,
            n_images,
            n_cameras,
            n_gauss_per_batch,
            width,
            height,
            n_tiles_per_img,
            n_isects,
            cdim,
            has_bg,
            has_mask,
            use_hit_distance,
            return_normals,
            has_pair_count,
        ).launch(grid=[n_blocks, 1, 1], block=[256, 1, 1], stream=stream)


@cute.jit
def _launch_eval3d_lidar_bwd(
    stream: cuda.CUstream,
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    ray_o: cute.Tensor,
    ray_d: cute.Tensor,
    ray_valid: cute.Tensor,
    tiles_pack_info: cute.Tensor,
    tiles_to_elems: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    v_normals: cute.Tensor,
    out_gm: cute.Tensor,
    out_gq: cute.Tensor,
    out_gs: cute.Tensor,
    out_gcol: cute.Tensor,
    out_gop: cute.Tensor,
    out_gbg: cute.Tensor,
    out_gro: cute.Tensor,
    out_grd: cute.Tensor,
    *,
    n_batches: int,
    n_images: int,
    n_cameras: int,
    n_gauss_per_batch: int,
    width: int,
    height: int,
    n_tiles_per_img: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    use_hit_distance: cutlass.Constexpr,
    return_normals: cutlass.Constexpr,
    compute_ray_grad: cutlass.Constexpr,
):
    bn = n_batches * n_gauss_per_batch
    in_c = n_images * n_gauss_per_batch
    n_pix = n_images * height * width
    n_bn3 = bn * 3
    n_bn4 = bn * 4
    n_gcol = in_c * cdim
    n_gop = in_c
    n_gbg = n_images * cdim if cutlass.const_expr(has_bg) else 0
    n_ray3 = n_pix * 3 if cutlass.const_expr(compute_ray_grad) else 0
    max_n = max(n_bn4, n_gcol, n_gop, n_gbg, n_ray3)
    if max_n > 0:
        n_v4 = (max_n + 3) // 4
        _zero_lidar_bwd_grads_kernel(
            out_gm,
            out_gq,
            out_gs,
            out_gcol,
            out_gop,
            out_gbg,
            out_gro,
            out_grd,
            n_bn3,
            n_bn4,
            n_gcol,
            n_gop,
            n_gbg,
            n_ray3,
            has_bg,
            compute_ray_grad,
        ).launch(grid=[(n_v4 + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
    n_blocks = n_images * n_tiles_per_img
    if n_blocks > 0:
        _eval3d_lidar_bwd_kernel(
            means,
            quats,
            scales,
            colors,
            opacities,
            ray_o,
            ray_d,
            ray_valid,
            tiles_pack_info,
            tiles_to_elems,
            offsets,
            flatten_ids,
            backgrounds,
            masks,
            final_t,
            last_local_buf,
            v_rgb,
            v_alpha,
            v_normals,
            out_gm,
            out_gq,
            out_gs,
            out_gcol,
            out_gop,
            out_gbg,
            out_gro,
            out_grd,
            n_images,
            n_cameras,
            n_gauss_per_batch,
            width,
            height,
            n_tiles_per_img,
            cdim,
            has_bg,
            has_mask,
            use_hit_distance,
            return_normals,
            compute_ray_grad,
        ).launch(grid=[n_blocks, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=128)
def _get_eval3d_lidar_fwd_call(
    n_images: int,
    n_cameras: int,
    n_gauss_per_batch: int,
    width: int,
    height: int,
    n_tiles_per_img: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    has_pair_count: bool,
):
    from cutlass.jax import cutlass_call

    n_pix = n_images * height * width
    return cutlass_call(
        _launch_eval3d_lidar_fwd,
        compile_key=_launch_eval3d_lidar_fwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((n_pix * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix * 3 if return_normals else 1,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.int32),
            jax.ShapeDtypeStruct((n_pix,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_images=n_images,
        n_cameras=n_cameras,
        n_gauss_per_batch=n_gauss_per_batch,
        width=width,
        height=height,
        n_tiles_per_img=n_tiles_per_img,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        has_pair_count=has_pair_count,
    )


@functools.lru_cache(maxsize=128)
def _get_eval3d_lidar_bwd_call(
    n_batches: int,
    n_images: int,
    n_cameras: int,
    n_gauss_per_batch: int,
    width: int,
    height: int,
    n_tiles_per_img: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    compute_ray_grad: bool,
):
    from cutlass.jax import cutlass_call

    bn = max(n_batches * n_gauss_per_batch, 1)
    in_c = max(n_images * n_gauss_per_batch, 1)
    n_pix = max(n_images * height * width, 1)
    return cutlass_call(
        _launch_eval3d_lidar_bwd,
        compile_key=_launch_eval3d_lidar_bwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((bn * 3,), jnp.float32),
            jax.ShapeDtypeStruct((bn * 4,), jnp.float32),
            jax.ShapeDtypeStruct((bn * 3,), jnp.float32),
            jax.ShapeDtypeStruct((in_c * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((in_c,), jnp.float32),
            jax.ShapeDtypeStruct((n_images * cdim if has_bg else 1,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix * 3 if compute_ray_grad else 1,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix * 3 if compute_ray_grad else 1,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_batches=n_batches,
        n_images=n_images,
        n_cameras=n_cameras,
        n_gauss_per_batch=n_gauss_per_batch,
        width=width,
        height=height,
        n_tiles_per_img=n_tiles_per_img,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        compute_ray_grad=compute_ray_grad,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29),
)
@vary_outputs
def _eval3d_lidar_cute_op(
    m_bn: Array,
    q_bn: Array,
    s_bn: Array,
    col_in: Array,
    opa_in: Array,
    bg: Array,
    ro_a: Array,
    rd_a: Array,
    rv_a: Array,
    tpack: Array,
    t2e: Array,
    off_a: Array,
    fid_a: Array,
    msk_a: Array,
    pc_a: Array,
    B: int,
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    n_tiles_per_img: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    has_pair_count: bool,
    compute_ray_grad: bool,
):
    del B, compute_ray_grad
    fwd = _get_eval3d_lidar_fwd_call(
        n_imgs,
        C,
        N,
        width,
        height,
        n_tiles_per_img,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        has_pair_count,
    )
    rgb, alpha, rnor, _, last_local, cnt = fwd(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        ro_a,
        rd_a,
        rv_a,
        tpack,
        t2e,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
    )
    return rgb, alpha, rnor, last_local, cnt


def _eval3d_lidar_cute_fwd(
    m_bn,
    q_bn,
    s_bn,
    col_in,
    opa_in,
    bg,
    ro_a,
    rd_a,
    rv_a,
    tpack,
    t2e,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    B,
    n_imgs,
    C,
    N,
    width,
    height,
    n_tiles_per_img,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    use_hit_distance,
    return_normals,
    has_pair_count,
    compute_ray_grad,
):
    del B, compute_ray_grad
    fwd = _get_eval3d_lidar_fwd_call(
        n_imgs,
        C,
        N,
        width,
        height,
        n_tiles_per_img,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        has_pair_count,
    )
    rgb, alpha, rnor, final_t, last_local, cnt = fwd(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        ro_a,
        rd_a,
        rv_a,
        tpack,
        t2e,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
    )
    return (rgb, alpha, rnor, last_local, cnt), (
        m_bn,
        q_bn,
        s_bn,
        col_in,
        opa_in,
        bg,
        ro_a,
        rd_a,
        rv_a,
        tpack,
        t2e,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
    )


def _eval3d_lidar_cute_bwd(
    B,
    n_imgs,
    C,
    N,
    width,
    height,
    n_tiles_per_img,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    use_hit_distance,
    return_normals,
    has_pair_count,
    compute_ray_grad,
    res,
    cotangents,
):
    del n_isects, has_pair_count
    (
        m_bn,
        q_bn,
        s_bn,
        col_in,
        opa_in,
        bg,
        ro_a,
        rd_a,
        rv_a,
        tpack,
        t2e,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
    ) = res
    v_rgb, v_alpha, v_rnor, _, _ = cotangents
    bwd = _get_eval3d_lidar_bwd_call(
        B,
        n_imgs,
        C,
        N,
        width,
        height,
        n_tiles_per_img,
        cdim,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        compute_ray_grad,
    )
    gm, gq, gs, gcol, gop, gbg, gro, grd = bwd(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        ro_a,
        rd_a,
        rv_a,
        tpack,
        t2e,
        off_a,
        fid_a,
        bg,
        msk_a,
        final_t,
        last_local,
        v_rgb.astype(jnp.float32).reshape(-1),
        v_alpha.astype(jnp.float32).reshape(-1),
        v_rnor.astype(jnp.float32).reshape(-1),
    )
    return (
        gm[: B * N * 3].reshape(B, N, 3),
        gq[: B * N * 4].reshape(B, N, 4),
        gs[: B * N * 3].reshape(B, N, 3),
        gcol[: n_imgs * N * cdim].reshape(n_imgs * N, cdim),
        gop[: n_imgs * N],
        gbg if has_bg else jnp.zeros_like(bg),
        gro[: ro_a.size].reshape(ro_a.shape) if compute_ray_grad else jnp.zeros_like(ro_a),
        grd[: rd_a.size].reshape(rd_a.shape) if compute_ray_grad else jnp.zeros_like(rd_a),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_eval3d_lidar_cute_op.defvjp(vma_fwd(_eval3d_lidar_cute_fwd), vma_bwd(_eval3d_lidar_cute_bwd))


def rasterize_eval3d_lidar_cute(
    means: Array,
    quats: Array,
    scales: Array,
    colors: Array,
    opacities: Array,
    ray_o: Array,
    ray_d: Array,
    ray_valid: Array,
    lidar: RowOffsetStructuredSpinningLidarModelParametersExt,
    image_width: int,
    image_height: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    use_hit_distance: bool = False,
    return_normals: bool = False,
    return_sample_counts: bool = False,
    return_last_ids: bool = True,
    *,
    pair_count: Array | None = None,
    compute_ray_grad: bool = True,
) -> tuple[Array, Array, Array | None, Array | None, Array | None]:
    """CuTe GPU Eval3D rasterizer for Spinning LiDAR packed angular tiles."""
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(isect_offsets.shape[-3])
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = B * C
    n_tiles_per_img = TH * TW
    D = int(colors.shape[-1])
    n_isects = int(flatten_ids.shape[0])
    out_shape = (*batch_shape, C, image_height, image_width)
    if n_imgs == 0 or image_width == 0 or image_height == 0 or n_tiles_per_img == 0:
        return (
            jnp.zeros((*out_shape, D), dtype=jnp.float32),
            jnp.zeros((*out_shape, 1), dtype=jnp.float32),
            jnp.full(out_shape, -1, dtype=jnp.int32) if return_last_ids else None,
            jnp.zeros(out_shape, dtype=jnp.int32) if return_sample_counts else None,
            jnp.zeros((*out_shape, 3), dtype=jnp.float32) if return_normals else None,
        )

    means_bn = means.astype(jnp.float32).reshape(B, N, 3)
    quats_bn = quats.astype(jnp.float32).reshape(B, N, 4)
    scales_bn = scales.astype(jnp.float32).reshape(B, N, 3)
    colors_in = colors.astype(jnp.float32).reshape(n_imgs * N, D)
    opas_in = opacities.astype(jnp.float32).reshape(n_imgs * N)

    ro_1d = (
        jnp.broadcast_to(ray_o, (n_imgs, image_height, image_width, 3))
        .astype(jnp.float32)
        .reshape(-1)
    )
    rd_1d = (
        jnp.broadcast_to(ray_d, (n_imgs, image_height, image_width, 3))
        .astype(jnp.float32)
        .reshape(-1)
    )
    rv_1d = jax.lax.stop_gradient(
        jnp.broadcast_to(ray_valid, (n_imgs, image_height, image_width))
        .astype(jnp.int8)
        .reshape(-1)
    )
    if not compute_ray_grad:
        ro_1d = jax.lax.stop_gradient(ro_1d)
        rd_1d = jax.lax.stop_gradient(rd_1d)

    tpack = jnp.asarray(lidar.tiling.tiles_pack_info, dtype=jnp.int32).reshape(-1)
    t2e = jnp.asarray(lidar.tiling.tiles_to_elements_map, dtype=jnp.int32).reshape(-1)
    offsets_1d = isect_offsets.astype(jnp.int32).reshape(-1)
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    has_bg = backgrounds is not None
    bg_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_bg
        else _normalize_backgrounds(backgrounds, (*batch_shape, C), n_imgs, D, jnp.float32).reshape(
            -1
        )
    )
    has_mask = masks is not None
    mask_arg = (
        jnp.zeros((1,), dtype=jnp.int8)
        if not has_mask
        else _normalize_tile_masks(masks, (*batch_shape, C), n_imgs, TH, TW, jnp.int8).reshape(-1)
    )
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )

    rgb, alpha, rnor, last_local, cnt = _eval3d_lidar_cute_op(
        means_bn,
        quats_bn,
        scales_bn,
        colors_in,
        opas_in,
        bg_arg,
        ro_1d,
        rd_1d,
        rv_1d,
        tpack,
        t2e,
        offsets_1d,
        fids_safe,
        mask_arg,
        pc_arg,
        B,
        n_imgs,
        C,
        N,
        image_width,
        image_height,
        n_tiles_per_img,
        n_isects,
        D,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        has_pc,
        compute_ray_grad,
    )
    out_shape = (*batch_shape, C, image_height, image_width)
    return (
        rgb.reshape(*out_shape, D),
        alpha.reshape(*out_shape, 1),
        last_local.reshape(*out_shape) if return_last_ids else None,
        cnt.reshape(*out_shape) if return_sample_counts else None,
        rnor.reshape(*out_shape, 3) if return_normals else None,
    )


__all__ = ["isect_tiles_lidar_cute", "rasterize_eval3d_lidar_cute"]
