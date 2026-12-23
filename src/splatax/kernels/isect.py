# SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL GPU tile intersection (AABB + AccuTile), depth-first radix sort & offset encode."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import Array

from .._backend_utils import (
    _accutile_tsm1,
    _bucket_pairs,
    _check_isects,
    _isect_end_offsets,
)
from .._constants import bits_for_count
from ._isect_kernels import (
    _EMIT_THREADS as _EMIT_THREADS,
    _EMIT_WARPS as _EMIT_WARPS,
    _EMIT_WCAP as _EMIT_WCAP,
    _SPLIT_BIG_LARGE_MIN as _SPLIT_BIG_LARGE_MIN,
    _SPLIT_BIG_MIN_ENTRIES as _SPLIT_BIG_MIN_ENTRIES,
    _SPLIT_BIG_MIN_PAIRS as _SPLIT_BIG_MIN_PAIRS,
    _accutile_chord as _accutile_chord,
    _accutile_disc as _accutile_disc,
    _accutile_ext_process as _accutile_ext_process,
    _accutile_ext_setup as _accutile_ext_setup,
    _accutile_ext_strip_spans as _accutile_ext_strip_spans,
    _accutile_process as _accutile_process,
    _accutile_span_bounds as _accutile_span_bounds,
    _count_tiles_kernel as _count_tiles_kernel,
    _emit_one_coop as _emit_one_coop,
    _emit_one_to_buf as _emit_one_to_buf,
    _emit_tiles_accutile_big_kernel as _emit_tiles_accutile_big_kernel,
    _emit_tiles_accutile_kernel as _emit_tiles_accutile_kernel,
    _emit_tiles_accutile_small_kernel as _emit_tiles_accutile_small_kernel,
    _emit_tiles_kernel as _emit_tiles_kernel,
    _fill_unsorted_tail_kernel as _fill_unsorted_tail_kernel,
    _isect_offset_encode_kernel as _isect_offset_encode_kernel,
    _load_geom_3dgs as _load_geom_3dgs,
    _store_tile_key as _store_tile_key,
    _union_spans as _union_spans,
    _zero_u32_one_kernel as _zero_u32_one_kernel,
    launch_count_tiles as launch_count_tiles,
    launch_emit_tiles as launch_emit_tiles,
    launch_emit_tiles_split as launch_emit_tiles_split,
    launch_isect_offset_encode as launch_isect_offset_encode,
)
from .pair_sort import (
    compact_sort_scan_by_depth,
    sort_pairs_by_tile,
)

_COMPACT_VIS_IDS_MIN = 1_000_000


@functools.lru_cache(maxsize=256)
def _get_count_call(
    n_entries: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    use_accutile: bool,
    has_ell: bool = False,
    has_lp: bool = False,
    inv_lp_sq: float = 0.0,
    use_aos_geom: bool = False,
    inline_meta: bool = False,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_count_tiles,
        compile_key=launch_count_tiles,
        output_shape_dtype=jax.ShapeDtypeStruct((n_entries,), jnp.int32),
        use_static_tensors=True,
        vmap_method="sequential",
        n_entries=n_entries,
        tile_size=tile_size,
        tile_width=tile_width,
        tile_height=tile_height,
        tsm1=_accutile_tsm1(tile_size),
        inv_ts=float(1.0 / tile_size),
        inv_lp_sq=float(inv_lp_sq),
        use_accutile=use_accutile,
        has_ell=has_ell,
        has_lp=has_lp,
        use_aos_geom=use_aos_geom,
        inline_meta=inline_meta,
    )


@functools.lru_cache(maxsize=256)
def _get_emit_split_call(
    n_entries: int,
    n_gauss_per_img: int,
    packed: bool,
    ordered: bool,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tile_n_bits: int,
    alloc_pairs: int,
    big_cap: int,
    big_grid: int,
    fill_tail: bool,
    use_u16: bool = False,
    has_vis_count: bool = False,
    has_compact_vis: bool = False,
    has_ell: bool = False,
    has_lp: bool = False,
    inv_lp_sq: float = 0.0,
):
    from cutlass.jax import cutlass_call

    key_out_dtype = jnp.uint16 if use_u16 else jnp.uint32
    return cutlass_call(
        launch_emit_tiles_split,
        compile_key=launch_emit_tiles_split,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((alloc_pairs,), key_out_dtype),
            jax.ShapeDtypeStruct((alloc_pairs,), jnp.int32),
            jax.ShapeDtypeStruct((big_cap,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.uint32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_entries=n_entries,
        n_gauss_per_img=n_gauss_per_img,
        packed=packed,
        ordered=ordered,
        tile_size=tile_size,
        tile_width=tile_width,
        tile_height=tile_height,
        tile_n_bits=tile_n_bits,
        max_pairs=alloc_pairs,
        big_cap=big_cap,
        big_grid=big_grid,
        tsm1=_accutile_tsm1(tile_size),
        inv_ts=float(1.0 / tile_size),
        inv_lp_sq=float(inv_lp_sq),
        fill_tail=fill_tail,
        has_vis_count=has_vis_count,
        has_compact_vis=has_compact_vis,
        has_ell=has_ell,
        has_lp=has_lp,
    )


@functools.lru_cache(maxsize=256)
def _get_emit_call(
    n_entries: int,
    n_gauss_per_img: int,
    packed: bool,
    ordered: bool,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tile_n_bits: int,
    alloc_pairs: int,
    use_accutile: bool,
    fill_tail: bool,
    use_u16: bool = False,
    coalesced_emit: bool = False,
    has_vis_count: bool = False,
    has_compact_vis: bool = False,
    has_ell: bool = False,
    has_lp: bool = False,
    inv_lp_sq: float = 0.0,
    use_aos_geom: bool = False,
    inline_meta: bool = False,
):
    from cutlass.jax import cutlass_call

    key_out_dtype = jnp.uint16 if use_u16 else jnp.uint32
    return cutlass_call(
        launch_emit_tiles,
        compile_key=launch_emit_tiles,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((alloc_pairs,), key_out_dtype),
            jax.ShapeDtypeStruct((alloc_pairs,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_entries=n_entries,
        n_gauss_per_img=n_gauss_per_img,
        packed=packed,
        ordered=ordered,
        tile_size=tile_size,
        tile_width=tile_width,
        tile_height=tile_height,
        tile_n_bits=tile_n_bits,
        max_pairs=alloc_pairs,
        tsm1=_accutile_tsm1(tile_size),
        inv_ts=float(1.0 / tile_size),
        inv_lp_sq=float(inv_lp_sq),
        use_accutile=use_accutile,
        fill_tail=fill_tail,
        coalesced_emit=coalesced_emit,
        has_vis_count=has_vis_count,
        has_compact_vis=has_compact_vis,
        has_ell=has_ell,
        has_lp=has_lp,
        use_aos_geom=use_aos_geom,
        inline_meta=inline_meta,
    )


@functools.lru_cache(maxsize=256)
def _get_offset_encode_call(
    n_isects: int,
    num_tiles_per_img: int,
    total_tiles: int,
    tile_n_bits: int,
    is_i64: bool,
    is_u16: bool,
    has_pair_count: bool,
):
    from cutlass.jax import cutlass_call

    del is_u16
    out_dtype = jnp.int64 if is_i64 else jnp.int32
    return cutlass_call(
        launch_isect_offset_encode,
        compile_key=launch_isect_offset_encode,
        output_shape_dtype=jax.ShapeDtypeStruct((total_tiles,), out_dtype),
        use_static_tensors=True,
        vmap_method="sequential",
        n_isects=n_isects,
        num_tiles_per_img=num_tiles_per_img,
        total_tiles=total_tiles,
        tile_n_bits=tile_n_bits,
        is_i64=is_i64,
        has_pair_count=has_pair_count,
    )


def isect_offset_encode_cute(
    isect_ids: Array,
    n_images: int,
    tile_width: int,
    tile_height: int,
    *,
    pair_count: Array | None = None,
) -> Array:
    """CuTe GPU tile offset encoder returning ``[n_images, tile_height, tile_width]``."""
    num_tiles = tile_width * tile_height
    total_tiles = n_images * num_tiles
    tile_n_bits = bits_for_count(num_tiles)
    n_isects = int(isect_ids.shape[0])
    is_i64 = isect_ids.dtype in (jnp.int64, jnp.uint64)
    is_u16 = isect_ids.dtype == jnp.uint16
    out_dtype = jnp.int64 if jax.config.jax_enable_x64 else jnp.int32
    if total_tiles == 0 or n_isects == 0:
        return jnp.zeros((n_images, tile_height, tile_width), dtype=out_dtype)

    in_dtype = jnp.int64 if is_i64 else (jnp.uint16 if is_u16 else jnp.uint32)
    ids_in = isect_ids.astype(in_dtype).reshape(-1)
    has_pc = pair_count is not None
    pc_in = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    call = _get_offset_encode_call(
        n_isects, num_tiles, total_tiles, tile_n_bits, is_i64, is_u16, has_pc
    )
    offsets = call(ids_in, pc_in)
    return offsets.astype(out_dtype).reshape(n_images, tile_height, tile_width)


def should_use_inline_meta_3dgs_cute(
    n_entries: int,
    n_imgs_total: int,
    tile_width: int,
    tile_height: int,
    *,
    sort: bool = True,
    packed: bool = False,
    x64: bool = False,
    use_accutile: bool = True,
    has_ell: bool = False,
    has_lp: bool = False,
    coalesced_emit: bool | None = None,
) -> bool:
    """Return whether ``isect_tiles_cute`` packs 3x3 inline tile bitmasks into ``counts``."""
    tile_n_bits = bits_for_count(tile_width * tile_height)
    num_tile_keys = max(n_imgs_total << tile_n_bits, 1)
    use_radix = sort and num_tile_keys <= (1 << 24)
    eff_coalesced = (not use_accutile) if coalesced_emit is None else bool(coalesced_emit)
    return (
        use_accutile
        and (not has_ell)
        and (not has_lp)
        and (not packed)
        and (not x64)
        and n_imgs_total == 1
        and num_tile_keys <= 65534
        and use_radix
        and n_entries >= _COMPACT_VIS_IDS_MIN
        and (not eff_coalesced)
    )


def isect_tiles_cute(
    means2d: Array,
    radii: Array,
    depths: Array,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    sort: bool = True,
    packed: bool = False,
    n_images: int | None = None,
    image_ids: Array | None = None,
    conics: Array | None = None,
    opacities: Array | None = None,
    *,
    max_isects: int | None = None,
    skip_tail: bool = False,
    return_pair_count: bool = False,
    return_required: bool = False,
    coalesced_emit: bool | None = None,
    return_compact_vis: bool = False,
    ell_means2d: Array | None = None,
    lp_filter_inv_sq: float | None = None,
    precomputed_counts: tuple[Array, bool] | None = None,
    packed_aos: Array | None = None,
):
    """CuTe GPU tile intersection with depth-first O(N) CuTe radix sort."""
    x64 = bool(jax.config.jax_enable_x64)
    key_dtype = jnp.int64 if x64 else jnp.uint32
    orig_shape = depths.shape
    n_entries = int(depths.size)

    def _out(base_res, comp):
        return (*base_res, comp) if return_compact_vis else base_res

    if n_entries == 0:
        res_empty = (
            jnp.zeros(orig_shape, dtype=jnp.int32),
            jnp.zeros((0,), dtype=key_dtype),
            jnp.zeros((0,), dtype=jnp.int32),
        )
        if return_required:
            return _out(
                (*res_empty, jnp.zeros((1,), dtype=jnp.int32), jnp.zeros((1,), dtype=jnp.int32)),
                None,
            )
        if return_pair_count:
            return _out((*res_empty, jnp.zeros((1,), dtype=jnp.int32)), None)
        return _out(res_empty, None)
    if packed:
        if n_images is None or image_ids is None:
            raise ValueError("packed=True requires n_images and image_ids")
    n_gauss_per_img = 1 if packed else int(depths.shape[-1])
    n_imgs_total = int(n_images) if packed else max(n_entries // max(n_gauss_per_img, 1), 1)
    has_lp_raw = lp_filter_inv_sq is not None and lp_filter_inv_sq > 0.0
    use_aos_geom = bool(packed_aos is not None and ell_means2d is None and not has_lp_raw)
    use_accutile = (conics is not None and opacities is not None) or use_aos_geom
    has_ell = bool(use_accutile and ell_means2d is not None)
    has_lp = bool(use_accutile and has_lp_raw)
    inv_lp_sq = float(1.0 / lp_filter_inv_sq) if has_lp and lp_filter_inv_sq is not None else 0.0
    tile_n_bits = bits_for_count(tile_width * tile_height)
    num_tile_keys = max(n_imgs_total << tile_n_bits, 1)

    if use_aos_geom:
        assert packed_aos is not None
        m2d_1d = packed_aos.astype(jnp.float32).reshape(-1)
        con_1d = jnp.zeros((1,), jnp.float32)
        opa_1d = jnp.zeros((1,), jnp.float32)
    else:
        m2d_1d = means2d.astype(jnp.float32).reshape(-1)
        con_1d = (
            conics.astype(jnp.float32).reshape(-1) if use_accutile else jnp.zeros((1,), jnp.float32)
        )
        opa_1d = (
            opacities.astype(jnp.float32).reshape(-1)
            if use_accutile
            else jnp.zeros((1,), jnp.float32)
        )
    rad_1d = radii.astype(jnp.int32).reshape(-1)
    dep_1d = depths.astype(jnp.float32).reshape(-1)
    ell_1d = (
        ell_means2d.astype(jnp.float32).reshape(-1)
        if (has_ell and ell_means2d is not None)
        else jnp.zeros((1,), jnp.float32)
    )
    img_1d = (
        image_ids.astype(jnp.int32).reshape(-1)
        if (packed and image_ids is not None)
        else jnp.zeros((1,), jnp.int32)
    )

    use_radix = sort and num_tile_keys <= (1 << 24)
    eff_coalesced = (not use_accutile) if coalesced_emit is None else bool(coalesced_emit)
    use_inline_meta = should_use_inline_meta_3dgs_cute(
        n_entries,
        n_imgs_total,
        tile_width,
        tile_height,
        sort=sort,
        packed=packed,
        x64=x64,
        use_accutile=use_accutile,
        has_ell=has_ell,
        has_lp=has_lp,
        coalesced_emit=coalesced_emit,
    )

    if (
        precomputed_counts is not None
        and use_accutile
        and (not has_ell)
        and (not has_lp)
        and bool(precomputed_counts[1]) == use_inline_meta
        and int(precomputed_counts[0].size) == n_entries
    ):
        counts = precomputed_counts[0].astype(jnp.int32).reshape(-1)
    else:
        count_call = _get_count_call(
            n_entries,
            tile_size,
            tile_width,
            tile_height,
            use_accutile,
            has_ell,
            has_lp,
            inv_lp_sq,
            use_aos_geom,
            use_inline_meta,
        )
        counts = count_call(m2d_1d, rad_1d, con_1d, opa_1d, ell_1d)

    def _plain_counts() -> Array:
        if not use_inline_meta:
            return counts
        u = counts.astype(jnp.uint32)
        m = jnp.bitwise_and(jnp.right_shift(u, jnp.uint32(16)), jnp.uint32(0x1FF))
        return jnp.where(counts < 0, jax.lax.population_count(m).astype(jnp.int32), counts)

    # Depth-first ordering: for large scenes (>= _COMPACT_VIS_IDS_MIN), visible-only compaction +
    # dynamic-count CuTe depth radix sort saves 150-255 us/step over full-N CUB sort.
    # For smaller/transient densification buckets, precompiled XLA/CUB avoids
    # ~650 ms of per-bucket CuTe compilation overhead.
    is_padded_call = max_isects is not None or isinstance(depths, jax.core.Tracer)
    want_compact_emit = (
        return_compact_vis and is_padded_call and use_radix and (not packed) and (not x64)
    )
    emit_vis_ids: Array | None = None
    if use_radix and n_entries >= _COMPACT_VIS_IDS_MIN:
        if want_compact_emit:
            order, counts_ord, end_offsets_ord, vis_count_arg, pair_count_1, emit_vis_ids = (
                compact_sort_scan_by_depth(
                    dep_1d, counts, return_compact_vis=True, inline_meta=use_inline_meta
                )
            )
        else:
            order, counts_ord, end_offsets_ord, vis_count_arg, pair_count_1 = (
                compact_sort_scan_by_depth(dep_1d, counts, inline_meta=use_inline_meta)
            )
        pair_count = pair_count_1[0]
        has_vis_count = True
    elif use_radix:
        _, order = jax.lax.sort(
            (dep_1d, jnp.arange(n_entries, dtype=jnp.int32)), num_keys=1, is_stable=True
        )
        counts_ord = counts[order]
        end_offsets_ord = _isect_end_offsets(counts_ord, tile_width * tile_height)
        pair_count = end_offsets_ord[-1]
        vis_count_arg = jnp.zeros((1,), dtype=jnp.int32)
        has_vis_count = False
    else:
        order = jnp.zeros((1,), dtype=jnp.int32)
        counts_ord = counts
        end_offsets_ord = _isect_end_offsets(counts_ord, tile_width * tile_height)
        pair_count = end_offsets_ord[-1]
        vis_count_arg = jnp.zeros((1,), dtype=jnp.int32)
        has_vis_count = False

    slice_exact: int | None = None
    is_padded = max_isects is not None
    if max_isects is None:
        if isinstance(end_offsets_ord, jax.core.Tracer):
            pairs_per_gauss = 64 if tile_size <= 8 else 32
            alloc_pairs = min(
                n_entries * tile_width * tile_height, max(n_entries * pairs_per_gauss, 8192)
            )
            is_padded = True
        else:
            total_isects = _check_isects(int(pair_count))
            if total_isects == 0:
                res_zero = (
                    _plain_counts().reshape(orig_shape),
                    jnp.zeros((0,), dtype=key_dtype),
                    jnp.zeros((0,), dtype=jnp.int32),
                )
                if return_required:
                    return _out(
                        (
                            *res_zero,
                            jnp.zeros((1,), dtype=jnp.int32),
                            jnp.zeros((1,), dtype=jnp.int32),
                        ),
                        None,
                    )
                if return_pair_count:
                    return _out((*res_zero, jnp.zeros((1,), dtype=jnp.int32)), None)
                return _out(res_zero, None)
            # Bucket arena capacity so CuTe kernels stay cached across varying scene counts,
            # then slice to exact total_isects on return.
            alloc_pairs = _bucket_pairs(total_isects)
            slice_exact = total_isects
            is_padded = alloc_pairs > total_isects
    else:
        alloc_pairs = int(max_isects)
        if alloc_pairs <= 0:
            res_empty = (
                _plain_counts().reshape(orig_shape),
                jnp.zeros((0,), dtype=key_dtype),
                jnp.zeros((0,), dtype=jnp.int32),
            )
            if return_required:
                return _out(
                    (*res_empty, jnp.zeros((1,), dtype=jnp.int32), pair_count.reshape(1)),
                    None,
                )
            if return_pair_count:
                return _out((*res_empty, jnp.zeros((1,), dtype=jnp.int32)), None)
            return _out(res_empty, None)

    clamped_pair_count = jnp.minimum(pair_count, jnp.int32(alloc_pairs))

    use_u16 = (not x64) and skip_tail and use_radix and num_tile_keys <= 65534
    has_compact_vis = emit_vis_ids is not None
    vis_ids_arg = emit_vis_ids if has_compact_vis else jnp.zeros((1,), dtype=jnp.int32)
    split_big = (
        use_accutile
        and (not eff_coalesced)
        and (has_ell or has_lp)
        and n_entries >= _SPLIT_BIG_MIN_ENTRIES
        and alloc_pairs >= _SPLIT_BIG_MIN_PAIRS
    )
    if split_big:
        big_cap = max(
            1, min(n_entries, (alloc_pairs + _SPLIT_BIG_LARGE_MIN - 1) // _SPLIT_BIG_LARGE_MIN)
        )
        sm_count = int(getattr(jax.devices()[0], "core_count", 0) or 128)
        big_grid = max(1, min((big_cap + 3) // 4, 8 * sm_count))
        emit_call = _get_emit_split_call(
            n_entries,
            n_gauss_per_img,
            packed,
            use_radix,
            tile_size,
            tile_width,
            tile_height,
            tile_n_bits,
            alloc_pairs,
            big_cap,
            big_grid,
            fill_tail=False,
            use_u16=use_u16,
            has_vis_count=has_vis_count,
            has_compact_vis=has_compact_vis,
            has_ell=has_ell,
            has_lp=has_lp,
            inv_lp_sq=inv_lp_sq,
        )
        tile_keys, flatten_ids, _, _ = emit_call(
            m2d_1d,
            rad_1d,
            con_1d,
            opa_1d,
            ell_1d,
            img_1d,
            order,
            counts_ord,
            end_offsets_ord,
            vis_count_arg,
            vis_ids_arg,
        )
    else:
        emit_call = _get_emit_call(
            n_entries,
            n_gauss_per_img,
            packed,
            use_radix,
            tile_size,
            tile_width,
            tile_height,
            tile_n_bits,
            alloc_pairs,
            use_accutile,
            fill_tail=False,
            use_u16=use_u16,
            coalesced_emit=eff_coalesced,
            has_vis_count=has_vis_count,
            has_compact_vis=has_compact_vis,
            has_ell=has_ell,
            has_lp=has_lp,
            inv_lp_sq=inv_lp_sq,
            use_aos_geom=use_aos_geom,
            inline_meta=use_inline_meta,
        )
        tile_keys, flatten_ids = emit_call(
            m2d_1d,
            rad_1d,
            con_1d,
            opa_1d,
            ell_1d,
            img_1d,
            order,
            counts_ord,
            end_offsets_ord,
            vis_count_arg,
            vis_ids_arg,
        )

    if use_radix:
        # Eager mode slices [:slice_exact] immediately, and internal rasterization
        # passes pair_count directly to isect_offset_encode + rasterizers so tail
        # slots [pair_count, alloc_pairs) are never read.
        need_fill_tail = is_padded and slice_exact is None and not (skip_tail and not x64)
        tile_keys, flatten_ids = sort_pairs_by_tile(
            tile_keys,
            flatten_ids,
            clamped_pair_count,
            num_tile_keys,
            fill_tail=need_fill_tail,
        )
    elif sort:
        raw_u32 = jax.lax.bitcast_convert_type(dep_1d[jnp.maximum(flatten_ids, 0)], jnp.uint32)
        depth_keys = raw_u32 ^ jnp.where(
            (raw_u32 >> jnp.uint32(31)) != jnp.uint32(0),
            jnp.uint32(0xFFFFFFFF),
            jnp.uint32(0x80000000),
        )
        if is_padded:
            valid_pair = jnp.arange(alloc_pairs, dtype=jnp.int32) < clamped_pair_count
            tile_keys = jnp.where(valid_pair, tile_keys, jnp.uint32(0xFFFFFFFF))
            depth_keys = jnp.where(valid_pair, depth_keys, jnp.uint32(0xFFFFFFFF))
            flatten_ids = jnp.where(valid_pair, flatten_ids, jnp.int32(-1))
        tile_keys, depth_keys, flatten_ids = jax.lax.sort(
            (tile_keys, depth_keys, flatten_ids), num_keys=2, is_stable=True
        )
    elif is_padded and slice_exact is None:
        valid_pair = jnp.arange(alloc_pairs, dtype=jnp.int32) < clamped_pair_count
        tile_keys = jnp.where(valid_pair, tile_keys, jnp.uint32(0xFFFFFFFF))
        flatten_ids = jnp.where(valid_pair, flatten_ids, jnp.int32(-1))

    if slice_exact is not None:
        tile_keys = tile_keys[:slice_exact]
        flatten_ids = flatten_ids[:slice_exact]

    if x64:
        depth_keys = jax.lax.bitcast_convert_type(dep_1d[jnp.maximum(flatten_ids, 0)], jnp.uint32)
        if is_padded and slice_exact is None:
            depth_keys = jnp.where(flatten_ids >= 0, depth_keys, jnp.uint32(0xFFFFFFFF))
        isect_ids = (tile_keys.astype(jnp.int64) << jnp.int64(32)) | depth_keys.astype(jnp.int64)
    else:
        isect_ids = tile_keys
    compact_vis = (emit_vis_ids, vis_count_arg.reshape(1)) if has_compact_vis else None
    base = (_plain_counts().reshape(orig_shape), isect_ids, flatten_ids)
    if return_required:
        # Unclamped pair count == the ``max_isects`` this input needs to avoid truncation.
        return _out(
            (*base, clamped_pair_count.reshape(1), pair_count.reshape(1)),
            compact_vis,
        )
    if return_pair_count:
        return _out((*base, clamped_pair_count.reshape(1)), compact_vis)
    return _out(base, compact_vis)


__all__ = ["isect_offset_encode_cute", "isect_tiles_cute", "should_use_inline_meta_3dgs_cute"]
