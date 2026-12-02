"""CuTe DSL GPU tile intersection (AABB + AccuTile), depth-first radix sort & offset encode."""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from jax import Array

from .._constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND, bits_for_count
from .pair_sort import sort_pairs_by_tile


def _bucket_pairs(n: int) -> int:
    """Round pair buffer capacity up to a small set of power-of-2 / half-step buckets."""
    if n <= 1024:
        return 1024
    bit = 1 << (n - 1).bit_length()
    half = (bit >> 1) + (bit >> 2)
    return half if n <= half else bit


@cute.jit
def _accutile_chord(px, py, a, b, c, disc, t, is_y, coord):
    pu, pv, coeff = px, py, c
    if is_y:
        pu, pv, coeff = py, px, a
    delta = coord - pu
    rad = cute.max(disc * delta * delta + t * coeff, cute.Float32(0.0))
    root = cute.sqrt(rad)
    mid = -b * delta
    return (mid - root) / coeff + pv, (mid + root) / coeff + pv


@cute.jit
def _accutile_process(
    mean_x,
    mean_y,
    a,
    b,
    c,
    opacity,
    img_id,
    flat_id,
    offset,
    tile_size,
    tile_width,
    tile_height,
    tile_n_bits,
    max_pairs,
    out_tile_keys,
    out_fids,
    emit: cutlass.Constexpr,
):
    disc = b * b - a * c
    count = cutlass.Int32(0)
    if disc < 0.0 and a > 0.0 and c > 0.0 and opacity >= cute.Float32(ALPHA_THRESHOLD):
        t = cute.min(
            cute.Float32(GAUSSIAN_EXTEND * GAUSSIAN_EXTEND),
            2.0 * cute.log(opacity / cute.Float32(ALPHA_THRESHOLD)),
        )
        if t > 0.0:
            px = mean_x - 0.5
            py = mean_y - 0.5
            x_ext = cute.sqrt(cute.max(-t * c / disc, cute.Float32(0.0)))
            y_ext = cute.sqrt(cute.max(-t * a / disc, cute.Float32(0.0)))
            xmin, xmax = px - x_ext, px + x_ext
            ymin, ymax = py - y_ext, py + y_ext
            x0 = cute.max(0, cute.min(tile_width, cutlass.Int32(cute.floor(xmin / tile_size))))
            x1 = cute.max(
                0, cute.min(tile_width, cutlass.Int32(cute.floor((xmax + tile_size) / tile_size)))
            )
            y0 = cute.max(0, cute.min(tile_height, cutlass.Int32(cute.floor(ymin / tile_size))))
            y1 = cute.max(
                0, cute.min(tile_height, cutlass.Int32(cute.floor((ymax + tile_size) / tile_size)))
            )
            if x1 > x0 and y1 > y0:
                argmin_x = py + b * x_ext / c
                argmax_x = py - b * x_ext / c
                argmin_y = px + b * y_ext / a
                argmax_y = px - b * y_ext / a
                is_y = (y1 - y0) < (x1 - x0)
                u0, u1, v0, v1 = x0, x1, y0, y1
                bu_min, bu_max, bv_min, bv_max = xmin, xmax, ymin, ymax
                arg_min, arg_max = argmin_y, argmax_y
                if is_y:
                    u0, u1, v0, v1 = y0, y1, x0, x1
                    bu_min, bu_max, bv_min, bv_max = ymin, ymax, xmin, xmax
                    arg_min, arg_max = argmin_x, argmax_x

                lower_min, lower_max = bv_max, bv_min
                line = cute.Float32(u0 * tile_size)
                if bu_min <= line and line <= bu_max:
                    lower_min, lower_max = _accutile_chord(px, py, a, b, c, disc, t, is_y, line)
                prefix = cutlass.Uint32(img_id) << cutlass.Uint32(tile_n_bits)
                for u in range(u0, u1):
                    next_line = line + cute.Float32(tile_size)
                    upper_min, upper_max = bv_max, bv_min
                    if bu_min <= next_line and next_line <= bu_max:
                        upper_min, upper_max = _accutile_chord(
                            px, py, a, b, c, disc, t, is_y, next_line
                        )
                    emin = cute.min(lower_min, upper_min)
                    emax = cute.max(lower_max, upper_max)
                    if line <= arg_min and arg_min < next_line:
                        emin = bv_min
                    if line <= arg_max and arg_max < next_line:
                        emax = bv_max
                    first = cute.max(v0, cute.min(v1, cutlass.Int32(cute.floor(emin / tile_size))))
                    end = cute.min(
                        v1, cute.max(v0, cutlass.Int32(cute.floor(emax / tile_size) + 1))
                    )
                    if cutlass.const_expr(emit):
                        for v in range(first, end):
                            slot = offset + count + (v - first)
                            if slot >= 0 and slot < max_pairs:
                                tid = u * tile_width + v if is_y else v * tile_width + u
                                out_tile_keys[slot] = prefix | cutlass.Uint32(tid)
                                out_fids[slot] = flat_id
                    if end > first:
                        count += end - first
                    lower_min, lower_max = upper_min, upper_max
                    line = next_line
    return count


@cute.kernel
def _count_tiles_kernel(
    means2d: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    out_counts: cute.Tensor,
    n_entries: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    use_accutile: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    if i < n_entries:
        rx = radii[i * 2]
        ry = radii[i * 2 + 1]
        count = cutlass.Int32(0)
        if rx > 0 and ry > 0:
            mx = means2d[i * 2]
            my = means2d[i * 2 + 1]
            if cutlass.const_expr(use_accutile):
                count = _accutile_process(
                    mx,
                    my,
                    conics[i * 3],
                    conics[i * 3 + 1],
                    conics[i * 3 + 2],
                    opacities[i],
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    tile_size,
                    tile_width,
                    tile_height,
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    out_counts,
                    out_counts,
                    False,
                )
            else:
                x0 = cute.max(
                    0, cute.min(tile_width, cutlass.Int32(cute.floor((mx - rx) / tile_size)))
                )
                x1 = cute.max(
                    0, cute.min(tile_width, cutlass.Int32(cute.ceil((mx + rx) / tile_size)))
                )
                y0 = cute.max(
                    0, cute.min(tile_height, cutlass.Int32(cute.floor((my - ry) / tile_size)))
                )
                y1 = cute.max(
                    0, cute.min(tile_height, cutlass.Int32(cute.ceil((my + ry) / tile_size)))
                )
                if x1 > x0 and y1 > y0:
                    count = (x1 - x0) * (y1 - y0)
        out_counts[i] = count


@cute.kernel
def _emit_tiles_kernel(
    means2d: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    img_ids: cute.Tensor,
    order: cute.Tensor,  # [n_entries] i32 (or [1] when ordered=False)
    counts_ord: cute.Tensor,
    end_offsets_ord: cute.Tensor,
    out_tile_keys: cute.Tensor,
    out_fids: cute.Tensor,
    n_entries: int,
    n_gauss_per_img: int,
    packed: cutlass.Constexpr,
    ordered: cutlass.Constexpr,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tile_n_bits: int,
    max_pairs: int,
    use_accutile: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    j = bidx * 256 + tid
    if j < n_entries:
        cnt = counts_ord[j]
        if cnt > 0:
            offset = end_offsets_ord[j] - cnt
            i = order[j] if cutlass.const_expr(ordered) else j
            img_id = (
                cutlass.Int32(img_ids[i]) if cutlass.const_expr(packed) else (i // n_gauss_per_img)
            )
            mx = means2d[i * 2]
            my = means2d[i * 2 + 1]
            if cutlass.const_expr(use_accutile):
                _accutile_process(
                    mx,
                    my,
                    conics[i * 3],
                    conics[i * 3 + 1],
                    conics[i * 3 + 2],
                    opacities[i],
                    img_id,
                    i,
                    offset,
                    tile_size,
                    tile_width,
                    tile_height,
                    tile_n_bits,
                    max_pairs,
                    out_tile_keys,
                    out_fids,
                    True,
                )
            else:
                rx = radii[i * 2]
                ry = radii[i * 2 + 1]
                x0 = cute.max(
                    0, cute.min(tile_width, cutlass.Int32(cute.floor((mx - rx) / tile_size)))
                )
                x1 = cute.max(
                    0, cute.min(tile_width, cutlass.Int32(cute.ceil((mx + rx) / tile_size)))
                )
                y0 = cute.max(
                    0, cute.min(tile_height, cutlass.Int32(cute.floor((my - ry) / tile_size)))
                )
                y1 = cute.max(
                    0, cute.min(tile_height, cutlass.Int32(cute.ceil((my + ry) / tile_size)))
                )
                prefix = cutlass.Uint32(img_id) << cutlass.Uint32(tile_n_bits)
                slot = offset
                for ty in range(y0, y1):
                    for tx in range(x0, x1):
                        if slot >= 0 and slot < max_pairs:
                            tile_id = ty * tile_width + tx
                            out_tile_keys[slot] = prefix | cutlass.Uint32(tile_id)
                            out_fids[slot] = i
                        slot += 1


@cute.kernel
def _fill_unsorted_tail_kernel(
    tile_keys: cute.Tensor,
    fids: cute.Tensor,
    pair_count: cute.Tensor,
    max_pairs: int,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    cnt = cute.min(cute.max(pair_count[0], cutlass.Int32(0)), cutlass.Int32(max_pairs))
    idx = cnt + bidx * 256 + tid
    if idx < max_pairs:
        tile_keys[idx] = cutlass.Uint32(0xFFFFFFFF)
        fids[idx] = cutlass.Int32(-1)


@cute.kernel
def _isect_offset_encode_kernel(
    isect_ids: cute.Tensor,  # [n_isects] u32 or i64
    pair_count_buf: cute.Tensor,  # [1] i32 (unused when has_pair_count=False)
    out_offsets: cute.Tensor,  # [total_tiles] i32 or i64
    n_isects: int,
    num_tiles_per_img: int,
    total_tiles: int,
    tile_n_bits: int,
    is_i64: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
):
    """Per-tile binary search lower_bound on sorted tile keys (~0.005 ms on GPU)."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    t = bidx * 256 + tid
    if t < total_tiles:
        img_id = t // num_tiles_per_img
        tile_id = t % num_tiles_per_img
        qkey = (cutlass.Uint32(img_id) << cutlass.Uint32(tile_n_bits)) | cutlass.Uint32(tile_id)
        lo = cutlass.Int32(0)
        hi = cutlass.Int32(n_isects)
        if cutlass.const_expr(has_pair_count):
            hi = cute.min(
                cute.max(cutlass.Int32(pair_count_buf[0]), cutlass.Int32(0)),
                cutlass.Int32(n_isects),
            )
        while lo < hi:
            mid = lo + ((hi - lo) >> cutlass.Int32(1))
            if cutlass.const_expr(is_i64):
                k_mid = cutlass.Uint32(cutlass.Uint64(isect_ids[mid]) >> cutlass.Uint64(32))
            else:
                k_mid = cutlass.Uint32(isect_ids[mid])
            if k_mid < qkey:
                lo = mid + 1
            else:
                hi = mid
        if cutlass.const_expr(is_i64):
            out_offsets[t] = cutlass.Int64(lo)
        else:
            out_offsets[t] = lo


@cute.jit
def launch_count_tiles(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    out_counts: cute.Tensor,
    *,
    n_entries: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    use_accutile: cutlass.Constexpr,
):
    _count_tiles_kernel(
        means2d,
        radii,
        conics,
        opacities,
        out_counts,
        n_entries,
        tile_size,
        tile_width,
        tile_height,
        use_accutile,
    ).launch(grid=[(n_entries + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@cute.jit
def launch_emit_tiles(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    img_ids: cute.Tensor,
    order: cute.Tensor,
    counts_ord: cute.Tensor,
    end_offsets_ord: cute.Tensor,
    out_tile_keys: cute.Tensor,
    out_fids: cute.Tensor,
    *,
    n_entries: int,
    n_gauss_per_img: int,
    packed: cutlass.Constexpr,
    ordered: cutlass.Constexpr,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tile_n_bits: int,
    max_pairs: int,
    use_accutile: cutlass.Constexpr,
    fill_tail: cutlass.Constexpr = False,
):
    _emit_tiles_kernel(
        means2d,
        radii,
        conics,
        opacities,
        img_ids,
        order,
        counts_ord,
        end_offsets_ord,
        out_tile_keys,
        out_fids,
        n_entries,
        n_gauss_per_img,
        packed,
        ordered,
        tile_size,
        tile_width,
        tile_height,
        tile_n_bits,
        max_pairs,
        use_accutile,
    ).launch(grid=[(n_entries + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
    if cutlass.const_expr(fill_tail):
        _fill_unsorted_tail_kernel(out_tile_keys, out_fids, end_offsets_ord, max_pairs).launch(
            grid=[(max_pairs + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream
        )


@cute.jit
def launch_isect_offset_encode(
    stream: cuda.CUstream,
    isect_ids: cute.Tensor,
    pair_count_buf: cute.Tensor,
    out_offsets: cute.Tensor,
    *,
    n_isects: int,
    num_tiles_per_img: int,
    total_tiles: int,
    tile_n_bits: int,
    is_i64: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
):
    if total_tiles > 0:
        _isect_offset_encode_kernel(
            isect_ids,
            pair_count_buf,
            out_offsets,
            n_isects,
            num_tiles_per_img,
            total_tiles,
            tile_n_bits,
            is_i64,
            has_pair_count,
        ).launch(grid=[(total_tiles + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_count_call(
    n_entries: int, tile_size: int, tile_width: int, tile_height: int, use_accutile: bool
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_count_tiles,
        compile_key=launch_count_tiles,
        output_shape_dtype=jax.ShapeDtypeStruct((n_entries,), jnp.int32),
        use_static_tensors=True,
        n_entries=n_entries,
        tile_size=tile_size,
        tile_width=tile_width,
        tile_height=tile_height,
        use_accutile=use_accutile,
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
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_emit_tiles,
        compile_key=launch_emit_tiles,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((alloc_pairs,), jnp.uint32),
            jax.ShapeDtypeStruct((alloc_pairs,), jnp.int32),
        ),
        use_static_tensors=True,
        n_entries=n_entries,
        n_gauss_per_img=n_gauss_per_img,
        packed=packed,
        ordered=ordered,
        tile_size=tile_size,
        tile_width=tile_width,
        tile_height=tile_height,
        tile_n_bits=tile_n_bits,
        max_pairs=alloc_pairs,
        use_accutile=use_accutile,
        fill_tail=fill_tail,
    )


@functools.lru_cache(maxsize=256)
def _get_offset_encode_call(
    n_isects: int,
    num_tiles_per_img: int,
    total_tiles: int,
    tile_n_bits: int,
    is_i64: bool,
    has_pair_count: bool,
):
    from cutlass.jax import cutlass_call

    out_dtype = jnp.int64 if is_i64 else jnp.int32
    return cutlass_call(
        launch_isect_offset_encode,
        compile_key=launch_isect_offset_encode,
        output_shape_dtype=jax.ShapeDtypeStruct((total_tiles,), out_dtype),
        use_static_tensors=True,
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
    out_dtype = jnp.int64 if jax.config.jax_enable_x64 else jnp.int32
    if total_tiles == 0 or n_isects == 0:
        return jnp.zeros((n_images, tile_height, tile_width), dtype=out_dtype)

    ids_in = isect_ids.astype(jnp.int64 if is_i64 else jnp.uint32).reshape(-1)
    has_pc = pair_count is not None
    pc_in = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    call = _get_offset_encode_call(n_isects, num_tiles, total_tiles, tile_n_bits, is_i64, has_pc)
    offsets = call(ids_in, pc_in)
    return offsets.astype(out_dtype).reshape(n_images, tile_height, tile_width)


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
):
    """CuTe GPU tile intersection with depth-first O(N) CuTe radix sort."""
    x64 = bool(jax.config.jax_enable_x64)
    key_dtype = jnp.int64 if x64 else jnp.uint32
    orig_shape = depths.shape
    n_entries = int(depths.size)
    if n_entries == 0:
        res_empty = (
            jnp.zeros(orig_shape, dtype=jnp.int32),
            jnp.zeros((0,), dtype=key_dtype),
            jnp.zeros((0,), dtype=jnp.int32),
        )
        if return_pair_count:
            return (*res_empty, jnp.zeros((1,), dtype=jnp.int32))
        return res_empty
    if packed:
        if n_images is None or image_ids is None:
            raise ValueError("packed=True requires n_images and image_ids")
    n_gauss_per_img = 1 if packed else int(depths.shape[-1])
    n_imgs_total = int(n_images) if packed else max(n_entries // max(n_gauss_per_img, 1), 1)
    use_accutile = conics is not None and opacities is not None
    tile_n_bits = bits_for_count(tile_width * tile_height)
    num_tile_keys = max(n_imgs_total << tile_n_bits, 1)

    m2d_1d = means2d.astype(jnp.float32).reshape(-1)
    rad_1d = radii.astype(jnp.int32).reshape(-1)
    dep_1d = depths.astype(jnp.float32).reshape(-1)
    con_1d = (
        conics.astype(jnp.float32).reshape(-1) if use_accutile else jnp.zeros((1,), jnp.float32)
    )
    opa_1d = (
        opacities.astype(jnp.float32).reshape(-1) if use_accutile else jnp.zeros((1,), jnp.float32)
    )
    img_1d = (
        image_ids.astype(jnp.int32).reshape(-1)
        if (packed and image_ids is not None)
        else jnp.zeros((1,), jnp.int32)
    )

    count_call = _get_count_call(n_entries, tile_size, tile_width, tile_height, use_accutile)
    counts = count_call(m2d_1d, rad_1d, con_1d, opa_1d)

    # Depth-first ordering: sorting N Gaussians by depth ONCE + stably radix-sorting
    # the emitted pairs by tile_key is mathematically identical to 2-key (tile, depth)
    # sorting while being >100x faster under @jax.jit.
    use_radix = sort and num_tile_keys <= (1 << 24)
    if use_radix:
        _, order = jax.lax.sort(
            (dep_1d, jnp.arange(n_entries, dtype=jnp.int32)), num_keys=1, is_stable=True
        )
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
            pairs_per_gauss = 64 if tile_size <= 8 else 32
            alloc_pairs = min(
                n_entries * tile_width * tile_height, max(n_entries * pairs_per_gauss, 8192)
            )
            is_padded = True
        else:
            total_isects = int(pair_count)
            if total_isects == 0:
                res_zero = (
                    counts.reshape(orig_shape),
                    jnp.zeros((0,), dtype=key_dtype),
                    jnp.zeros((0,), dtype=jnp.int32),
                )
                if return_pair_count:
                    return (*res_zero, jnp.zeros((1,), dtype=jnp.int32))
                return res_zero
            # Bucket arena capacity so CuTe kernels stay cached across varying scene counts,
            # then slice to exact total_isects on return.
            alloc_pairs = _bucket_pairs(total_isects)
            slice_exact = total_isects
            is_padded = alloc_pairs > total_isects
    else:
        alloc_pairs = int(max_isects)
        if alloc_pairs <= 0:
            res_empty = (
                counts.reshape(orig_shape),
                jnp.zeros((0,), dtype=key_dtype),
                jnp.zeros((0,), dtype=jnp.int32),
            )
            if return_pair_count:
                return (*res_empty, jnp.zeros((1,), dtype=jnp.int32))
            return res_empty

    clamped_pair_count = jnp.minimum(pair_count, jnp.int32(alloc_pairs))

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
    )
    tile_keys, flatten_ids = emit_call(
        m2d_1d, rad_1d, con_1d, opa_1d, img_1d, order, counts_ord, end_offsets_ord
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
    if return_pair_count:
        return counts.reshape(orig_shape), isect_ids, flatten_ids, clamped_pair_count.reshape(1)
    return counts.reshape(orig_shape), isect_ids, flatten_ids


__all__ = ["isect_offset_encode_cute", "isect_tiles_cute"]
