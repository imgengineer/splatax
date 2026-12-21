# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL indices-in-range query kernels."""

from __future__ import annotations

import functools
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from cutlass.memory import SmemAllocator
from jax import Array

from .._constants import (
    ALPHA_THRESHOLD,
    FILTER_INV_SQUARE_2DGS,
    MAX_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from ._common import _syncthreads_or
from ._sparse_common import _LOG2E
from .isect import _bucket_pairs


@cute.kernel
def _indices_in_range_kernel(
    transmittances: cute.Tensor,  # [I * H * W] f32
    means2d: cute.Tensor,  # [M * 2] f32
    geom: cute.Tensor,  # conics [M * 3] (3DGS) or ray_transforms [M * 9] (2DGS)
    opacities: cute.Tensor,  # [M] f32
    offsets: cute.Tensor,  # [I * TH * TW] i32
    flatten_ids: cute.Tensor,  # [n_isects] i32
    in_pix_offsets: cute.Tensor,  # [I * TH * TW * ts * ts] i32 (when emit) or [1]
    out_counts: cute.Tensor,  # [I * TH * TW * ts * ts] i32 (when not emit) or [1]
    out_g: cute.Tensor,  # [total] i32 (when emit) or [1]
    out_p: cute.Tensor,  # [total] i32 (when emit) or [1]
    out_i: cute.Tensor,  # [total] i32 (when emit) or [1]
    range_start: int,
    range_end: int,
    n_images: int,
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    is_2dgs: cutlass.Constexpr,
    emit: cutlass.Constexpr,
    block_sz: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    warp = tid >> 5
    lane = tid & 31

    pixels_per_tile: cutlass.Constexpr = tile_size * tile_size
    batch_sz: cutlass.Constexpr = (
        128 if ((is_2dgs or emit) and block_sz >= 128) else (256 if block_sz >= 256 else block_sz)
    )
    use_coal_buf: cutlass.Constexpr = emit and (block_sz <= 256)
    smem = SmemAllocator()
    s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(batch_sz))
    s_mx = smem.allocate_tensor(cutlass.Float32, cute.make_layout(batch_sz))
    s_my = smem.allocate_tensor(cutlass.Float32, cute.make_layout(batch_sz))
    s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(batch_sz))
    s_c0 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(1 if is_2dgs else batch_sz))
    s_c1 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(1 if is_2dgs else batch_sz))
    s_c2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(1 if is_2dgs else batch_sz))
    s_rt = smem.allocate_tensor(cutlass.Float32, cute.make_layout(batch_sz * 9 if is_2dgs else 1))
    # Odd-stride 17 avoids SMEM bank conflicts while coalescing 16-wide global writes per pixel
    s_buf = smem.allocate_tensor(
        cutlass.Int32, cute.make_layout(block_sz * 17 if use_coal_buf else 1)
    )

    num_tiles = tiles_x * tiles_y
    img_id = tile_global // num_tiles
    tile_local = tile_global - img_id * num_tiles
    ty = tile_local // tiles_x
    tx = tile_local - ty * tiles_x

    local_y = tid // tile_size
    local_x = tid - local_y * tile_size
    px = tx * tile_size + local_x
    py = ty * tile_size + local_y
    in_tile = tid < pixels_per_tile
    in_img = in_tile and (px < width) and (py < height)
    pt_idx = tile_global * pixels_per_tile + tid

    t_start = cute.min(cute.max(offsets[tile_global], cutlass.Int32(0)), cutlass.Int32(n_isects))
    t_end = (
        cute.min(offsets[tile_global + 1], cutlass.Int32(n_isects))
        if tile_global + 1 < n_images * num_tiles
        else cutlass.Int32(n_isects)
    )
    b_start = t_start + range_start * pixels_per_tile
    b_end = cute.min(t_end, t_start + range_end * pixels_per_tile)

    cnt = cutlass.Int32(0)
    buf_n = cutlass.Int32(0)
    pix_in_img = py * width + px
    px_f = cute.Float32(px) + cute.Float32(0.5)
    py_f = cute.Float32(py) + cute.Float32(0.5)
    T = cute.Float32(0.0)
    pos = cutlass.Int32(0)
    if in_img:
        T = transmittances[img_id * height * width + pix_in_img]
        if cutlass.const_expr(emit):
            pos = in_pix_offsets[pt_idx]
    done = (not in_img) or (T <= cute.Float32(TRANSMITTANCE_THRESHOLD))

    if b_start < b_end:
        batch_start = b_start
        block_active = _syncthreads_or(
            cutlass.Int32(0) if done else cutlass.Int32(1)
        ) != cutlass.Int32(0)
        while batch_start < b_end and block_active:
            b_len = cute.min(cutlass.Int32(batch_sz), b_end - batch_start)
            if tid < b_len:
                g = flatten_ids[batch_start + tid]
                s_gid[tid] = g
                if g >= 0:
                    s_mx[tid] = means2d[g * 2]
                    s_my[tid] = means2d[g * 2 + 1]
                    s_op[tid] = opacities[g]
                    if cutlass.const_expr(is_2dgs):
                        gb = g * 9
                        m00 = geom[gb]
                        m01 = geom[gb + 1]
                        m02 = geom[gb + 2]
                        m10 = geom[gb + 3]
                        m11 = geom[gb + 4]
                        m12 = geom[gb + 5]
                        m20 = geom[gb + 6]
                        m21 = geom[gb + 7]
                        m22 = geom[gb + 8]
                        rb = tid * 9
                        # Precompute ray-plane cofactors once per Gaussian in SMEM
                        s_rt[rb] = m22 * m11 - m21 * m12
                        s_rt[rb + 1] = m02 * m21 - m01 * m22
                        s_rt[rb + 2] = m01 * m12 - m02 * m11
                        s_rt[rb + 3] = m20 * m12 - m22 * m10
                        s_rt[rb + 4] = m00 * m22 - m02 * m20
                        s_rt[rb + 5] = m02 * m10 - m00 * m12
                        s_rt[rb + 6] = m21 * m10 - m20 * m11
                        s_rt[rb + 7] = m01 * m20 - m00 * m21
                        s_rt[rb + 8] = m00 * m11 - m01 * m10
                    else:
                        s_c0[tid] = geom[g * 3]
                        s_c1[tid] = geom[g * 3 + 1]
                        s_c2[tid] = geom[g * 3 + 2]
            cute.arch.sync_threads()

            if cutlass.const_expr(use_coal_buf):
                k = cutlass.Int32(0)
                while k < b_len:
                    if not done:
                        g = s_gid[k]
                        if g >= 0:
                            valid_g = False
                            sigma = cute.Float32(0.0)
                            if cutlass.const_expr(is_2dgs):
                                rb = k * 9
                                z2 = s_rt[rb + 6] * px_f + s_rt[rb + 7] * py_f + s_rt[rb + 8]
                                if z2 > cute.Float32(1e-12) or z2 < cute.Float32(-1e-12):
                                    z0 = s_rt[rb] * px_f + s_rt[rb + 1] * py_f + s_rt[rb + 2]
                                    z1 = s_rt[rb + 3] * px_f + s_rt[rb + 4] * py_f + s_rt[rb + 5]
                                    inv_z = cute.arch.rcp_approx(z2)
                                    u = z0 * inv_z
                                    v = z1 * inv_z
                                    gw3 = u * u + v * v
                                    dx = s_mx[k] - px_f
                                    dy = s_my[k] - py_f
                                    gw2 = cute.Float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                                    sigma = cute.Float32(0.5) * cute.arch.fmin(gw3, gw2)
                                    valid_g = True
                            else:
                                dx = s_mx[k] - px_f
                                dy = s_my[k] - py_f
                                sigma = (
                                    cute.Float32(0.5) * (s_c0[k] * dx * dx + s_c2[k] * dy * dy)
                                    + s_c1[k] * dx * dy
                                )
                                if sigma >= cute.Float32(0.0):
                                    valid_g = True

                            if valid_g:
                                alpha = cute.arch.fmin(
                                    cute.Float32(MAX_ALPHA),
                                    s_op[k] * cute.exp2(cute.Float32(-_LOG2E) * sigma),
                                )
                                if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                    next_T = T * (cute.Float32(1.0) - alpha)
                                    if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                        done = True
                                    else:
                                        s_buf[tid * 17 + buf_n] = g
                                        buf_n += 1
                                        T = next_T
                    if cute.arch.vote_any_sync(buf_n == cutlass.Int32(16)):
                        flush_mask = cutlass.Uint32(
                            cute.arch.vote_ballot_sync(buf_n >= cutlass.Int32(8))
                        )
                        for t in range(32):
                            if (
                                (flush_mask >> cutlass.Uint32(t)) & cutlass.Uint32(1)
                            ) != cutlass.Uint32(0):
                                n_t = cute.arch.shuffle_sync(buf_n, t)
                                p_t = cute.arch.shuffle_sync(pos, t)
                                px_t = cute.arch.shuffle_sync(pix_in_img, t)
                                if lane < n_t:
                                    out_g[p_t + lane] = s_buf[(warp * 32 + t) * 17 + lane]
                                    out_p[p_t + lane] = px_t
                                    out_i[p_t + lane] = img_id
                        cute.arch.sync_warp()
                        if buf_n >= cutlass.Int32(8):
                            pos = pos + buf_n
                            buf_n = cutlass.Int32(0)
                    k += 1
            else:
                if not done:
                    k = cutlass.Int32(0)
                    while k < b_len and not done:
                        g = s_gid[k]
                        if g >= 0:
                            valid_g = False
                            sigma = cute.Float32(0.0)
                            if cutlass.const_expr(is_2dgs):
                                rb = k * 9
                                z2 = s_rt[rb + 6] * px_f + s_rt[rb + 7] * py_f + s_rt[rb + 8]
                                if z2 > cute.Float32(1e-12) or z2 < cute.Float32(-1e-12):
                                    z0 = s_rt[rb] * px_f + s_rt[rb + 1] * py_f + s_rt[rb + 2]
                                    z1 = s_rt[rb + 3] * px_f + s_rt[rb + 4] * py_f + s_rt[rb + 5]
                                    inv_z = cute.arch.rcp_approx(z2)
                                    u = z0 * inv_z
                                    v = z1 * inv_z
                                    gw3 = u * u + v * v
                                    dx = s_mx[k] - px_f
                                    dy = s_my[k] - py_f
                                    gw2 = cute.Float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                                    sigma = cute.Float32(0.5) * cute.arch.fmin(gw3, gw2)
                                    valid_g = True
                            else:
                                dx = s_mx[k] - px_f
                                dy = s_my[k] - py_f
                                sigma = (
                                    cute.Float32(0.5) * (s_c0[k] * dx * dx + s_c2[k] * dy * dy)
                                    + s_c1[k] * dx * dy
                                )
                                if sigma >= cute.Float32(0.0):
                                    valid_g = True

                            if valid_g:
                                alpha = cute.arch.fmin(
                                    cute.Float32(MAX_ALPHA),
                                    s_op[k] * cute.exp2(cute.Float32(-_LOG2E) * sigma),
                                )
                                if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                    next_T = T * (cute.Float32(1.0) - alpha)
                                    if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                        done = True
                                    else:
                                        if cutlass.const_expr(emit):
                                            out_g[pos] = g
                                            out_p[pos] = pix_in_img
                                            out_i[pos] = img_id
                                            pos += 1
                                        else:
                                            cnt += 1
                                        T = next_T
                        k += 1

            block_active = _syncthreads_or(
                cutlass.Int32(0) if done else cutlass.Int32(1)
            ) != cutlass.Int32(0)
            batch_start += batch_sz

        if cutlass.const_expr(use_coal_buf):
            flush_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(buf_n > cutlass.Int32(0)))
            for t in range(32):
                if ((flush_mask >> cutlass.Uint32(t)) & cutlass.Uint32(1)) != cutlass.Uint32(0):
                    n_t = cute.arch.shuffle_sync(buf_n, t)
                    p_t = cute.arch.shuffle_sync(pos, t)
                    px_t = cute.arch.shuffle_sync(pix_in_img, t)
                    if lane < n_t:
                        out_g[p_t + lane] = s_buf[(warp * 32 + t) * 17 + lane]
                        out_p[p_t + lane] = px_t
                        out_i[p_t + lane] = img_id

    if cutlass.const_expr(not emit):
        if in_tile:
            out_counts[pt_idx] = cnt


@cute.jit
def _launch_indices_in_range(
    stream: cuda.CUstream,
    transmittances: cute.Tensor,
    means2d: cute.Tensor,
    geom: cute.Tensor,
    opacities: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    in_pix_offsets: cute.Tensor,
    out_counts: cute.Tensor,
    out_g: cute.Tensor,
    out_p: cute.Tensor,
    out_i: cute.Tensor,
    *,
    range_start: int,
    range_end: int,
    n_images: int,
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    is_2dgs: cutlass.Constexpr,
    emit: cutlass.Constexpr,
):
    block_sz: cutlass.Constexpr = ((tile_size * tile_size + 31) // 32) * 32
    if n_images * tiles_x * tiles_y > 0:
        _indices_in_range_kernel(
            transmittances,
            means2d,
            geom,
            opacities,
            offsets,
            flatten_ids,
            in_pix_offsets,
            out_counts,
            out_g,
            out_p,
            out_i,
            range_start,
            range_end,
            n_images,
            width,
            height,
            tile_size,
            tiles_x,
            tiles_y,
            n_isects,
            is_2dgs,
            emit,
            block_sz,
        ).launch(grid=[n_images * tiles_x * tiles_y, 1, 1], block=[block_sz, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_indices_in_range_call(
    range_start: int,
    range_end: int,
    n_images: int,
    width: int,
    height: int,
    tile_size: int,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    total_out: int,
    is_2dgs: bool,
    emit: bool,
):
    from cutlass.jax import cutlass_call

    n_slots = n_images * tiles_x * tiles_y * tile_size * tile_size
    c_n = max(n_slots, 1) if not emit else 1
    o_n = max(total_out, 1) if emit else 1
    return cutlass_call(
        _launch_indices_in_range,
        compile_key=_launch_indices_in_range,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((c_n,), jnp.int32),
            jax.ShapeDtypeStruct((o_n,), jnp.int32),
            jax.ShapeDtypeStruct((o_n,), jnp.int32),
            jax.ShapeDtypeStruct((o_n,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        range_start=range_start,
        range_end=range_end,
        n_images=n_images,
        width=width,
        height=height,
        tile_size=tile_size,
        tiles_x=tiles_x,
        tiles_y=tiles_y,
        n_isects=n_isects,
        is_2dgs=is_2dgs,
        emit=emit,
    )


def _rasterize_to_indices_in_range_cute_impl(
    range_start: int,
    range_end: int,
    transmittances: Array,
    means2d: Array,
    geom: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    *,
    is_2dgs: bool,
) -> tuple[Array, Array, Array]:
    offsets = jnp.asarray(isect_offsets, dtype=jnp.int32)
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(offsets.shape[:-2])) if offsets.ndim > 2 else 1
    n_isects = int(flatten_ids.shape[0])
    if (
        n_imgs == 0
        or int(image_width) == 0
        or int(image_height) == 0
        or TH == 0
        or TW == 0
        or n_isects == 0
        or range_end <= range_start
        or int(opacities.size) == 0
    ):
        z = jnp.zeros((0,), dtype=jnp.int32)
        return z, z, z

    # A tile holds at most n_isects intersections, so batches from ceil(n_isects / tile_size**2)
    # on are empty. Clamping to that bound leaves the result unchanged and keeps the kernel's
    # Int32 range arguments and range * tile_size**2 from wrapping for huge ranges.
    max_batches = -(-n_isects // (int(tile_size) * int(tile_size)))
    range_start = min(int(range_start), max_batches)
    range_end = min(int(range_end), max_batches)

    t_f = jnp.asarray(transmittances, dtype=jnp.float32).reshape(-1)
    m_f = jnp.asarray(means2d, dtype=jnp.float32).reshape(-1)
    g_f = jnp.asarray(geom, dtype=jnp.float32).reshape(-1)
    o_f = jnp.asarray(opacities, dtype=jnp.float32).reshape(-1)
    off_f = offsets.reshape(-1)
    fids_f = jnp.asarray(flatten_ids, dtype=jnp.int32).reshape(-1)
    d_i32 = jnp.zeros((1,), dtype=jnp.int32)

    counts = _get_indices_in_range_call(
        int(range_start),
        int(range_end),
        n_imgs,
        int(image_width),
        int(image_height),
        int(tile_size),
        TW,
        TH,
        n_isects,
        0,
        is_2dgs,
        False,
    )(t_f, m_f, g_f, o_f, off_f, fids_f, d_i32)[0]
    n_slots = n_imgs * TH * TW * int(tile_size) * int(tile_size)
    counts = counts[:n_slots]
    cum = jnp.cumsum(counts, dtype=jnp.int32)
    if isinstance(cum, jax.core.Tracer):
        raise ValueError(
            "rasterize_to_indices_in_range has a data-dependent output shape and cannot be traced inside jax.jit"
        )
    total = int(cum[-1])
    if total == 0:
        z = jnp.zeros((0,), dtype=jnp.int32)
        return z, z, z
    pix_offsets = cum - counts
    alloc_out = _bucket_pairs(total)
    _, out_g, out_p, out_i = _get_indices_in_range_call(
        int(range_start),
        int(range_end),
        n_imgs,
        int(image_width),
        int(image_height),
        int(tile_size),
        TW,
        TH,
        n_isects,
        alloc_out,
        is_2dgs,
        True,
    )(t_f, m_f, g_f, o_f, off_f, fids_f, pix_offsets)
    return out_g[:total], out_p[:total], out_i[:total]


def rasterize_to_indices_in_range_cute(
    range_start: int,
    range_end: int,
    transmittances: Array,
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
) -> tuple[Array, Array, Array]:
    return _rasterize_to_indices_in_range_cute_impl(
        range_start,
        range_end,
        transmittances,
        means2d,
        conics,
        opacities,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
        is_2dgs=False,
    )


def rasterize_to_indices_in_range_2dgs_cute(
    range_start: int,
    range_end: int,
    transmittances: Array,
    means2d: Array,
    ray_transforms: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
) -> tuple[Array, Array, Array]:
    return _rasterize_to_indices_in_range_cute_impl(
        range_start,
        range_end,
        transmittances,
        means2d,
        ray_transforms,
        opacities,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
        is_2dgs=True,
    )
