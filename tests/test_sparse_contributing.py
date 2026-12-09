# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for sparse tile rendering, contributing Gaussian queries, and index-range ops."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from splatax import (
    build_sparse_tile_layout,
    fully_fused_projection,
    fully_fused_projection_2dgs,
    isect_offset_encode,
    isect_tiles,
    isect_tiles_sparse,
    rasterize_contributing_gaussian_ids,
    rasterize_contributing_gaussian_ids_sparse,
    rasterize_num_contributing_gaussians,
    rasterize_num_contributing_gaussians_sparse,
    rasterize_to_indices_in_range,
    rasterize_to_indices_in_range_2dgs,
    rasterize_to_pixels,
    rasterize_to_pixels_sparse,
    rasterize_top_contributing_gaussian_ids,
    rasterize_top_contributing_gaussian_ids_sparse,
)


def _setup_sparse_test():
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(40), 5)
    N = 24
    width, height, tile_size = 32, 32, 16
    tile_w, tile_h = width // tile_size, height // tile_size
    means = jax.random.uniform(k1, (N, 3), minval=-0.8, maxval=0.8, dtype=jnp.float32)
    means = means.at[:, 2].add(3.5)
    quats = jax.random.normal(k2, (N, 4), dtype=jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jax.random.uniform(k3, (N, 3), minval=0.1, maxval=0.3, dtype=jnp.float32)
    opacities = jax.random.uniform(k4, (N,), minval=0.2, maxval=0.85, dtype=jnp.float32)
    colors = jax.random.uniform(k5, (1, N, 3), minval=0.1, maxval=0.9, dtype=jnp.float32)
    viewmats = jnp.eye(4, dtype=jnp.float32)[None]
    Ks = jnp.array([[[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    radii, means2d, depths, conics, _ = fully_fused_projection(
        means, None, quats, scales, viewmats, Ks, width, height, packed=False
    )
    return (
        means,
        quats,
        scales,
        opacities[None],
        colors,
        viewmats,
        Ks,
        radii,
        means2d,
        depths,
        conics,
        width,
        height,
        tile_size,
        tile_w,
        tile_h,
    )


def test_sparse_tile_rendering_matches_dense_and_grads():
    (
        _,
        _,
        _,
        opacities,
        colors,
        _,
        _,
        radii,
        means2d,
        depths,
        conics,
        width,
        height,
        tile_size,
        tile_w,
        tile_h,
    ) = _setup_sparse_test()

    # Dense reference
    _, isect_ids, flatten_ids = isect_tiles(means2d, radii, depths, tile_size, tile_w, tile_h)
    isect_offsets = isect_offset_encode(isect_ids, 1, tile_w, tile_h)
    dense_rgb, dense_alpha = rasterize_to_pixels(
        means2d, conics, colors, opacities, width, height, tile_size, isect_offsets, flatten_ids
    )

    # Sparse subset of pixels across active tiles: (row, col) = (y, x)
    pixels = jnp.array([[4, 4], [8, 12], [6, 20], [24, 24], [22, 8]], dtype=jnp.int32)
    image_ids = jnp.zeros((5,), dtype=jnp.int32)
    active_tiles, tile_mask, tile_pixel_mask, tile_pixel_cumsum, pixel_map = (
        build_sparse_tile_layout(pixels, image_ids, 1, tile_size, tile_w, tile_h)
    )
    sp_offsets, sp_flatten_ids = isect_tiles_sparse(
        means2d, radii, depths, tile_mask, active_tiles, 1, tile_size, tile_w, tile_h
    )

    def sp_fn(c, o):
        return rasterize_to_pixels_sparse(
            means2d,
            conics,
            c,
            o,
            image_ids,
            active_tiles,
            sp_offsets,
            sp_flatten_ids,
            tile_pixel_mask,
            tile_pixel_cumsum,
            pixel_map,
            width,
            height,
            tile_size,
            tile_w,
            tile_h,
        )

    sp_rgb, sp_alpha = sp_fn(colors, opacities)
    assert sp_rgb.shape == (5, 3)
    assert sp_alpha.shape == (5, 1)

    for i in range(5):
        py, px = int(pixels[i, 0]), int(pixels[i, 1])
        assert jnp.allclose(sp_rgb[i], dense_rgb[0, py, px], atol=1e-4)
        assert jnp.allclose(sp_alpha[i], dense_alpha[0, py, px], atol=1e-4)

    # Gradients through sparse rasterizer
    g_c, g_o = jax.grad(lambda c, o: jnp.sum(sp_fn(c, o)[0] ** 2), argnums=(0, 1))(
        colors, opacities
    )
    assert jnp.all(jnp.isfinite(g_c)) and jnp.all(jnp.isfinite(g_o))


def test_contributing_gaussian_queries_dense_and_sparse():
    (
        _,
        _,
        _,
        opacities,
        _,
        _,
        _,
        radii,
        means2d,
        depths,
        conics,
        width,
        height,
        tile_size,
        tile_w,
        tile_h,
    ) = _setup_sparse_test()

    _, isect_ids, flatten_ids = isect_tiles(means2d, radii, depths, tile_size, tile_w, tile_h)
    isect_offsets = isect_offset_encode(isect_ids, 1, tile_w, tile_h)

    num_contrib, alphas = rasterize_num_contributing_gaussians(
        means2d, conics, opacities, width, height, tile_size, isect_offsets, flatten_ids
    )
    assert num_contrib.shape == (1, height, width)
    assert alphas.shape == (1, height, width)

    ids_dense, weights_dense = rasterize_contributing_gaussian_ids(
        means2d,
        conics,
        opacities,
        width,
        height,
        tile_size,
        isect_offsets,
        flatten_ids,
        num_contrib,
    )
    assert ids_dense.shape[:3] == (1, height, width)
    assert weights_dense.shape == ids_dense.shape

    top_k = 4
    top_ids, top_weights = rasterize_top_contributing_gaussian_ids(
        means2d,
        conics,
        opacities,
        width,
        height,
        tile_size,
        isect_offsets,
        flatten_ids,
        top_k,
    )
    assert top_ids.shape == (1, height, width, top_k)
    assert top_weights.shape == (1, height, width, top_k)

    # Sparse queries at selected pixels: (row, col)
    pixels = jnp.array([[16, 16], [14, 10], [18, 20]], dtype=jnp.int32)
    image_ids = jnp.zeros((3,), dtype=jnp.int32)
    active_tiles, tile_mask, tile_pixel_mask, tile_pixel_cumsum, pixel_map = (
        build_sparse_tile_layout(pixels, image_ids, 1, tile_size, tile_w, tile_h)
    )
    sp_offsets, sp_flat = isect_tiles_sparse(
        means2d, radii, depths, tile_mask, active_tiles, 1, tile_size, tile_w, tile_h
    )

    sp_num, sp_alpha = rasterize_num_contributing_gaussians_sparse(
        means2d,
        conics,
        opacities,
        active_tiles,
        sp_offsets,
        sp_flat,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        width,
        height,
        tile_size,
        tile_w,
        tile_h,
    )
    for i in range(3):
        py, px = int(pixels[i, 0]), int(pixels[i, 1])
        assert int(sp_num[i]) == int(num_contrib[0, py, px])
        assert jnp.allclose(sp_alpha[i], alphas[0, py, px], atol=1e-4)

    sp_c_ids, sp_c_w = rasterize_contributing_gaussian_ids_sparse(
        means2d,
        conics,
        opacities,
        active_tiles,
        sp_offsets,
        sp_flat,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        sp_num,
        width,
        height,
        tile_size,
        tile_w,
        tile_h,
    )
    assert sp_c_ids.shape == sp_c_w.shape

    sp_top_ids, sp_top_w = rasterize_top_contributing_gaussian_ids_sparse(
        means2d,
        conics,
        opacities,
        active_tiles,
        sp_offsets,
        sp_flat,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        top_k,
        width,
        height,
        tile_size,
        tile_w,
        tile_h,
    )
    assert sp_top_ids.shape == (3, top_k)
    assert sp_top_w.shape == (3, top_k)


def test_rasterize_to_indices_in_range_3dgs_and_2dgs():
    (
        means,
        quats,
        scales,
        opacities,
        _,
        viewmats,
        Ks,
        radii,
        means2d,
        depths,
        conics,
        width,
        height,
        tile_size,
        tile_w,
        tile_h,
    ) = _setup_sparse_test()

    trans = jnp.ones((1, height, width), dtype=jnp.float32)
    _, isect_ids, flatten_ids = isect_tiles(means2d, radii, depths, tile_size, tile_w, tile_h)
    isect_offsets = isect_offset_encode(isect_ids, 1, tile_w, tile_h)
    g_ids, px_ids, im_ids = rasterize_to_indices_in_range(
        0,
        5,
        trans,
        means2d,
        conics,
        opacities,
        width,
        height,
        tile_size,
        isect_offsets,
        flatten_ids,
    )
    assert g_ids.shape == px_ids.shape == im_ids.shape

    r2, m2, d2, rt2, _ = fully_fused_projection_2dgs(
        means, quats, scales, viewmats, Ks, width, height
    )
    _, ids2, flat2 = isect_tiles(m2, r2, d2, tile_size, tile_w, tile_h)
    off2 = isect_offset_encode(ids2, 1, tile_w, tile_h)
    g2, p2, i2 = rasterize_to_indices_in_range_2dgs(
        0, 5, trans, m2, rt2, opacities, width, height, tile_size, off2, flat2
    )
    assert g2.shape == p2.shape == i2.shape


def test_rasterize_to_indices_in_range_rejects_negative_range_start():
    """A negative ``range_start`` made every backend read the entries of the preceding tile."""
    trans = jnp.ones((1, 16, 16), dtype=jnp.float32)
    m2d = jnp.zeros((1, 1, 2), dtype=jnp.float32)
    opac = jnp.ones((1, 1), dtype=jnp.float32)
    offs = jnp.zeros((1, 1, 1), dtype=jnp.int32)
    ids = jnp.zeros((1,), dtype=jnp.int32)
    conics = jnp.zeros((1, 1, 3), dtype=jnp.float32)
    ray_tf = jnp.zeros((1, 1, 3, 3), dtype=jnp.float32)
    with pytest.raises(ValueError, match="range_start must be >= 0"):
        rasterize_to_indices_in_range(-1, 1, trans, m2d, conics, opac, 16, 16, 16, offs, ids)
    with pytest.raises(ValueError, match="range_start must be >= 0"):
        rasterize_to_indices_in_range_2dgs(-1, 1, trans, m2d, ray_tf, opac, 16, 16, 16, offs, ids)
