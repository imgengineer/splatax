# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for rendering selected pixels and for queries of the Gaussians that contribute to pixels."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _pallas_helpers import ALL_BACKENDS as _BACKENDS, _backend_env
from splatax import Cameras, ops

_SIZE = 40, 32


class _Scene(NamedTuple):
    means: jax.Array
    quats: jax.Array
    scales: jax.Array
    opacities: jax.Array  # of both views
    colors: jax.Array  # of both views
    cameras: Cameras
    projection: ops.Projection3D


def _scene(n: int = 24) -> _Scene:
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(40), 5)
    means = jax.random.uniform(k1, (n, 3), minval=-0.8, maxval=0.8, dtype=jnp.float32)
    means = means.at[:, 2].add(3.5)
    quats = jax.random.normal(k2, (n, 4), dtype=jnp.float32)
    scales = jax.random.uniform(k3, (n, 3), minval=0.1, maxval=0.3, dtype=jnp.float32)
    opacities = jax.random.uniform(k4, (2, n), minval=0.2, maxval=0.85, dtype=jnp.float32)
    colors = jax.random.uniform(k5, (2, n, 3), minval=0.1, maxval=0.9, dtype=jnp.float32)
    viewmats = jnp.stack([jnp.eye(4)] * 2).at[1, 0, 3].set(0.3)
    K = jnp.array([[32.0, 0.0, 20.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)
    cameras = Cameras(viewmats, jnp.stack([K] * 2), *_SIZE)
    projection = ops.project_3dgs(means, quats, scales, cameras)
    return _Scene(means, quats, scales, opacities, colors, cameras, projection)


# (row, column) of selected pixels and the index of their image, not grouped by tile.
_PIXELS = jnp.array([[4, 4], [24, 24], [8, 12], [6, 20], [22, 38], [16, 16], [15, 17]])
_IMAGE_IDS = jnp.array([0, 1, 0, 1, 0, 1, 1])


def _tiles(p: ops.Projection3D) -> tuple[ops.TileIntersections, ops.SparseTileIntersections]:
    """Gaussians of all tiles, and of those with selected pixels."""
    subset = ops.PixelSubset.create(_PIXELS, _IMAGE_IDS, 2, *_SIZE)
    args = p.means2d, p.radii, p.depths
    return ops.intersect_tiles(*args, *_SIZE), ops.intersect_tiles_sparse(*args, subset)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_selected_pixels_match_the_image(backend):
    _, _, _, opacities, colors, _, p = _scene()
    at = _IMAGE_IDS, _PIXELS[:, 0], _PIXELS[:, 1]
    with _backend_env(backend):
        dense, sparse = _tiles(p)
        assert dense.gaussian_ids.dtype == sparse.gaussian_ids.dtype == jnp.int32

        def loss(means2d, conics, colors, opacities, tiles):
            image, alpha = ops.rasterize_3dgs(means2d, conics, colors, opacities, tiles)
            if tiles is dense:
                image, alpha = image[at], alpha[at]
            return jnp.sum(image**2) + jnp.sum(alpha), (image, alpha)

        grad = jax.grad(loss, argnums=(0, 1, 2, 3), has_aux=True)
        args = p.means2d, p.conics, colors, opacities
        want_grads, want = grad(*args, dense)
        got_grads, got = grad(*args, sparse)
    assert got[0].shape == (7, 3) and got[1].shape == (7, 1) and jnp.max(got[1]) > 0.5
    for a, b in zip(got, want, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-5)
    for a, b in zip(got_grads, want_grads, strict=True):
        assert jnp.any(b)
        np.testing.assert_allclose(a, b, atol=1e-4 * jnp.abs(b).max())


@pytest.mark.parametrize("backend", _BACKENDS)
def test_contributing_gaussians(backend):
    _, _, _, opacities, colors, _, p = _scene()
    args = p.means2d, p.conics, opacities
    at = _IMAGE_IDS, _PIXELS[:, 0], _PIXELS[:, 1]
    with _backend_env(backend):
        dense, sparse = _tiles(p)
        image, alpha = ops.rasterize_3dgs(p.means2d, p.conics, colors, opacities, dense)
        for tiles, pixels in ((dense, slice(None)), (sparse, at)):
            counts, alphas = ops.count_contributing(*args, tiles)
            ids, weights = ops.contributing_gaussians(*args, tiles)
            np.testing.assert_allclose(alphas, alpha[..., 0][pixels], atol=1e-5)
            assert jnp.max(counts) > 3 and ids.shape == weights.shape
            assert ids.shape == (*counts.shape, jnp.max(counts))
            np.testing.assert_array_equal(jnp.sum(ids >= 0, axis=-1), counts)
            np.testing.assert_allclose(jnp.sum(weights, axis=-1), alphas, atol=1e-5)
            # The weights are those of the colors in the image.
            ids, weights, rgb = (np.asarray(x) for x in (ids, weights, image[pixels]))
            views = np.arange(2)[:, None, None] if tiles is dense else np.asarray(_IMAGE_IDS)
            of_each = np.asarray(colors)[views[..., None], ids]
            np.testing.assert_allclose((weights[..., None] * of_each).sum(-2), rgb, atol=1e-5)

            few, _ = ops.contributing_gaussians(*args, tiles, max_per_pixel=2)
            np.testing.assert_array_equal(few, ids[..., :2])
            top_ids, top_weights = ops.top_contributing_gaussians(*args, tiles, 2)
            largest = np.sort(weights, axis=-1)[..., -2:]
            np.testing.assert_allclose(np.sort(top_weights, axis=-1), largest, atol=1e-6)
            np.testing.assert_array_equal(np.asarray(top_ids) >= 0, np.asarray(top_weights) > 0)


@pytest.mark.parametrize("method", ["3dgs", "2dgs"])
@pytest.mark.parametrize("backend", _BACKENDS)
def test_contributions_composite_to_the_image(backend, method):
    means, quats, scales, opacities, colors, cameras, p = _scene()
    if method == "2dgs":
        flat = ops.project_2dgs(means, quats, scales, cameras)
        shapes, list_all = flat.ray_transforms, ops.contributions_2dgs
    else:
        flat, shapes, list_all = p, p.conics, ops.contributions_3dgs
    with _backend_env(backend):
        tiles = ops.intersect_tiles(flat.means2d, flat.radii, flat.depths, *_SIZE)
        ones = jnp.ones((2, *_SIZE[::-1]))
        ids = list_all(flat.means2d, shapes, opacities, tiles, ones)
        assert all(x.dtype == jnp.int32 and x.shape == ids[0].shape for x in ids)
        if method == "2dgs":
            args = flat.means2d, shapes, colors, opacities, flat.normals
            want = ops.rasterize_2dgs(*args, tiles)[:3]
            got = ops.composite_2dgs(*args, *ids, *_SIZE)
        else:
            args = flat.means2d, shapes, colors, opacities
            want = ops.rasterize_3dgs(*args, tiles)
            got = ops.composite_3dgs(*args, *ids, *_SIZE)
        assert list_all(flat.means2d, shapes, opacities, tiles, ones, 1)[0].size == 0
    for a, b in zip(got, want, strict=True):
        assert jnp.max(jnp.abs(b)) > 0.1
        np.testing.assert_allclose(a, b, atol=1e-3)


def test_contributions_reject_a_negative_start():
    """It made every backend read the entries of the preceding tile."""
    means, quats, scales, opacities, _, cameras, p = _scene()
    tiles, _ = _tiles(p)
    trans = jnp.ones((2, *_SIZE[::-1]))
    flat = ops.project_2dgs(means, quats, scales, cameras)
    with pytest.raises(ValueError, match="start must not be negative"):
        ops.contributions_3dgs(p.means2d, p.conics, opacities, tiles, trans, -1, 1)
    with pytest.raises(ValueError, match="start must not be negative"):
        ops.contributions_2dgs(flat.means2d, flat.ray_transforms, opacities, tiles, trans, -1, 1)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_intersections_can_be_computed_inside_a_loss(backend):
    """They have no gradient; on the GPU, differentiating through them used to raise an error."""
    _, _, _, opacities, colors, _, p = _scene()

    def intersect(means2d, depths, conics, opacities):
        return ops.intersect_tiles(
            means2d, p.radii, depths, *_SIZE, conics=conics, opacities=opacities
        )

    def loss(means2d, conics, opacities, tiles=None):
        if tiles is None:
            tiles = intersect(means2d, p.depths * conics[..., 0], conics, opacities)
        return jnp.sum(ops.rasterize_3dgs(means2d, conics, colors, opacities, tiles)[0])

    with _backend_env(backend):
        args = p.means2d, p.conics, opacities
        tiles = intersect(p.means2d, p.depths * p.conics[..., 0], p.conics, opacities)
        want = jax.grad(loss, argnums=(0, 1, 2))(*args, tiles)
        got = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(*args)
        for g, w in zip(got, want, strict=True):
            assert np.any(w)
            np.testing.assert_allclose(g, w, rtol=1e-4, atol=1e-4)

        subset = ops.PixelSubset.create(_PIXELS, _IMAGE_IDS, 2, *_SIZE)

        def total(means2d, depths):
            tiles = ops.intersect_tiles_sparse(means2d, p.radii, depths, subset)
            return jnp.sum(means2d) + jnp.sum(depths) + jnp.sum(tiles.gaussian_ids)

        assert all(np.all(g == 1.0) for g in jax.grad(total, argnums=(0, 1))(p.means2d, p.depths))


@pytest.mark.parametrize("backend", _BACKENDS)
def test_sparse_intersection_capacity_is_for_active_tiles_only(backend):
    """The pure JAX backend used to fill the capacity with the pairs of all tiles."""
    rng = np.random.default_rng(0)
    n_images, n, tile_size, tile_w, tile_h = 2, 200, 16, 40, 24
    size = np.array([tile_w, tile_h]) * tile_size
    means2d = rng.uniform(-30, size + 30, (n_images, n, 2)).astype(np.float32)
    radii = rng.integers(0, 120, (n_images, n, 2)).astype(np.int32)
    depths = rng.uniform(-1.0, 5.0, (n_images, n)).astype(np.float32)
    pixels = np.unique(rng.integers((0, 100, 200), (n_images, 150, 290), (90, 3)), axis=0)
    subset = ops.PixelSubset.create(pixels[:, 1:], pixels[:, 0], n_images, *map(int, size))

    want = []
    for tile in np.asarray(subset.tile_ids):
        image, row, col = np.unravel_index(tile, (n_images, tile_h, tile_w))
        start, m, r = np.array([col, row]) * tile_size, means2d[image], radii[image]
        hit = np.all((m - r < start + tile_size) & (m + r > start) & (r > 0), axis=-1)
        order = np.argsort(depths[image], kind="stable")
        want.append([image * n + g for g in order if hit[g]])
    total = sum(map(len, want))
    assert 0 < total < 0.1 * np.sum(np.prod(np.ceil(2 * radii / tile_size), axis=-1))

    def lists(tiles):
        ids, offsets = np.asarray(tiles.gaussian_ids), np.asarray(tiles.offsets)
        assert np.all(ids[offsets[-1] :] == -1)
        return [list(x) for x in np.split(ids, offsets)[1:-1]]

    inputs = [jnp.asarray(x) for x in (means2d, radii, depths)]
    intersect = ops.intersect_tiles_sparse
    with _backend_env(backend):
        assert lists(intersect(*inputs, subset)) == want
        assert lists(intersect(*inputs, subset, max_intersections=total)) == want
        assert lists(jax.jit(intersect)(*inputs, subset)) == want
        # Too small a capacity drops the pairs of the most distant Gaussians.
        kept = lists(intersect(*inputs, subset, max_intersections=total // 2))
        assert sum(map(len, kept)) == total // 2
        assert all(got == full[: len(got)] for got, full in zip(kept, want, strict=True))


@pytest.mark.parametrize("backend", _BACKENDS)
def test_top_contributing_large_k_and_empty_intersections(backend):
    """Verify dense & sparse top-K queries for k > 32 (GMEM path), k = 0, and empty tiles."""
    # Place 44 low-opacity Gaussians overlapping the center so >32 Gaussians hit each center pixel.
    n = 44
    w, h = 32, 32
    rng = np.random.default_rng(77)
    means2d = jnp.asarray(
        np.broadcast_to([16.0, 16.0], (1, n, 2)) + rng.uniform(-3.0, 3.0, (1, n, 2)),
        dtype=jnp.float32,
    )
    radii = jnp.full((1, n, 2), 14, dtype=jnp.int32)
    depths = jnp.linspace(2.0, 6.0, n, dtype=jnp.float32)[None]
    conics = jnp.broadcast_to(jnp.array([0.04, 0.0, 0.04], dtype=jnp.float32), (1, n, 3))
    opacities = jnp.full((1, n), 0.04, dtype=jnp.float32)

    with _backend_env("jax"):
        tiles = ops.intersect_tiles(means2d, radii, depths, w, h, tile_size=16)
        ref_ids, ref_w = ops.top_contributing_gaussians(means2d, conics, opacities, tiles, 36)
        empty_tiles = ops.intersect_tiles(
            means2d, jnp.zeros_like(radii), depths, w, h, tile_size=16
        )

    with _backend_env(backend):
        got_ids, got_w = ops.top_contributing_gaussians(means2d, conics, opacities, tiles, 36)
        assert got_ids.shape == (1, h, w, 36)
        # Ensure center pixels actually have > 32 contributors, exercising the k > 32 eviction loop.
        assert int((ref_ids[0, h // 2, w // 2] >= 0).sum()) == 36
        np.testing.assert_array_equal(np.asarray(got_ids), np.asarray(ref_ids))
        np.testing.assert_allclose(np.asarray(got_w), np.asarray(ref_w), rtol=1e-4, atol=1e-5)

        # k = 0 and empty intersections edge cases across all three dense query ops
        ids0, w0 = ops.top_contributing_gaussians(means2d, conics, opacities, tiles, 0)
        assert ids0.shape == (1, h, w, 0) and w0.shape == (1, h, w, 0)
        n_empty, a_empty = ops.count_contributing(means2d, conics, opacities, empty_tiles)
        c_ids_e, c_w_e = ops.contributing_gaussians(
            means2d, conics, opacities, empty_tiles, max_per_pixel=4
        )
        t_ids_e, t_w_e = ops.top_contributing_gaussians(means2d, conics, opacities, empty_tiles, 4)
        assert int(n_empty.sum()) == 0 and float(a_empty.sum()) == 0.0
        assert np.all(np.asarray(c_ids_e) == -1) and float(c_w_e.sum()) == 0.0
        assert np.all(np.asarray(t_ids_e) == -1) and float(t_w_e.sum()) == 0.0
