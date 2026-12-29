# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""The backward rasterizer of Pallas for 3D Gaussians and tiles of 16 x 16 pixels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = [pytest.mark.gpu, pytest.mark.pallas]

WIDTH, HEIGHT, TW, TH, IMAGES = 45, 37, 3, 3, 2


def _gaussians(n: int, cdim: int, seed: int = 0):
    """Gaussians of all sizes for each image, most of them almost transparent."""
    rng = np.random.default_rng(seed)
    means = rng.uniform([-6, -6], [WIDTH + 6, HEIGHT + 6], (IMAGES, n, 2))
    axes = rng.normal(size=(IMAGES, n, 2, 2)) * np.exp(rng.normal(0.5, 1.1, (IMAGES, n, 1, 1)))
    conics = np.linalg.inv(axes @ axes.transpose(0, 1, 3, 2) + 0.2 * np.eye(2))
    conics = np.stack([conics[..., 0, 0], conics[..., 0, 1], conics[..., 1, 1]], axis=-1)
    opacities = rng.uniform(0.003, 0.06, (IMAGES, n))
    opacities[:, ::40] = rng.uniform(0.5, 1.0, opacities[:, ::40].shape)
    opacities[:, ::97] = 1.0  # above the largest alpha at the center
    # No pixel sees these, but the culling leaves such thin Gaussians to the test of the pixels.
    conics[:, 1::50], opacities[:, 1::50] = (1.0, 0.99999, 1.0), 1e-39
    colors = rng.normal(0.4, 0.6, (IMAGES, n, cdim))
    return tuple(x.astype(np.float32) for x in (means, conics, colors, opacities))


def _reference(means, conics, colors, opacities, background, v_rgb, v_alpha):
    """Images, and gradients in ``float64``, with all Gaussians in the list of each tile."""
    n, cdim = colors.shape[1:]
    rgb, alpha = np.zeros((IMAGES, HEIGHT, WIDTH, cdim)), np.zeros((IMAGES, HEIGHT, WIDTH, 1))
    grads = [np.zeros((IMAGES, n, k)) for k in (2, 3, cdim, 1, 2)]
    g_background = np.zeros((IMAGES, cdim))
    y, x = (a.ravel() for a in np.mgrid[:HEIGHT, :WIDTH])
    for i in range(IMAGES):
        (mx, my), (a, b, c) = (
            means[i].T.astype(float)[..., None],
            conics[i].T.astype(float)[..., None],
        )
        dx, dy = mx - (x + 0.5), my - (y + 0.5)
        falloff = np.exp(-0.5 * (a * dx * dx + 2 * b * dx * dy + c * dy * dy))
        raw = opacities[i].astype(float)[:, None] * falloff
        is_hit = raw >= 1 / 255
        clamped = np.where(is_hit, np.minimum(raw, 0.99), 0.0)
        # A pixel ends before the first Gaussian that would leave 1e-4 of the light or less.
        behind = np.cumprod(1 - clamped, axis=0)
        is_on = ~np.maximum.accumulate(is_hit & (behind <= 1e-4), axis=0)
        clamped = np.where(is_on, clamped, 0.0)
        behind = np.cumprod(1 - clamped, axis=0)
        light, final = behind / (1 - clamped), behind[-1]
        weights = clamped * light
        color = colors[i].astype(float)
        v, v_a = v_rgb[i, y, x].astype(float), v_alpha[i, y, x, 0].astype(float)
        rgb[i, y, x] = weights.T @ color + final[:, None] * background[i]
        alpha[i, y, x, 0] = 1 - final
        # Derivative of the loss with respect to the alpha of each Gaussian at each pixel
        parts = weights * (color @ v.T)
        rest = parts.sum(0) - np.cumsum(parts, axis=0) + final * (v @ background[i] - v_a)
        g_alpha = light * (color @ v.T) - rest / (1 - clamped)
        g_raw = np.where(is_hit & is_on & (raw <= 0.99), g_alpha, 0.0)
        g_q = -raw * g_raw  # of half the quadratic form
        gx, gy = g_q * (a * dx + b * dy), g_q * (b * dx + c * dy)
        grads[0][i] = np.stack([gx.sum(1), gy.sum(1)], axis=1)
        terms = (0.5 * dx * dx, dx * dy, 0.5 * dy * dy)
        grads[1][i] = np.stack([(g_q * t).sum(1) for t in terms], axis=1)
        grads[2][i] = weights @ v
        grads[3][i, :, 0] = (falloff * g_raw).sum(1)
        grads[4][i] = np.stack([abs(gx).sum(1), abs(gy).sum(1)], axis=1)
        g_background[i] = final @ v
    return rgb, alpha, grads, g_background


@pytest.mark.parametrize("deterministic", [False, True], ids=["atomic", "deterministic"])
@pytest.mark.parametrize(
    "n, cdim, room",
    [
        (1500, 1, 16_384),
        (300, 2, 16_384),
        (1500, 3, 16_384),
        (1500, 3, 32),
        (1500, 4, 16_384),
        (500, 6, 16_384),
        (500, 8, 16_384),
    ],
)
def test_gradients_match_float64(monkeypatch, n, cdim, room, deterministic):
    """All gradients, with lists that are long enough for checkpoints and for all sizes of tasks."""
    from splatax._src.pallas import rasterize
    from splatax._src.pallas.rasterize import rasterize_3dgs_pallas

    # With little room for checkpoints, there are more steps between them.
    monkeypatch.setattr(rasterize, "_BWD_MAX_CKPTS_CAP", room)
    means, conics, colors, opacities = _gaussians(n, cdim)
    rng = np.random.default_rng(1)
    background = rng.uniform(size=(IMAGES, cdim)).astype(np.float32)
    v_rgb = rng.normal(size=(IMAGES, HEIGHT, WIDTH, cdim)).astype(np.float32)
    v_rgb[:, 5:20, 9:33] = 0.0  # Pixels without a gradient do not end the others.
    v_alpha = rng.normal(size=(IMAGES, HEIGHT, WIDTH, 1)).astype(np.float32)
    v_alpha[:, 5:20, 9:33] = 0.0
    tiles = IMAGES * TH * TW
    ids = np.arange(IMAGES * n).reshape(IMAGES, 1, n).repeat(TH * TW, axis=1).reshape(-1)
    offsets = (np.arange(tiles) * n).reshape(IMAGES, TH, TW)

    def images(means, conics, colors, opacities, carrier, background):
        return rasterize_3dgs_pallas(
            means,
            conics,
            colors,
            opacities,
            WIDTH,
            HEIGHT,
            16,
            jnp.asarray(offsets, jnp.int32),
            jnp.asarray(ids, jnp.int32),
            backgrounds=background,
            absgrad=True,
            absgrad_carrier=carrier,
            deterministic=deterministic,
        )

    @jax.jit
    def run(*args):
        out, pullback = jax.vjp(images, *args)
        return out, pullback((jnp.asarray(v_rgb), jnp.asarray(v_alpha)))

    args = (means, conics, colors, opacities, np.zeros_like(means), background)
    (rgb, alpha), (g_means, g_conics, g_colors, g_opacities, g_abs, g_background) = run(*args)
    expected = _reference(means, conics, colors, opacities, background, v_rgb, v_alpha)
    np.testing.assert_allclose(rgb, expected[0], atol=2e-5)
    np.testing.assert_allclose(alpha, expected[1], atol=2e-5)
    np.testing.assert_allclose(g_background, expected[3], rtol=1e-4, atol=1e-3)
    found = (g_means, g_conics, g_colors, g_opacities[..., None], g_abs)
    for x, y in zip(found, expected[2], strict=True):
        assert np.linalg.norm(x - y) < 2e-4 * np.linalg.norm(y)
        np.testing.assert_allclose(x, y, rtol=2e-2, atol=2e-4 * np.abs(y).max())


def _as_floats(rows, absgrad=False):
    """The numbers in the rows of deterministic gradients."""
    from splatax._src.pallas._integer_sums import _BITS
    from splatax._src.pallas._rasterize_3dgs_fused_bwd import _scales, gradient_row

    rows, n = np.array(rows), gradient_row(3, absgrad)
    sums = rows[..., : 2 * n].copy().view(np.int64).astype(np.float64)
    extents = rows[..., 2 * n : 2 * n + 1].copy().view(np.int8).astype(np.int64)
    scales = np.array(_scales(3, absgrad, as_rows=True))
    exponents = extents @ scales[:, :4].T + scales[:, 4] - _BITS
    factor = rows[..., 2 * n + 1 : 2 * n + 2].astype(np.float64)
    return sums * 2.0**exponents / np.where(factor == 0.0, np.inf, factor)


@pytest.mark.parametrize("deterministic", [False, True], ids=["atomic", "deterministic"])
@pytest.mark.parametrize("absgrad", [False, True])
def test_gradient_rows(absgrad, deterministic):
    """The rows for the optimizer kernels hold the same gradients."""
    from splatax._src.pallas._rasterize_3dgs_fused_bwd import gradient_row
    from splatax._src.pallas.rasterize import rasterize_3dgs_pallas

    n = 1500
    arrays = [jnp.asarray(x) for x in _gaussians(n, 3, seed=2)]
    v_rgb = jnp.asarray(
        np.random.default_rng(3).normal(size=(IMAGES, HEIGHT, WIDTH, 3)), jnp.float32
    )
    ids = np.arange(IMAGES * n).reshape(IMAGES, 1, n).repeat(TH * TW, axis=1).reshape(-1)
    offsets = (np.arange(IMAGES * TH * TW) * n).reshape(IMAGES, TH, TW)

    def loss(arrays, carrier, rows):
        rgb, _ = rasterize_3dgs_pallas(
            *arrays,
            WIDTH,
            HEIGHT,
            16,
            jnp.asarray(offsets, jnp.int32),
            jnp.asarray(ids, jnp.int32),
            absgrad=absgrad,
            absgrad_carrier=carrier,
            has_alpha_grad=False,
            deterministic=deterministic,
            grad_rows=rows,
        )
        return jnp.sum(rgb * v_rgb)

    zeros, size = jnp.zeros((IMAGES, n, 2)), gradient_row(3, absgrad, deterministic)
    (means, conics, colors, opacities), screen = jax.jit(jax.grad(loss, argnums=(0, 1)))(
        arrays, zeros, None
    )
    rows = jax.jit(jax.grad(loss, argnums=2))(arrays, None, jnp.zeros((IMAGES, n, size)))
    assert rows.shape == (IMAGES, n, size)
    rows = _as_floats(rows, absgrad) if deterministic else rows
    a, b, c = jnp.moveaxis(arrays[1], -1, 0)
    x, y = rows[..., 0], rows[..., 1]
    found = [
        jnp.stack([a * x + b * y, b * x + c * y], axis=-1),
        rows[..., 2:5] * jnp.array([0.5, 1.0, 0.5]),
        rows[..., 6:9],
        -rows[..., 5] / jnp.maximum(arrays[3], 1 / 255),
        rows[..., 9:],
    ]
    for x, y in zip(
        found, (means, conics, colors, opacities, screen[..., : 2 * absgrad]), strict=True
    ):
        np.testing.assert_allclose(x, y, rtol=1e-3, atol=1e-5 * float(jnp.abs(y).max(initial=1e-9)))


def test_long_lists(monkeypatch):
    """The forward kernel goes through long lists in segments, and saves the groups of each pair."""
    from splatax._src.pallas import _rasterize_3dgs_aux as aux, _rasterize_3dgs_generic as generic
    from splatax._src.pallas._rasterize_3dgs_fused_bwd import gradient_row
    from splatax._src.pallas.rasterize import rasterize_3dgs_pallas

    n, tiles = 6000, 16
    size = 16 * tiles
    rng = np.random.default_rng(0)
    axes = rng.normal(size=(n, 2, 2)) * np.exp(rng.normal(1.0, 0.8, (n, 1, 1)))
    conics = np.linalg.inv(axes @ axes.transpose(0, 2, 1) + 0.2 * np.eye(2))
    arrays = (
        rng.uniform(70, 110, (1, n, 2)),
        np.stack([conics[:, 0, 0], conics[:, 0, 1], conics[:, 1, 1]], axis=-1)[None],
        rng.random((1, n, 3)),
        rng.uniform(0.003, 0.045, (1, n)),
    )
    # Two tiles have long lists, and the pixels in the middle become opaque.
    lists = [np.sort(rng.choice(n, 100, replace=False)) for _ in range(tiles * tiles)]
    lists[5 * tiles + 5], lists[5 * tiles + 6] = np.arange(n), np.arange(4000)
    offsets = np.cumsum([0, *map(len, lists)])[:-1].reshape(1, tiles, tiles)
    v_rgb = jnp.asarray(rng.normal(size=(1, size, size, 3)), jnp.float32)

    def run():
        def loss(rows):
            rgb, alpha = rasterize_3dgs_pallas(
                *(jnp.asarray(x, jnp.float32) for x in arrays),
                size,
                size,
                16,
                jnp.asarray(offsets, jnp.int32),
                jnp.asarray(np.concatenate(lists), jnp.int32),
                has_alpha_grad=False,
                deterministic=True,
                grad_rows=rows,
            )
            return jnp.sum(rgb * v_rgb), (rgb, alpha)

        zeros = jnp.zeros((1, n, gradient_row(3, False, True)))
        rows, images = jax.jit(jax.grad(loss, has_aux=True))(zeros)
        return *images, _as_floats(rows)

    join, joined = generic._combine_fwd_split_3dgs, []
    monkeypatch.setattr(
        generic, "_combine_fwd_split_3dgs", lambda *a, **k: joined.append(1) or join(*a, **k)
    )
    rgb, alpha, grads = run()
    is_opaque = alpha[0, 80:96, 80:112] > 1 - 2e-4
    assert joined and 0.1 < jnp.mean(is_opaque) < 0.9
    with monkeypatch.context() as patch:
        # More Gaussians need all bits of a pair, and the groups go to an array of their own.
        patch.setattr(aux, "_INDEX_BITS", 0)
        for x, y in zip(run(), (rgb, alpha, grads), strict=True):
            np.testing.assert_array_equal(x, y)
    joined.clear()
    monkeypatch.setattr(generic, "_FWD_SPLIT_MIN_LEN_3DGS", 1 << 30)
    for x, y, atol in zip(run(), (rgb, alpha, grads), (5e-6, 1e-6, 1e-3), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-4, atol=atol)
    assert not joined


@pytest.mark.parametrize("bits", [24, 0], ids=["in_pairs", "in_array"])
def test_pairs_without_a_gaussian(monkeypatch, bits):
    """The list of the last tile can end with -1 if nobody counts the pairs."""
    from splatax._src.pallas import _rasterize_3dgs_aux as aux
    from splatax._src.pallas.rasterize import rasterize_3dgs_pallas

    monkeypatch.setattr(aux, "_INDEX_BITS", bits)
    arrays = [jnp.asarray(x[:1]) for x in _gaussians(100, 3)]
    offsets = jnp.arange(TH * TW, dtype=jnp.int32).reshape(1, TH, TW) * 100
    ids = np.tile(np.arange(100, dtype=np.int32), TH * TW)

    def run(ids):
        def loss(arrays):
            images = rasterize_3dgs_pallas(
                *arrays, WIDTH, HEIGHT, 16, offsets, jnp.asarray(ids), deterministic=True
            )
            return jnp.sum(images[0]) + jnp.sum(images[1] ** 2)

        return jax.jit(jax.grad(loss))(arrays)

    for x, y in zip(run(np.pad(ids, (0, 700), constant_values=-1)), run(ids), strict=True):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("opacity", [0.05, 0.98])
def test_integer_sums_have_room(opacity):
    """Black Gaussians before a bright background: the largest gradients for the light that is left."""
    from splatax._src.pallas._rasterize_3dgs_aux import _aos_stride_3dgs, _pack_aos_3dgs_pallas
    from splatax._src.pallas._rasterize_3dgs_fused_bwd import gradient_row
    from splatax._src.pallas.rasterize import rasterize_3dgs_pallas

    size, tiles = 512, 32
    # So wide that all pixels see the center of the first one, and one that covers a few pixels
    means = jnp.array([[200.5, 300.5], [7.0, 9.0]], jnp.float32)
    conics = jnp.array([[1e-9, 0.0, 1e-9], [0.1, 0.05, 0.2]], jnp.float32)
    opacities = jnp.array([opacity, 0.5], jnp.float32)
    pack = {"m_count": 2, "cdim": 3, "aos_stride": _aos_stride_3dgs(3), "tile_size": 16}
    flat = means.ravel(), conics.ravel(), jnp.zeros((6,)), opacities
    packed = _pack_aos_3dgs_pallas(*flat, **pack)
    offsets = jnp.arange(tiles * tiles, dtype=jnp.int32).reshape(1, tiles, tiles) * 2
    ids = jnp.tile(jnp.arange(2, dtype=jnp.int32), tiles * tiles)

    def gradients(deterministic):
        def loss(rows):
            zeros = (jnp.zeros((1, 2, k)) for k in (2, 3, 3))
            rgb, _ = rasterize_3dgs_pallas(
                *zeros,
                jnp.zeros((1, 2)),
                size,
                size,
                16,
                offsets,
                ids,
                backgrounds=jnp.full((1, 3), 50.0),
                has_alpha_grad=False,
                deterministic=deterministic,
                rows=packed,
                grad_rows=rows,
            )
            return jnp.sum(rgb)

        return jax.jit(jax.grad(loss))(jnp.zeros((1, 2, gradient_row(3, False, deterministic))))

    expected = gradients(False)[0]
    assert expected[0, 5] == pytest.approx(3 * 50 * opacity * size**2, rel=1e-2)
    np.testing.assert_allclose(_as_floats(gradients(True))[0], expected, rtol=1e-4)


def test_nan_cotangents_stay_visible():
    """Integers have no NaN, so the deterministic gradients must get it in another way."""
    from splatax._src.pallas.rasterize import rasterize_3dgs_pallas

    arrays = [jnp.asarray(x[:1, :8]) for x in _gaussians(8, 3)]
    offsets = jnp.arange(TH * TW, dtype=jnp.int32).reshape(1, TH, TW) * 8
    ids = jnp.tile(jnp.arange(8, dtype=jnp.int32), TH * TW)
    weights = jnp.ones((HEIGHT, WIDTH, 1)).at[3, 4].set(jnp.nan)

    def loss(arrays):
        images = rasterize_3dgs_pallas(*arrays, WIDTH, HEIGHT, 16, offsets, ids, deterministic=True)
        return jnp.sum(images[0] * weights)

    assert all(jnp.isnan(g).any() for g in jax.tree.leaves(jax.grad(loss)(arrays)))


@pytest.mark.parametrize(
    "tiles, room, checkpoints",
    [(1, 0, 0), (37, 0, 0), (2000, 0, 0), (3000, 4096, 2500), (99, 64, 80)],
)
def test_backward_plan(tiles, room, checkpoints):
    """Every segment with pairs is there once, and the classes of lengths are in order."""
    from splatax._src.pallas._backward_plan import mgpu_plan_backward

    rng, stride = np.random.default_rng(tiles), 128
    first = rng.integers(0, 50, tiles) * stride
    length = np.where(rng.random(tiles) < 0.3, 0, rng.exponential(300, tiles).astype(int))
    tile, end = rng.integers(0, tiles, room), rng.integers(4, 60, room) * stride
    doublings = rng.integers(0, 3, room)
    segments, counts = mgpu_plan_backward(
        jnp.asarray(np.stack([first, first + length], 1).reshape(-1), jnp.int32),
        jnp.asarray([checkpoints], jnp.int32) if room else None,
        jnp.asarray(np.stack([tile, end + doublings], 1).reshape(-1), jnp.int32) if room else None,
        total_tiles=tiles,
        max_ckpts=room,
        stride=stride,
    )
    n_long, n_tasks = map(int, counts)
    found = np.asarray(segments).reshape(-1, 4)[: n_tasks // 2 - n_long]
    tails = [(t, a, a + k, -1) for t, (a, k) in enumerate(zip(first, length, strict=True)) if k]
    inner = [
        (tile[k], end[k] - (stride << doublings[k]), end[k], k)
        for k in range(min(checkpoints, room))
    ]
    assert sorted(map(tuple, found.tolist())) == sorted(
        map(tuple, np.array(tails + inner).tolist())
    )
    # Two classes for each power of two
    pairs = found[:, 2] - found[:, 1]
    kind = np.maximum(pairs, 2).astype(np.float32).view(np.int32) >> 22
    assert np.all(np.diff(kind) <= 0)
    least = np.maximum(pairs.sum() // 3413, 2).astype(np.float32).view(np.int32) >> 22
    assert n_long == np.sum(kind > least)
