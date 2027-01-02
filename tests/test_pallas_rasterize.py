# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Pallas 3DGS, 2DGS, and 3DGUT/Eval3D rasterization forward/backward parity."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import splatax._src.ops as ops
from _pallas_helpers import (
    _backend_env,
    _make_scene,
    _rel_l2,
)
from splatax import ActivatedGaussians, Cameras, RenderConfig, render
from splatax.cameras import UnscentedTransform


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize(
    "images, th, tw", [(2, 33, 83), (1, 90, 100), (1, 128, 128), (1, 135, 240), (3, 104, 107)]
)
def test_lpt_stable_snake_order(images, th, tw):
    """Include equal buckets across warps, multiple cameras and a short last band.

    The last two sizes, one of them an image of 3840 x 2160 pixels, have too many tiles for the
    shared memory.
    """
    from splatax._src.pallas._worklist import mgpu_build_tile_order_lpt

    band = 8
    tiles = np.arange(images * th * tw).reshape(images, th, tw)
    path = []
    for image in tiles:
        for i, left in enumerate(range(0, tw, band)):
            rows = range(th) if i % 2 == 0 else reversed(range(th))
            for row in rows:
                strip = image[row, left : left + band]
                path.extend(strip if row % 2 == 0 else strip[::-1])

    # Each length below starts a new bucket except 1 and 2, which share one.
    lengths = np.resize(np.array([0, 1, 2, 3, 4, 6, 8, 12, 16], np.int32), tiles.size)
    counts = np.cumsum(lengths, dtype=np.int32)
    order = mgpu_build_tile_order_lpt(
        jnp.asarray(counts - lengths),
        jnp.array([counts[-1]], dtype=jnp.int32),
        n_imgs=images,
        th=th,
        tw=tw,
        n_isects=int(counts[-1]) + 128,
        has_pair_count=True,
        tile_width=band,
    )
    priority = np.where(lengths == 1, 2, lengths)
    expected = sorted(path, key=lambda tile: -priority[tile])
    np.testing.assert_array_equal(order, expected)


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
@pytest.mark.parametrize("antialiased", [False, True])
@pytest.mark.parametrize("tile_size", [8, 16])
def test_pallas_3dgs_parity_fwd_bwd(antialiased, tile_size):
    """Pallas 3DGS forward & backward under @jax.jit match CuTe and pure JAX."""
    means, quats, scales, opacities, coeffs, viewmats, Ks, bg = _make_scene(seed=13, n=128, c=2)
    width, height = 96, 80
    rng = np.random.default_rng(19)
    w_rgb = jnp.asarray(rng.standard_normal((2, height, width, 4)), dtype=jnp.float32)
    perturbation = jnp.zeros((2, 128, 2), dtype=jnp.float32)
    gaussians = ActivatedGaussians(means, quats, scales, opacities, coeffs[:, :1], coeffs[:, 1:])
    config = RenderConfig(
        sh_degree=3, depth="expected", tile_size=tile_size, antialiased=antialiased, absgrad=True
    )

    def _loss(gaussians, viewmats, perturbation):
        cameras = Cameras(viewmats, Ks, width, height)
        out = render(gaussians, cameras, config, background=bg, means2d_perturbation=perturbation)
        rgb = jnp.concatenate([out.rgb, out.depth], axis=-1)
        return jnp.sum(rgb * w_rgb) + jnp.sum(out.alpha), (rgb, out.alpha)

    def _eval(backend: str):
        with _backend_env(backend):
            step = jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True))
            value, grads = step(gaussians, viewmats, perturbation)
            return value, jax.tree.leaves(grads)

    (_lc, (rc, ac)), gc = _eval("cute")
    (_lp, (rp, ap)), gp = _eval("pallas")
    assert _rel_l2(rp, rc) < 1e-5
    assert _rel_l2(ap, ac) < 1e-5
    for g_p, g_c in zip(gp, gc, strict=True):
        assert _rel_l2(g_p, g_c) < 5e-5

    if antialiased and tile_size == 16:
        (_, (rj, aj)), gj = _eval("jax")
        assert _rel_l2(rp, rj) < 1e-5
        assert _rel_l2(ap, aj) < 1e-5
        for g_p, g_j in zip(gp, gj, strict=True):
            assert _rel_l2(g_p, g_j) < 3e-5


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_pallas_2dgs_parity_fwd_bwd():
    """Pallas 2DGS projection + rasterizer (distloss, normals, absgrad) match CuTe."""
    means, quats, scales, opacities, coeffs, viewmats, Ks, bg = _make_scene(
        seed=23, n=128, c=2, sh_degree=2
    )
    width, height = 96, 80
    rng = np.random.default_rng(29)
    w_rgb = jnp.asarray(rng.standard_normal((2, height, width, 4)), dtype=jnp.float32)
    w_nor = jnp.asarray(rng.standard_normal((2, height, width, 3)), dtype=jnp.float32)
    w_dist = jnp.asarray(rng.standard_normal((2, height, width, 1)), dtype=jnp.float32)
    perturbation = jnp.zeros((2, 128, 2), dtype=jnp.float32)
    gaussians = ActivatedGaussians(means, quats, scales, opacities, coeffs[:, :1], coeffs[:, 1:])
    config = RenderConfig(
        method="2dgs",
        sh_degree=2,
        depth="expected",
        median_depth=True,
        normals=True,
        distortion=True,
        tile_size=16,
        absgrad=True,
    )

    def _loss(gaussians, viewmats, perturbation):
        cameras = Cameras(viewmats, Ks, width, height)
        out = render(gaussians, cameras, config, background=bg, means2d_perturbation=perturbation)
        rgb = jnp.concatenate([out.rgb, out.depth], axis=-1)
        loss = (
            jnp.sum(rgb * w_rgb)
            + jnp.sum(out.alpha)
            + jnp.sum(out.normals * w_nor)
            + jnp.sum(out.distortion * w_dist)
        )
        return loss, (rgb, out.alpha, out.normals, out.distortion, out.median_depth)

    def _eval(backend: str):
        with _backend_env(backend):
            step = jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2), has_aux=True))
            value, grads = step(gaussians, viewmats, perturbation)
            return value, jax.tree.leaves(grads)

    (_, out_c), gc = _eval("cute")
    (_, out_p), gp = _eval("pallas")
    for op_, oc_ in zip(out_p, out_c, strict=True):
        assert _rel_l2(op_, oc_) < 5e-5
    for g_p, g_c in zip(gp, gc, strict=True):
        assert _rel_l2(g_p, g_c) < 5e-5


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
@pytest.mark.parametrize("camera_model", ["pinhole", "fisheye"])
def test_pallas_3dgut_eval3d_parity_fwd_bwd(camera_model):
    """Pallas UT projection + Eval3D rasterizer (inline pinhole & fisheye rays) match CuTe."""
    means, quats, scales, opacities, coeffs, viewmats, Ks, bg = _make_scene(
        seed=31, n=96, c=1, sh_degree=1
    )
    width, height = 64, 64
    rng = np.random.default_rng(37)
    w_rgb = jnp.asarray(rng.standard_normal((1, height, width, 4)), dtype=jnp.float32)
    w_nor = jnp.asarray(rng.standard_normal((1, height, width, 3)), dtype=jnp.float32)

    gaussians = ActivatedGaussians(means, quats, scales, opacities, coeffs[:, :1], coeffs[:, 1:])
    cameras = Cameras(viewmats, Ks, width, height, model=camera_model)
    config = RenderConfig(
        method="3dgut",
        sh_degree=1,
        depth="expected",
        ray_depth=True,
        normals=True,
        tile_size=8,
        unscented=UnscentedTransform(require_all_sigma_points_valid=True),
    )

    def _loss(gaussians):
        out = render(gaussians, cameras, config, background=bg)
        rgb = jnp.concatenate([out.rgb, out.depth], axis=-1)
        loss = jnp.sum(rgb * w_rgb) + jnp.sum(out.alpha) + jnp.sum(out.normals * w_nor)
        return loss, (rgb, out.alpha, out.normals)

    def _eval(backend: str):
        with _backend_env(backend):
            step = jax.jit(jax.value_and_grad(_loss, has_aux=True))
            value, grads = step(gaussians)
            return value, jax.tree.leaves(grads)

    (_, out_c), gc = _eval("cute")
    (_, out_p), gp = _eval("pallas")
    for op_, oc_ in zip(out_p, out_c, strict=True):
        assert _rel_l2(op_, oc_) < 5e-5
    for g_p, g_c in zip(gp, gc, strict=True):
        assert _rel_l2(g_p, g_c) < 5e-5


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cute", marks=pytest.mark.cute),
        pytest.param("pallas", marks=pytest.mark.pallas),
    ],
)
def test_has_alpha_grad_false_parity(backend: str):
    """_has_alpha_grad=False matches _has_alpha_grad=True when loss only depends on rgb."""
    w, h, tile_size = 64, 48, 16
    tw, th = (w + tile_size - 1) // tile_size, (h + tile_size - 1) // tile_size
    means, quats, scales, opa, sh_c, viewmats, Ks, _bg = _make_scene(seed=21, n=96, c=2)
    with _backend_env(backend):
        rad, m2d, dep, con, _ = ops.project_3dgs(means, None, quats, scales, viewmats, Ks, w, h)
        col = ops.spherical_harmonics(3, means, viewmats, sh_c, masks=jnp.all(rad > 0, axis=-1))
        _, isect_ids, fids, pc = ops.intersect_tiles(
            m2d, rad, dep, tile_size, tw, th, sort=True, _return_pair_count=True
        )
        offs = ops.encode_tile_offsets(isect_ids, 2, tw, th, _pair_count=pc)
        bcast_op = jnp.broadcast_to(opa[None, :], (2, 96))
        rng = np.random.default_rng(22)
        wt = jnp.asarray(rng.uniform(0.1, 1.0, size=(2, h, w, 3)), dtype=jnp.float32)

        for bg in (None, jnp.array([[0.2, 0.4, 0.6], [0.1, 0.3, 0.5]], dtype=jnp.float32)):

            def _rast_loss(m, c, cl, op, *, hag: bool, _bg=bg):
                rgb, _alpha = ops.rasterize_3dgs(
                    m,
                    c,
                    cl,
                    op,
                    w,
                    h,
                    tile_size,
                    offs,
                    fids,
                    backgrounds=_bg,
                    _pair_count=pc,
                    _has_alpha_grad=hag,
                )
                return jnp.sum(rgb * wt)

            gt = jax.grad(lambda m, c, cl, op: _rast_loss(m, c, cl, op, hag=True), (0, 1, 2, 3))(
                m2d, con, col, bcast_op
            )
            gf = jax.grad(lambda m, c, cl, op: _rast_loss(m, c, cl, op, hag=False), (0, 1, 2, 3))(
                m2d, con, col, bcast_op
            )
            for a, b in zip(gt, gf, strict=True):
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize(
    ("method", "tile_size", "width", "height"),
    [("3dgs", 4, 2048, 520), ("2dgs", 4, 2048, 520), ("3dgut", 8, 2048, 2056)],
)
def test_generic_rasterizers_above_65535_tiles(method, tile_size, width, height):
    """CUDA allows 65,535 blocks on the y and z axes of a grid, so tiles belong on the x axis."""
    assert (width // tile_size) * (height // tile_size) > 65_535
    means, quats, scales, opacities, coeffs, viewmats, _, _ = _make_scene(seed=3, n=64, c=1)
    colors = coeffs[:, :2].reshape(64, 6)
    K = [[1500.0, 0.0, width / 2], [0.0, 1500.0, height / 2], [0.0, 0.0, 1.0]]
    gaussians = ActivatedGaussians(means, quats, scales * 0.2, opacities)
    config = RenderConfig(method=method, tile_size=tile_size, max_intersections=1 << 18)

    def run(backend: str):
        def loss(gaussians, colors, twist):
            # Backends agree on the gradient of a rigid camera motion, not on that of raw matrix
            # entries.
            x, y, z, *shift = twist
            motion = jnp.array([[0, -z, y], [z, 0, -x], [-y, x, 0], [0, 0, 0]])
            motion = jnp.column_stack([motion, jnp.array([*shift, 0.0])])
            moved = viewmats + motion @ viewmats
            cameras = Cameras(moved, jnp.asarray([K], dtype=jnp.float32), width, height)
            out = render(gaussians, cameras, config, colors=colors)
            return jnp.sum(out.rgb**2) + jnp.sum(out.alpha), (out.rgb, out.alpha, out.overflow)

        with _backend_env(backend):
            step = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True))
            return step(gaussians, colors, jnp.zeros(6))

    got, want = run("pallas"), run("jax")
    assert not got[0][1][2]
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        assert _rel_l2(a, b) < 2e-3


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_pallas_3dgs_fused_bwd_variants():
    """Fused MLIR 3DGS backward matches CuTe across cdim=1..4, flags, and empty has_bg."""
    from splatax._src.cute.rasterize import rasterize_3dgs_cute
    from splatax._src.ops.intersection import encode_tile_offsets, intersect_tiles
    from splatax._src.pallas.rasterize import rasterize_3dgs_pallas

    ts = 16
    configs = [
        (1, 37, 53, 250, 1, False, False, False, True, False),
        (1, 48, 64, 300, 2, True, True, False, True, False),
        (2, 64, 80, 400, 3, True, True, True, True, False),
        (1, 64, 80, 300, 3, False, False, False, False, False),
        (1, 50, 70, 300, 4, True, True, True, False, False),
        (2, 32, 48, 40, 3, True, True, False, True, True),
    ]
    for idx, (
        n_imgs,
        h_px,
        w_px,
        m_cnt,
        cdim,
        absgrad,
        has_bg,
        has_mask,
        has_ag,
        empty,
    ) in enumerate(configs):
        rng = np.random.default_rng(710 + idx)
        tw, th = (w_px + ts - 1) // ts, (h_px + ts - 1) // ts
        m2d = jnp.asarray(rng.uniform(0, w_px, size=(n_imgs, m_cnt, 2)), dtype=jnp.float32)
        m2d = m2d.at[..., 1].set(rng.uniform(0, h_px, size=(n_imgs, m_cnt)))
        ca = rng.uniform(0.05, 0.4, size=(n_imgs, m_cnt))
        cb = rng.uniform(-0.08, 0.08, size=(n_imgs, m_cnt))
        cc = rng.uniform(0.05, 0.4, size=(n_imgs, m_cnt))
        con = jnp.asarray(np.stack([ca, cb, cc], axis=-1), dtype=jnp.float32)
        col = jnp.asarray(rng.uniform(0.0, 1.0, size=(n_imgs, m_cnt, cdim)), dtype=jnp.float32)
        opa = jnp.asarray(rng.uniform(0.1, 1.0, size=(n_imgs, m_cnt)), dtype=jnp.float32)
        bg = (
            jnp.asarray(rng.uniform(0.0, 1.0, size=(n_imgs, cdim)), dtype=jnp.float32)
            if has_bg
            else None
        )
        mask = None
        if has_mask:
            mk = rng.uniform(size=(n_imgs, th, tw)) > 0.25
            mk[0, 0, 0] = False
            mask = jnp.asarray(mk, dtype=jnp.bool_)
        if empty:
            offsets = jnp.zeros((n_imgs, th, tw), dtype=jnp.int32)
            fids = jnp.zeros((0,), dtype=jnp.int32)
        else:
            radii = jnp.full((n_imgs, m_cnt, 2), 6, dtype=jnp.int32)
            depths = jnp.asarray(rng.uniform(0.5, 10.0, size=(n_imgs, m_cnt)), dtype=jnp.float32)
            _, isect_ids, fids = intersect_tiles(
                m2d, radii, depths, tile_size=ts, tile_width=tw, tile_height=th
            )
            offsets = encode_tile_offsets(isect_ids, n_imgs, tw, th)

        v_rgb = jnp.asarray(rng.normal(size=(n_imgs, h_px, w_px, cdim)), dtype=jnp.float32)
        v_alp = jnp.asarray(rng.normal(size=(n_imgs, h_px, w_px, 1)), dtype=jnp.float32)
        carrier0 = jnp.zeros_like(m2d) if absgrad else None

        def _make_run(fn):
            def _call(m2, co, cl, op, bg_i, car_i):
                return fn(
                    m2,
                    co,
                    cl,
                    op,
                    w_px,
                    h_px,
                    ts,
                    offsets,
                    fids,
                    backgrounds=bg_i,
                    masks=mask,
                    absgrad=absgrad,
                    absgrad_carrier=car_i,
                    has_alpha_grad=has_ag,
                )

            fwd_out, vjp_fn = jax.vjp(_call, m2d, con, col, opa, bg, carrier0)
            return fwd_out, vjp_fn((v_rgb, v_alp))

        c_fwd, c_bwd = jax.jit(lambda: _make_run(rasterize_3dgs_cute))()
        p_fwd, p_bwd = jax.jit(lambda: _make_run(rasterize_3dgs_pallas))()
        for cf, pf in zip(c_fwd, p_fwd, strict=True):
            np.testing.assert_allclose(np.asarray(pf), np.asarray(cf), rtol=1e-4, atol=1e-4)
        for cg, pg in zip(c_bwd, p_bwd, strict=True):
            if cg is None and pg is None:
                continue
            np.testing.assert_allclose(np.asarray(pg), np.asarray(cg), rtol=2e-4, atol=2e-4)
        if empty and has_bg:
            ana_bg = np.asarray(v_rgb.sum(axis=(1, 2)))
            np.testing.assert_allclose(np.asarray(p_bwd[4]), ana_bg, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(np.asarray(c_bwd[4]), ana_bg, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("slots", [385, 8192], ids=["single", "split-k"])
def test_pallas_trainer_rgb_backward(slots):
    """Compare scalar and RGB accumulators on a partial tile with long, occluded rays."""
    from splatax._src.pallas.rasterize import rasterize_3dgs_pallas

    rng = np.random.default_rng(719)
    # Only the first 385 slots are live. A padded capacity of 8192 enables Split-K.
    n, w, h = 65_536, 15, 13
    m2d = jnp.asarray(rng.uniform(4, 10, size=(1, n, 2)), jnp.float32)
    con = jnp.broadcast_to(jnp.array([0.04, 0.0, 0.04], jnp.float32), (1, n, 3))
    # Pass quadrant culling but miss every pixel centre across chunk and split boundaries.
    misses = jnp.array([31, 32, 127, 128, 255, 256])
    m2d = m2d.at[:, misses].set(4.0)
    con = con.at[:, misses].set(jnp.array([50.0, 0.0, 50.0]))
    # Reverse traversal reuses the same partial sums. Follow a live chunk with
    # fully culled rows, then rows reaching only one of the four quadrants.
    m2d = m2d.at[:, 288:352].set(-32.0)
    misses = jnp.concatenate([misses, jnp.arange(288, 352)])
    quadrants = jnp.array([[4, 4], [11, 4], [4, 11], [11, 11]], jnp.float32)
    m2d = m2d.at[:, 64:96].set(jnp.tile(quadrants, (8, 1)))
    con = con.at[:, 64:96].set(jnp.array([1.0, 0.0, 1.0]))
    col = jnp.asarray(rng.random((1, n, 3)), jnp.float32)
    col = col.at[:, ::3, 0].set(0.0).at[:, 1::3, 1].set(-0.1).at[:, 2::3, 2].set(0.0)
    opa = jnp.asarray(rng.uniform(0.012, 0.025, size=(1, n)), jnp.float32)
    opa = opa.at[:, 160:168].set(0.98)
    grad = jnp.asarray(rng.normal(size=(1, h, w, 3)), jnp.float32)

    def loss(m, c, rgb, op, fast, mask):
        pixels, _ = rasterize_3dgs_pallas(
            m,
            c,
            rgb,
            op,
            w,
            h,
            16,
            jnp.zeros((1, 1, 1), jnp.int32),
            jnp.arange(slots, dtype=jnp.int32),
            pair_count=jnp.array([385], jnp.int32),
            radii=jnp.ones((1, n, 2), jnp.int32),
            has_alpha_grad=False,
            skip_invisible_zero=fast,
            mask_sh_grad=mask,
        )
        return jnp.sum(pixels * grad)

    run = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2, 3)), static_argnums=(4, 5))
    ref, ref_grads = run(m2d, con, col, opa, False, False)
    out, grads = run(m2d, con, col, opa, True, False)
    assert np.any(np.asarray(ref_grads[2][0, 384]))  # some rays reach the final segment
    assert np.all(np.any(np.asarray(ref_grads[2][0, 64:96]) != 0, axis=-1))
    np.testing.assert_array_equal(out, ref)
    for actual, expected in zip(grads, ref_grads, strict=True):
        np.testing.assert_array_equal(np.asarray(actual[0, misses]), 0.0)
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=1e-5, equal_nan=False)

    masked, masked_grads = run(m2d, con, col, opa, True, True)
    np.testing.assert_array_equal(masked, out)
    assert np.any(np.asarray(grads[2])[np.asarray(col <= 0)] != 0)
    for i, (actual, expected) in enumerate(zip(masked_grads, grads, strict=True)):
        if i == 2:
            expected = jnp.where(col > 0, expected, 0.0)
            np.testing.assert_array_equal(np.asarray(actual)[np.asarray(col <= 0)], 0.0)
        # Several warps add to a gradient, in any order.
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7, equal_nan=False)


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("max_ckpts, count", [(1, 0), (128, 1), (512, 4)])
def test_trainer_split_k_short_tail_and_room(monkeypatch, max_ckpts, count):
    """Short tails need no checkpoint, and with less room there are more steps between them."""
    from splatax._src.pallas import rasterize as rast

    # 65,536 live pairs (twice that allocated) give a tail budget of 32. Tile 0
    # has 32 entries after its first boundary, tile 1 has 33 after its last.
    n, tw, th = 65_536, 32, 16
    first, active = 256 + 32, (256 + 32) + (1024 + 33)
    offsets = np.empty(tw * th, np.int32)
    offsets[:2] = [0, first]
    offsets[2:] = np.linspace(active, n, offsets.size - 2, endpoint=False, dtype=np.int32)
    # Give every tile distinct contributors so skipped or repeated tails are detectable.
    tiles = np.repeat(np.arange(offsets.size), np.diff(np.append(offsets, n)))
    xy = jnp.asarray(np.stack((tiles % tw, tiles // tw), axis=-1) * 16 + 8, jnp.float32)[None]
    con = jnp.broadcast_to(jnp.array([0.015, 0.0, 0.015], jnp.float32), (1, n, 3))
    rgb = jnp.asarray(np.random.default_rng(17).random((1, n, 3)), jnp.float32)
    opa = jnp.full((1, n), 0.006, jnp.float32)

    def loss(m, c, col, op):
        pixels, _ = rast.rasterize_3dgs_pallas(
            m,
            c,
            col,
            op,
            tw * 16,
            th * 16,
            16,
            jnp.asarray(offsets.reshape(1, th, tw)),
            jnp.tile(jnp.arange(n, dtype=jnp.int32), 2),
            pair_count=jnp.array([n], jnp.int32),
            radii=jnp.ones((1, n, 2), jnp.int32),
            has_alpha_grad=False,
            skip_invisible_zero=True,
        )
        return pixels.sum()

    run = jax.value_and_grad(loss, argnums=(0, 1, 2, 3))
    monkeypatch.setattr(rast, "_BWD_MAX_CKPTS_CAP", 0)
    ref, ref_grads = run(xy, con, rgb, opa)
    forward = rast._forward_3dgs_pallas
    saved = []

    def capture(*args, **kwargs):
        out = forward(*args, **kwargs)
        saved.append((out[5], out[4].reshape(-1, 2)[:, 0]))
        return out

    monkeypatch.setattr(rast, "_BWD_MAX_CKPTS_CAP", max_ckpts)
    monkeypatch.setattr(rast, "_forward_3dgs_pallas", capture)
    actual, grads = run(xy, con, rgb, opa)
    requests, tail_start = saved[0]
    np.testing.assert_array_equal(requests, [count])
    np.testing.assert_array_equal(tail_start[:2], [0, 1024 if count else 0])
    np.testing.assert_array_equal(actual, ref)
    assert np.all(np.asarray(grads[2]) > 0)
    for g, expected in zip(grads, ref_grads, strict=True):
        np.testing.assert_allclose(g, expected, rtol=2e-4, atol=1e-5, equal_nan=False)


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_cute_3dgs_aos_forward_determinism():
    """CuTe AoS double-buffered forward rasterizer is deterministic and matches Pallas."""
    from splatax._src.cute.rasterize import rasterize_3dgs_cute
    from splatax._src.ops.intersection import encode_tile_offsets, intersect_tiles
    from splatax._src.pallas.rasterize import rasterize_3dgs_pallas

    rng = np.random.default_rng(720)
    m_cnt, h_px, w_px, ts = 450, 64, 64, 16
    tw, th = w_px // ts, h_px // ts
    m2d = jnp.asarray(rng.uniform(16.0, 48.0, size=(1, m_cnt, 2)), dtype=jnp.float32)
    rad = jnp.full((1, m_cnt, 2), 32, dtype=jnp.int32)
    dep = jnp.asarray(rng.uniform(1.0, 10.0, size=(1, m_cnt)), dtype=jnp.float32)
    con = jnp.asarray(np.broadcast_to(np.array([0.02, 0.0, 0.02], dtype=np.float32), (1, m_cnt, 3)))
    col = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, m_cnt, 3)), dtype=jnp.float32)
    opa = jnp.asarray(rng.uniform(0.05, 0.25, size=(1, m_cnt)), dtype=jnp.float32)

    _, isect_ids, fids, pc = intersect_tiles(
        m2d, rad, dep, tile_size=ts, tile_width=tw, tile_height=th, _return_pair_count=True
    )
    offs = encode_tile_offsets(isect_ids, 1, tw, th, _pair_count=pc)
    assert int(np.asarray(pc).item()) >= 2 * m_cnt

    j_cute_pc = jax.jit(
        lambda: rasterize_3dgs_cute(m2d, con, col, opa, w_px, h_px, ts, offs, fids, pair_count=pc)
    )
    runs = [tuple(np.asarray(x) for x in j_cute_pc()) for _ in range(5)]
    for i in range(1, 5):
        assert np.array_equal(runs[0][0], runs[i][0])
        assert np.array_equal(runs[0][1], runs[i][1])

    pc_i = int(np.asarray(pc).item())
    rc2, ac2 = jax.jit(
        lambda: rasterize_3dgs_cute(m2d, con, col, opa, w_px, h_px, ts, offs, fids[:pc_i])
    )()
    assert np.array_equal(runs[0][0], np.asarray(rc2))
    assert np.array_equal(runs[0][1], np.asarray(ac2))

    rp, ap = jax.jit(
        lambda: rasterize_3dgs_pallas(m2d, con, col, opa, w_px, h_px, ts, offs, fids, pair_count=pc)
    )()
    np.testing.assert_allclose(runs[0][0], np.asarray(rp), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(runs[0][1], np.asarray(ap), rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.cute
def test_cute_3dgs_lpt_tile_order_matches_raster_order(monkeypatch: pytest.MonkeyPatch):
    """The longest-first tile order only changes which block renders a tile.

    The forward is bit-identical to raster order and the gradients agree up to the order of
    the atomic adds.
    """
    import splatax._src.cute.rasterize as r3d
    from splatax._src.ops.intersection import encode_tile_offsets, intersect_tiles

    rng = np.random.default_rng(760)
    m_cnt, w_px, h_px, ts = 3000, 320, 256, 16
    tw, th = w_px // ts, h_px // ts
    # Half of the Gaussians crowd one corner, so the tiles differ a lot in depth.
    m2d_np = rng.uniform([0.0, 0.0], [w_px, h_px], size=(m_cnt, 2))
    m2d_np[: m_cnt // 2] = rng.uniform([0.0, 0.0], [64.0, 64.0], size=(m_cnt // 2, 2))
    m2d = jnp.asarray(m2d_np[None], dtype=jnp.float32)
    rad = jnp.full((1, m_cnt, 2), 24, dtype=jnp.int32)
    dep = jnp.asarray(rng.uniform(1.0, 10.0, size=(1, m_cnt)), dtype=jnp.float32)
    con = jnp.asarray(
        np.broadcast_to(np.array([0.01, 0.002, 0.012], dtype=np.float32), (1, m_cnt, 3))
    )
    col = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, m_cnt, 3)), dtype=jnp.float32)
    opa = jnp.asarray(rng.uniform(0.02, 0.2, size=(1, m_cnt)), dtype=jnp.float32)
    _, isect_ids, fids, pc = intersect_tiles(
        m2d, rad, dep, tile_size=ts, tile_width=tw, tile_height=th, _return_pair_count=True
    )
    offs = encode_tile_offsets(isect_ids, 1, tw, th, _pair_count=pc)
    assert int(np.asarray(pc).item()) >= 64 * tw * th
    assert r3d._should_use_lpt(ts, tw * th, int(fids.shape[0]))
    w_rgb = jnp.asarray(rng.normal(size=(1, h_px, w_px, 3)), dtype=jnp.float32)

    # The order sorts the tiles by half-octave bucket of their pair count, longest first, and
    # keeps raster order within a bucket.
    offs_1d = offs.reshape(-1).astype(jnp.int32)
    order = np.asarray(
        r3d._lpt_tile_order(offs_1d, pc.reshape(1).astype(jnp.int32), int(fids.shape[0]), True)
    )
    lens = np.diff(np.append(np.asarray(offs_1d), int(np.asarray(pc).item())))
    safe = np.maximum(lens, 2)
    msb = np.floor(np.log2(safe)).astype(np.int64)
    bucket = 30 - np.minimum(30, 2 * msb + ((safe >> (msb - 1)) & 1) - 2)
    bucket = np.where(lens <= 2, 30, bucket)
    bucket = np.where(lens <= 0, 31, bucket)
    np.testing.assert_array_equal(order, np.argsort(bucket, kind="stable"))
    assert len(np.unique(bucket)) > 4

    def run() -> tuple[list[np.ndarray], list[np.ndarray]]:
        def loss(m, c, cl, o):
            rgb, alpha = r3d.rasterize_3dgs_cute(
                m, c, cl, o, w_px, h_px, ts, offs, fids, pair_count=pc
            )
            return jnp.sum(rgb * w_rgb) + jnp.sum(alpha), (rgb, alpha)

        (_, outs), grads = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True))(
            m2d, con, col, opa
        )
        return [np.asarray(x) for x in outs], [np.asarray(g) for g in grads]

    outs_lpt, grads_lpt = run()
    # The cached calls hold the LPT decision, so drop them around the raster-order run.
    monkeypatch.setattr(r3d, "_should_use_lpt", lambda *_: False)
    r3d._get_rast3d_fwd_call.cache_clear()
    r3d._get_rast3d_bwd_call.cache_clear()
    outs_ref, grads_ref = run()
    r3d._get_rast3d_fwd_call.cache_clear()
    r3d._get_rast3d_bwd_call.cache_clear()

    for got, ref in zip(outs_lpt, outs_ref, strict=True):
        assert np.array_equal(got, ref)
    for got, ref in zip(grads_lpt, grads_ref, strict=True):
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-6 * float(np.abs(ref).max()))


@pytest.mark.gpu
@pytest.mark.cute
def test_cute_3dgs_radii_gated_pack_and_zero_fill():
    """With radii, the CuTe AoS pack skips culled rows and the backward zeroes the wide
    gradients only on 32-row groups with a visible row.

    Culled rows (radii 0, no tiles) hold NaN inputs. The forward is bit-identical to the ungated
    path, the visible rows' gradients agree up to atomic order, and the opacity gradient of a
    culled row is zero (it is always zeroed).
    """
    from splatax._src.cute.rasterize import rasterize_3dgs_cute
    from splatax._src.ops.intersection import encode_tile_offsets, intersect_tiles

    rng = np.random.default_rng(780)
    m_cnt, w_px, h_px, ts = 3000, 320, 256, 16
    tw, th = w_px // ts, h_px // ts
    culled = rng.random(m_cnt) < 1.0 / 3.0
    culled[64:96] = True  # one whole 32-row group without a visible row
    m2d_np = rng.uniform([0.0, 0.0], [w_px, h_px], size=(m_cnt, 2))
    con_np = np.broadcast_to(np.array([0.01, 0.002, 0.012]), (m_cnt, 3)).copy()
    col_np = rng.uniform(0.0, 1.0, size=(m_cnt, 3))
    opa_np = rng.uniform(0.02, 0.2, size=m_cnt)
    for arr in (m2d_np, con_np, col_np):
        arr[culled] = np.nan
    opa_np[culled] = np.nan
    rad = jnp.asarray(np.where(culled, 0, 24)[None, :, None].repeat(2, -1), dtype=jnp.int32)
    m2d = jnp.asarray(m2d_np[None], dtype=jnp.float32)
    con = jnp.asarray(con_np[None], dtype=jnp.float32)
    col = jnp.asarray(col_np[None], dtype=jnp.float32)
    opa = jnp.asarray(opa_np[None], dtype=jnp.float32)
    dep = jnp.asarray(rng.uniform(1.0, 10.0, size=(1, m_cnt)), dtype=jnp.float32)
    _, isect_ids, fids, pc = intersect_tiles(
        m2d, rad, dep, tile_size=ts, tile_width=tw, tile_height=th, _return_pair_count=True
    )
    offs = encode_tile_offsets(isect_ids, 1, tw, th, _pair_count=pc)
    w_rgb = jnp.asarray(rng.normal(size=(1, h_px, w_px, 3)), dtype=jnp.float32)

    def run(gated: bool) -> tuple[list[np.ndarray], list[np.ndarray]]:
        def loss(m, c, cl, o):
            rgb, alpha = rasterize_3dgs_cute(
                m,
                c,
                cl,
                o,
                w_px,
                h_px,
                ts,
                offs,
                fids,
                pair_count=pc,
                radii=rad if gated else None,
                skip_invisible_zero=gated,
            )
            return jnp.sum(rgb * w_rgb) + jnp.sum(alpha), (rgb, alpha)

        (_, outs), grads = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True))(
            m2d, con, col, opa
        )
        return [np.asarray(x) for x in outs], [np.asarray(g)[0] for g in grads]

    outs_gated, grads_gated = run(True)
    outs_ref, grads_ref = run(False)
    assert np.isfinite(outs_ref[0]).all() and float(outs_ref[1].max()) > 0.5
    for got, ref in zip(outs_gated, outs_ref, strict=True):
        assert np.array_equal(got, ref)
    for got, ref in zip(grads_gated, grads_ref, strict=True):
        np.testing.assert_allclose(
            got[~culled], ref[~culled], rtol=1e-4, atol=1e-6 * float(np.abs(ref[~culled]).max())
        )
    assert np.all(grads_gated[3][culled] == 0.0)


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.parametrize("cap", [None, 3])
def test_cute_3dgs_splitk_backward_matches_unsplit(
    cap: int | None, monkeypatch: pytest.MonkeyPatch
):
    """The Split-K backward of the CuTe 3DGS rasterizer matches the single-block backward.

    Deep tiles store checkpoints every 128 entries, and the backward runs the entries before
    each checkpoint in its own block. With a background and an alpha cotangent, the forward is
    bit-identical and the gradients agree up to the order of the atomic adds, also when only
    ``cap`` checkpoint slots exist (the remaining deep tiles run unsplit).
    """
    import splatax._src.cute.rasterize as r3d
    from splatax._src.ops.intersection import encode_tile_offsets, intersect_tiles

    rng = np.random.default_rng(790)
    m_cnt, w_px, h_px, ts = 3000, 320, 256, 16
    tw, th = w_px // ts, h_px // ts
    m2d_np = rng.uniform([0.0, 0.0], [w_px, h_px], size=(m_cnt, 2))
    # Half of the Gaussians crowd one corner, so its tiles list over a thousand entries.
    m2d_np[: m_cnt // 2] = rng.uniform([0.0, 0.0], [64.0, 64.0], size=(m_cnt // 2, 2))
    m2d = jnp.asarray(m2d_np[None], dtype=jnp.float32)
    rad = jnp.full((1, m_cnt, 2), 24, dtype=jnp.int32)
    dep = jnp.asarray(rng.uniform(1.0, 10.0, size=(1, m_cnt)), dtype=jnp.float32)
    con = jnp.asarray(
        np.broadcast_to(np.array([0.01, 0.002, 0.012], dtype=np.float32), (1, m_cnt, 3))
    )
    col = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, m_cnt, 3)), dtype=jnp.float32)
    # Low opacities keep the transmittance above the cutoff deep into the lists.
    opa = jnp.asarray(rng.uniform(0.005, 0.05, size=(1, m_cnt)), dtype=jnp.float32)
    bg = jnp.asarray([[0.2, 0.5, 0.7]], dtype=jnp.float32)
    _, isect_ids, fids, pc = intersect_tiles(
        m2d, rad, dep, tile_size=ts, tile_width=tw, tile_height=th, _return_pair_count=True
    )
    offs = encode_tile_offsets(isect_ids, 1, tw, th, _pair_count=pc)
    lens = np.diff(np.append(np.asarray(offs).reshape(-1), int(np.asarray(pc).item())))
    assert lens.max() > 8 * r3d._BWD_SPLIT_STRIDE
    assert r3d._bwd_split_ckpts(ts, 3, True, int(fids.shape[0])) > 0
    w_rgb = jnp.asarray(rng.normal(size=(1, h_px, w_px, 3)), dtype=jnp.float32)
    w_alp = jnp.asarray(rng.normal(size=(1, h_px, w_px, 1)), dtype=jnp.float32)

    def run() -> tuple[list[np.ndarray], list[np.ndarray]]:
        def loss(m, c, cl, o, b):
            rgb, alpha = r3d.rasterize_3dgs_cute(
                m, c, cl, o, w_px, h_px, ts, offs, fids, backgrounds=b, pair_count=pc
            )
            return jnp.sum(rgb * w_rgb) + jnp.sum(alpha * w_alp), (rgb, alpha)

        (_, outs), grads = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(
            m2d, con, col, opa, bg
        )
        return [np.asarray(x) for x in outs], [np.asarray(g) for g in grads]

    def use_split(n_slots) -> None:
        # The cached calls hold the Split-K decision.
        monkeypatch.setattr(r3d, "_bwd_split_ckpts", n_slots)
        r3d._get_rast3d_fwd_call.cache_clear()
        r3d._get_rast3d_bwd_call.cache_clear()

    gate = r3d._bwd_split_ckpts
    if cap is not None:
        use_split(lambda *a: min(gate(*a), cap))
    outs_split, grads_split = run()
    use_split(lambda *_: 0)
    outs_ref, grads_ref = run()
    use_split(gate)

    for got, ref in zip(outs_split, outs_ref, strict=True):
        assert np.array_equal(got, ref)
    for got, ref in zip(grads_split, grads_ref, strict=True):
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5 * float(np.abs(ref).max()))


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("n,opacity", [(20, 0.5), (5000, 0.006)])
@pytest.mark.parametrize("limit", [None, 1e-3, 0.3])
def test_a_pixel_stops_at_the_smallest_transmittance(n, opacity, limit):
    """All pixels see the same Gaussians. Other kernels combine the parts of the longer lists."""
    size, m2d = 128, jnp.full((1, n, 2), 64.0)
    offsets = jnp.arange(64, dtype=jnp.int32).reshape(1, 8, 8) * n
    ids = jnp.tile(jnp.arange(n, dtype=jnp.int32), 64)
    colors = jnp.broadcast_to(jnp.array([1.0, 0.5, 0.0]), (1, n, 3))
    options = {} if limit is None else {"_min_transmittance": limit}

    def alpha_and_color(opacities):
        with _backend_env("pallas"):
            return ops.rasterize_3dgs(
                m2d,
                jnp.zeros((1, n, 3)),
                colors,
                opacities,
                size,
                size,
                16,
                offsets,
                ids,
                **options,
            )

    rest = (1.0 - opacity) ** np.arange(1.0, n + 1)
    num = np.argmax(rest <= (limit or 1e-4))  # The next one would exceed the limit.
    assert 0 < num < n and (n < 3584 or num > 100)
    opacities = jnp.full((1, n), opacity)
    image, alpha = alpha_and_color(opacities)
    np.testing.assert_allclose(alpha, 1.0 - rest[num - 1], rtol=1e-4)
    np.testing.assert_allclose(image, alpha * colors[0, 0], rtol=1e-4)
    grads = jax.grad(lambda x: jnp.sum(alpha_and_color(x)[0]))(opacities)[0]
    assert np.all(grads[:num] > 0.0) and np.all(grads[num:] == 0.0)


@pytest.mark.gpu
@pytest.mark.cute
def test_cute_2dgs_lpt_tile_order_matches_raster_order(monkeypatch: pytest.MonkeyPatch):
    """The fused 2DGS kernels in longest-first tile order match raster order.

    The forward outputs are bit-identical and the gradients agree up to the order of the atomic
    adds.
    """
    import splatax._src.cute.rasterize_2dgs as r2d
    from splatax._src.ops.intersection import encode_tile_offsets, intersect_tiles
    from splatax._src.pure_jax.rasterize_2dgs import _fully_fused_projection_2dgs

    rng = np.random.default_rng(770)
    n, w_px, h_px, ts = 4000, 320, 256, 16
    tw, th = w_px // ts, h_px // ts
    means = rng.uniform([-1.6, -1.3, 2.5], [1.6, 1.3, 5.0], size=(n, 3))
    # Half of the surfels crowd one corner, so the tiles differ a lot in depth.
    means[: n // 2, :2] = rng.uniform([-1.6, -1.3], [-0.8, -0.6], size=(n // 2, 2))
    quats = rng.normal(size=(n, 4))
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    scales = rng.uniform(0.02, 0.08, size=(n, 3))
    vm = jnp.eye(4, dtype=jnp.float32)[None]
    focal = 300.0
    K = jnp.asarray(
        [[[focal, 0.0, w_px / 2], [0.0, focal, h_px / 2], [0.0, 0.0, 1.0]]], dtype=jnp.float32
    )
    radii, m2d, depths, rt, normals = _fully_fused_projection_2dgs(
        jnp.asarray(means, dtype=jnp.float32),
        jnp.asarray(quats, dtype=jnp.float32),
        jnp.asarray(scales, dtype=jnp.float32),
        vm,
        K,
        w_px,
        h_px,
    )
    _, isect_ids, fids, pc = intersect_tiles(
        m2d, radii, depths, tile_size=ts, tile_width=tw, tile_height=th, _return_pair_count=True
    )
    offs = encode_tile_offsets(isect_ids, 1, tw, th, _pair_count=pc)
    assert int(np.asarray(pc).item()) >= 64 * tw * th
    assert r2d._should_use_lpt(ts, tw * th, int(fids.shape[0]))
    col = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, n, 3)), dtype=jnp.float32)
    opa = jnp.asarray(rng.uniform(0.05, 0.6, size=(1, n)), dtype=jnp.float32)
    den = jnp.zeros_like(m2d)
    weights = [
        jnp.asarray(rng.normal(size=(1, h_px, w_px, d)), dtype=jnp.float32) for d in (3, 1, 3, 1)
    ]

    def run() -> tuple[list[np.ndarray], list[np.ndarray]]:
        def loss(m, r, c, o, nr):
            outs = r2d.rasterize_2dgs_cute(
                m, r, c, o, nr, den, w_px, h_px, ts, offs, fids, distloss=True, pair_count=pc
            )
            return sum(jnp.sum(x * w) for x, w in zip(outs[:4], weights, strict=True)), outs

        (_, outs), grads = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2, 3, 4), has_aux=True))(
            m2d, rt, col, opa, normals
        )
        return [np.asarray(x) for x in outs], [np.asarray(g) for g in grads]

    order_calls = []
    lpt_tile_order = r2d._lpt_tile_order

    def counted_tile_order(*args):
        order_calls.append(args)
        return lpt_tile_order(*args)

    monkeypatch.setattr(r2d, "_lpt_tile_order", counted_tile_order)
    outs_lpt, grads_lpt = run()
    assert len(order_calls) == 1
    # The cached calls hold the LPT decision, so drop them around the raster-order run.
    monkeypatch.setattr(r2d, "_should_use_lpt", lambda *_: False)
    r2d._get_rast2d_fwd_call.cache_clear()
    r2d._get_rast2d_bwd_call.cache_clear()
    outs_ref, grads_ref = run()
    assert len(order_calls) == 1  # The second run used raster order.
    r2d._get_rast2d_fwd_call.cache_clear()
    r2d._get_rast2d_bwd_call.cache_clear()

    for got, ref in zip(outs_lpt, outs_ref, strict=True):
        assert np.array_equal(got, ref)
    for got, ref in zip(grads_lpt, grads_ref, strict=True):
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-6 * float(np.abs(ref).max()))


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("backend", "ts"),
    [
        pytest.param("cute", 16, marks=pytest.mark.cute),
        pytest.param("pallas", 16, marks=pytest.mark.pallas),
        pytest.param("pallas", 8, marks=pytest.mark.pallas),
    ],
)
@pytest.mark.parametrize("seed", [730, 731])
def test_3dgs_aos_forward_culling_is_exact(
    seed: int, backend: str, ts: int, monkeypatch: pytest.MonkeyPatch
):
    """The AoS forward, which skips Gaussians per warp, is bit-identical to the SoA forward.

    Compare Pallas against an unculled pass as well. Its 16x16 AoS path packs a sigma
    limit and tests individual 4x4 regions. The 8x8 path packs bounding box extents.
    """
    if backend == "cute":
        from splatax._src.cute.rasterize import _should_use_aos, rasterize_3dgs_cute

        rasterize = rasterize_3dgs_cute

        def uses_aos(m_rows: int, n_pairs: int) -> bool:
            return _should_use_aos(3, m_rows, n_pairs, False)

    else:
        from splatax._src.pallas._rasterize_3dgs_aux import _should_use_aos_3dgs
        from splatax._src.pallas.rasterize import rasterize_3dgs_pallas

        rasterize = rasterize_3dgs_pallas

        def uses_aos(m_rows: int, n_pairs: int) -> bool:
            return _should_use_aos_3dgs(ts, 3, m_rows, n_pairs, False)

    rng = np.random.default_rng(seed)
    m_cnt, w_px, h_px = 3000, 96, 64
    tw, th = w_px // ts, h_px // ts
    # Sizes from a twentieth of a pixel to the whole image, needles, opacities around the alpha
    # threshold, means on pixel centres and pixel borders, and a few broken conics.
    means = rng.uniform(-8.0, [w_px + 8.0, h_px + 8.0], size=(m_cnt, 2))
    snap = rng.random(m_cnt) < 0.3
    means[snap] = np.round(means[snap] * 2.0) / 2.0
    major = np.exp(rng.uniform(np.log(0.05), np.log(60.0), size=m_cnt))
    minor = np.maximum(major / np.exp(rng.uniform(0.0, np.log(1e3), size=m_cnt)), 1e-3)
    ang = rng.uniform(0.0, np.pi, size=m_cnt)
    c, s = np.cos(ang), np.sin(ang)
    cxx = c * c * major**2 + s * s * minor**2
    cxy = c * s * (major**2 - minor**2)
    cyy = s * s * major**2 + c * c * minor**2
    det = cxx * cyy - cxy * cxy
    conics = np.stack([cyy / det, -cxy / det, cxx / det], axis=-1)
    conics[:8] = [
        [np.nan, 0.0, 1.0],
        [np.inf, 0.0, 1.0],
        [-1.0, 0.0, -1.0],
        [0.0, 0.0, 0.0],
        [1.0, 2.0, 1.0],
        [1e30, 0.0, 1e30],
        [1.0, 0.0, -1.0],
        [1e-12, 0.0, 1.0],
    ]
    opac = np.where(
        rng.random(m_cnt) < 0.5,
        rng.uniform(0.8, 3.0, size=m_cnt) / 255.0,
        rng.uniform(0.004, 0.3, size=m_cnt),
    )
    colors = rng.uniform(0.0, 1.0, size=(m_cnt, 3))

    # Every tile lists, in index order, all Gaussians within four standard deviations of it.
    reach = 4.0 * major + 2.0
    reach[:8] = np.inf
    lists = [
        np.flatnonzero(
            (means[:, 0] + reach > tx * ts)
            & (means[:, 0] - reach < (tx + 1) * ts)
            & (means[:, 1] + reach > ty * ts)
            & (means[:, 1] - reach < (ty + 1) * ts)
        )
        for ty in range(th)
        for tx in range(tw)
    ]
    sizes = np.asarray([len(ids) for ids in lists])
    offs = jnp.asarray((np.cumsum(sizes) - sizes).reshape(1, th, tw), dtype=jnp.int32)
    fids = jnp.asarray(np.concatenate(lists), dtype=jnp.int32)
    n_isects = int(fids.shape[0])

    def render(m_rows: int) -> tuple[np.ndarray, np.ndarray]:
        """Rasterize with the Gaussian arrays padded to ``m_rows`` rows that no tile lists."""

        def pad(arr: np.ndarray) -> jax.Array:
            out = np.zeros((1, m_rows, *arr.shape[1:]), dtype=np.float32)
            out[0, :m_cnt] = arr
            return jnp.asarray(out)

        rgb, alpha = jax.jit(
            lambda: rasterize(
                pad(means), pad(conics), pad(colors), pad(opac), w_px, h_px, ts, offs, fids
            )
        )()
        return np.asarray(rgb), np.asarray(alpha)

    # The forward pass takes the AoS kernel when the pairs are at least twice the Gaussians.
    assert uses_aos(m_cnt, n_isects)
    assert not uses_aos(n_isects, n_isects)
    rgb_aos, alpha_aos = render(m_cnt)
    rgb_soa, alpha_soa = render(n_isects)
    assert float(alpha_aos.min()) > 0.5
    assert np.array_equal(rgb_aos, rgb_soa)
    assert np.array_equal(alpha_aos, alpha_soa)

    if backend == "pallas":
        from splatax._src.pallas import _rasterize_3dgs_aux

        # Force the conservative fallback for every conic. This also catches
        # false negatives shared by the packed and unpacked paths.
        monkeypatch.setattr(_rasterize_3dgs_aux, "_CULL_Q_MAX", 0.0)
        rgb_all, alpha_all = render(m_cnt)
        np.testing.assert_array_equal(rgb_aos, rgb_all)
        np.testing.assert_array_equal(alpha_aos, alpha_all)


def _bits_of_rows(rows: np.ndarray, emit) -> np.ndarray:
    """The ``int32`` that ``emit`` computes from the numbers of each row, in one thread per row."""
    from jaxlib.mlir import ir
    from jaxlib.mlir.dialects import arith, gpu as gpu_d, memref as memref_d

    from splatax._src.pallas._mgpu import mgpu_call
    from splatax._src.pallas._mgpu_mem import _REF_RO, _REF_WO, inline_mgpu

    n, size = rows.shape

    def kernel(*refs):
        @inline_mgpu(arg_types=(_REF_RO, _REF_WO), return_type=())
        def run(ctx, rows, out):
            del ctx
            index = ir.IndexType.get()
            block, lane = gpu_d.block_id(gpu_d.Dimension.x), gpu_d.thread_id(gpu_d.Dimension.x)
            at = arith.addi(arith.muli(block, arith.constant(index, 32)), lane)
            first = arith.muli(at, arith.constant(index, size))
            numbers = [
                memref_d.load(rows, [arith.addi(first, arith.constant(index, k))])
                for k in range(size)
            ]
            memref_d.store(emit(*numbers), out, [at])

        run(*refs)

    call = mgpu_call(kernel, out_shape=jax.ShapeDtypeStruct((n,), jnp.int32), grid=(n // 32,))
    return np.asarray(call(jnp.asarray(rows.ravel(), jnp.float32)))


@pytest.mark.gpu
@pytest.mark.pallas
def test_3dgs_blocks_of_tile():
    """The blocks of 4 x 4 pixels for a Gaussian have all pixels that see it, and few others."""
    from jaxlib.mlir.dialects import arith

    from splatax._src.pallas import _rasterize_3dgs_aux as aux
    from splatax._src.pallas._isect_accutile import _mlir_row_conic
    from splatax._src.pallas._mlir_flow import _float

    def blocks(mx, my, *numbers):
        *conic, opacity = numbers
        limit = arith.mulf(aux._mlir_cull_limit(*conic, opacity), _float(aux._NEG_LOG2E))
        return aux._mlir_blocks_of_tile((mx, my), _mlir_row_conic(conic), limit)

    rng = np.random.default_rng(0)
    n = 32 * 1024
    # From a twentieth of a pixel to several tiles, up to a thousand times longer than wide
    means = rng.uniform(-40.0, 56.0, (n, 2))
    snap = rng.random(n) < 0.3  # to centers and borders of pixels
    means[snap] = np.round(2.0 * means[snap]) / 2.0
    major = np.exp(rng.uniform(np.log(0.05), np.log(60.0), n))
    minor = np.maximum(major * np.exp(-rng.uniform(0.0, 7.0, n)), 1e-3)
    angle = np.where(rng.random(n) < 0.1, np.pi / 2 * rng.integers(0, 4, n), rng.uniform(0, 7, n))
    c, s = np.cos(angle), np.sin(angle)
    a, b = major**-2.0, minor**-2.0
    conics = np.stack([c * c * a + s * s * b, c * s * (a - b), s * s * a + c * c * b], axis=-1)
    opacities = np.where(rng.random(n) < 0.5, rng.uniform(0.8, 3.0, n) / 255, rng.random(n))
    gaussians = np.concatenate([means, conics, opacities[:, None]], axis=-1).astype(np.float32)
    found = (_bits_of_rows(gaussians, blocks)[:, None] >> np.arange(16)) & 1

    mx, my, a, b, c, opacity = gaussians.astype(float).T[..., None, None]
    dx, dy = mx - (np.arange(16) + 0.5), my - (np.arange(16)[:, None] + 0.5)
    alpha = opacity * np.exp(-0.5 * (a * dx * dx + 2 * b * dx * dy + c * dy * dy))
    is_seen = (alpha > (1 - 1e-6) / 255).reshape(n, 4, 4, 4, 4).any(axis=(2, 4)).reshape(n, 16)
    assert is_seen.sum() > 10_000
    assert not np.any(is_seen & (found == 0))
    # The rounding of very thin ones is not known, so they get all blocks.
    a, b, c = conics.T
    is_safe = a * c < 9e3 * (a * c - b * b)
    assert found[is_safe].sum() < 1.05 * is_seen[is_safe].sum()
    is_wide = is_safe & (minor > 1.0)
    assert found[is_wide].sum() < 1.01 * is_seen[is_wide].sum()


def _surfels(rng: np.random.Generator, pixels: np.ndarray, depth: np.ndarray, focal: float):
    """Ray transforms of surfels with centers at pixels, a third of them seen almost edge-on.

    One standard deviation is a tenth of a pixel to 60 pixels long.
    """
    n = len(depth)

    def unit(v: np.ndarray) -> np.ndarray:
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    view = np.concatenate([pixels / focal, np.ones((n, 1))], axis=1)
    normal, tilt = unit(rng.normal(size=(n, 3))), rng.uniform(0.0, 0.03, n)[:, None]
    in_plane = unit(np.cross(view, rng.normal(size=(n, 3))))
    edge_on = np.cos(tilt) * in_plane + np.sin(tilt) * unit(view)
    normal = np.where(rng.random((n, 1)) < 1 / 3, edge_on, normal)
    u = unit(np.cross(normal, rng.normal(size=(n, 3))))
    axes = np.stack([u, np.cross(normal, u)], axis=-1)
    sizes = np.exp(rng.uniform(np.log(0.1), np.log(60.0), (n, 1, 2))) * depth[:, None, None] / focal
    transform = np.concatenate([axes * sizes, (view * depth[:, None])[..., None]], axis=-1)
    transform[:, :2] *= focal
    return transform


@pytest.mark.gpu
@pytest.mark.pallas
def test_2dgs_blocks_of_tile():
    """The blocks of 4 x 4 pixels for a surfel have all pixels that see it, and few others."""
    from splatax._src.pallas import _rasterize_2dgs_aux as aux
    from splatax._src.pallas._mlir_flow import _float

    size, corner = 2048, np.array([1264.0, 880.0])

    def blocks(*numbers):
        *transform, mx, my, opacity = numbers
        *cofactors, mx, my = aux._mlir_compute_cofactors(
            *transform, mx, my, width=size, height=size
        )
        return aux._mlir_blocks_of_surfel(
            transform, (mx, my), opacity, [_float(x) for x in corner], lambda: cofactors
        )

    rng = np.random.default_rng(0)
    n = 32 * 1024
    is_close = np.arange(n) % 8 == 0  # so close that parts of them are behind the camera
    pixels = corner + rng.uniform(-40.0, 56.0, (n, 2))
    pixels[is_close] = rng.uniform(-3000.0, 6000.0, (is_close.sum(), 2))
    transform = _surfels(rng, pixels, rng.uniform(0.5, 9.0, n), focal=1500.0)
    transform[is_close, :, :2] *= rng.uniform(10.0, 1000.0, (is_close.sum(), 1, 1))
    opacities = np.where(rng.random(n) < 0.5, rng.uniform(1.0, 3.0, n) / 255, rng.random(n))
    transform = transform.astype(np.float32)
    means = transform[:, :2, 2] / transform[:, 2:, 2]
    rows = np.concatenate([transform.reshape(n, 9), means, opacities[:, None]], axis=1)
    found = (_bits_of_rows(rows, blocks)[:, None] >> np.arange(16)) & 1

    # The intersection of each ray with the surfel, in units of its standard deviations
    m0, m1, m2 = np.moveaxis(transform.astype(float), 0, -1)[..., None, None]
    x = corner[0] + np.arange(16) + 0.5
    y = corner[1] + np.arange(16)[:, None] + 0.5
    (a0, a1, a2), (b0, b1, b2) = x * m2 - m0, y * m2 - m1
    u, v, w = a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0
    r2 = (u * u + v * v) / (w * w)
    r2_filter = 2.0 * ((means[:, :1, None] - x) ** 2 + (means[:, 1:, None] - y) ** 2)
    alpha = np.float32(opacities)[:, None, None] * np.exp(-0.5 * np.minimum(r2, r2_filter))
    is_seen = (alpha > (1 - 1e-6) / 255).reshape(n, 4, 4, 4, 4).any(axis=(2, 4)).reshape(n, 16)
    assert is_seen[is_close].any(axis=1).sum() > 100 and is_seen[~is_close].sum() > 10_000
    assert not np.any(is_seen & (found == 0))
    assert found[~is_close].sum() < 1.1 * is_seen[~is_close].sum()
    unseen = ~is_seen[is_close].any(axis=1)
    assert np.mean(found[is_close][unseen].any(axis=1)) < 0.05


@pytest.mark.gpu
@pytest.mark.pallas
def test_2dgs_long_lists(monkeypatch: pytest.MonkeyPatch):
    """The forward kernel goes through long lists in segments, and saves the groups of each pair."""
    from splatax._src.pallas import _rasterize_2dgs_generic as generic, _tile_blocks
    from splatax._src.pallas.rasterize_2dgs import rasterize_2dgs_pallas

    n, tiles = 3000, 16
    size = 16 * tiles
    rng = np.random.default_rng(0)
    transform = _surfels(rng, rng.uniform(70, 110, (n, 2)), rng.uniform(1, 4, n), focal=300.0)
    arrays = [
        jnp.asarray(x, jnp.float32)[None]
        for x in (
            transform[:, :2, 2] / transform[:, 2:, 2],
            transform,
            rng.random((n, 4)),
            rng.uniform(0.004, 0.14, n),
            rng.normal(size=(n, 3)),
        )
    ]
    # Two tiles have long lists, and the pixels in the middle become opaque.
    lists = [np.sort(rng.choice(n, 100, replace=False)) for _ in range(tiles * tiles)]
    lists[5 * tiles + 5], lists[5 * tiles + 6] = np.arange(n), np.arange(2000)
    offsets = np.cumsum([0, *map(len, lists)])[:-1].reshape(1, tiles, tiles)
    weights = [jnp.asarray(rng.normal(size=(1, size, size, k)), jnp.float32) for k in (4, 1, 3, 1)]

    def run():
        def loss(arrays):
            images = rasterize_2dgs_pallas(
                *arrays,
                jnp.zeros((1, n, 2)),
                size,
                size,
                16,
                jnp.asarray(offsets, jnp.int32),
                jnp.asarray(np.concatenate(lists), jnp.int32),
                distloss=True,
                skip_median=True,
            )[:4]
            return sum(jnp.sum(w * x) for w, x in zip(weights, images, strict=True)), images

        return jax.jit(jax.grad(loss, has_aux=True))(arrays)

    join, joined = generic._combine_fwd_split_2dgs, []
    monkeypatch.setattr(
        generic, "_combine_fwd_split_2dgs", lambda *a, **k: joined.append(1) or join(*a, **k)
    )
    grads, images = run()
    is_opaque = images[1][0, 80:96, 80:112] > 1 - 2e-4
    assert joined and 0.1 < jnp.mean(is_opaque) < 0.9
    with monkeypatch.context() as patch:
        # More surfels need all bits of a pair, and the groups go to an array of their own.
        patch.setattr(_tile_blocks, "_INDEX_BITS", 0)
        other, same = run()
        for x, y in zip(same, images, strict=True):
            np.testing.assert_array_equal(x, y)
        for x, y in zip(other, grads, strict=True):
            np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-5 * float(jnp.abs(y).max()))
    joined.clear()
    monkeypatch.setattr(generic, "_FWD_SPLIT_MIN_LEN_2DGS", 1 << 28)
    other, same = run()
    assert not joined
    # Pixels end when less than 1e-4 of the light is left, which can be in another place.
    for x, y in zip(same, images, strict=True):
        np.testing.assert_allclose(x, y, atol=1e-4)
    for x, y in zip(other, grads, strict=True):
        assert float(jnp.linalg.norm(x - y)) < 1e-3 * float(jnp.linalg.norm(y))


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("bits", [24, 0], ids=["in_pairs", "in_array"])
def test_2dgs_pairs_without_a_surfel(monkeypatch: pytest.MonkeyPatch, bits: int):
    """The list of the last tile can end with -1 if nobody counts the pairs."""
    from splatax._src.pallas import _tile_blocks
    from splatax._src.pallas.rasterize_2dgs import rasterize_2dgs_pallas

    monkeypatch.setattr(_tile_blocks, "_INDEX_BITS", bits)
    rng = np.random.default_rng(0)
    n, size = 100, 48
    transform = _surfels(rng, rng.uniform(0, size, (n, 2)), rng.uniform(1, 4, n), focal=300.0)
    arrays = [
        jnp.asarray(x, jnp.float32)[None]
        for x in (
            transform[:, :2, 2] / transform[:, 2:, 2],
            transform,
            rng.random((n, 3)),
            rng.uniform(0.01, 0.2, n),
            rng.normal(size=(n, 3)),
        )
    ]
    offsets = jnp.arange(9, dtype=jnp.int32).reshape(1, 3, 3) * n
    ids = np.tile(np.arange(n, dtype=np.int32), 9)

    def run(ids):
        def loss(arrays):
            carrier = jnp.zeros((1, n, 2))
            images = rasterize_2dgs_pallas(
                *arrays, carrier, size, size, 16, offsets, jnp.asarray(ids), distloss=True
            )
            return sum(jnp.sum(x**2) for x in images[:4])

        return jax.jit(jax.grad(loss))(arrays)

    for x, y in zip(run(np.pad(ids, (0, 700), constant_values=-1)), run(ids), strict=True):
        assert float(jnp.abs(y).max()) > 0
        np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-5 * float(jnp.abs(y).max()))


@pytest.mark.gpu
@pytest.mark.pallas
def test_2dgs_tile_lists_next_to_the_camera():
    """Surfels that reach behind the camera are only in tiles if a pixel sees them.

    As in the test above, all of this is about the tiles in the box of ``radii``.
    """
    rng = np.random.default_rng(0)
    n, width, height, focal, ts = 4000, 1024, 512, 700.0, 16
    quats = rng.normal(size=(n, 4)).astype(np.float32)
    axes = Rotation.from_quat(quats, scalar_first=True).as_matrix()
    depth = rng.uniform(0.25, 2.0, n)[:, None]
    # Most centers are outside of the image.
    pixels = rng.uniform(-3.0, 3.0, (n, 2)) * (width, height)
    means = np.concatenate([pixels / focal, np.ones((n, 1))], axis=1) * depth
    means, scales = (
        means.astype(np.float32),
        (depth * rng.uniform(0.2, 0.9, (n, 3))).astype(np.float32),
    )
    opacities = rng.uniform(0.02, 0.99, n).astype(np.float32)
    k_mat = np.array([[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]])
    with _backend_env("pallas"):
        info = render(
            ActivatedGaussians(
                *(jnp.asarray(a) for a in (means, quats, scales, opacities)),
                jnp.zeros((n, 1, 3)),
                jnp.zeros((n, 0, 3)),
            ),
            Cameras(jnp.eye(4)[None], jnp.asarray(k_mat[None], jnp.float32), width, height),
            RenderConfig(method="2dgs", info=True, near=0.2),
        ).info
    num_pairs = int(info.tiles.num_pairs)
    first = np.append(np.asarray(info.tiles.offsets).reshape(-1), num_pairs)
    is_listed = np.zeros((n, len(first) - 1), bool)
    ids = np.asarray(info.tiles.gaussian_ids)[:num_pairs]
    is_listed[ids, np.repeat(np.arange(len(first) - 1), np.diff(first))] = True

    transforms = k_mat @ np.concatenate(
        [axes[:, :, :2] * scales[:, None, :2], means[:, :, None]], 2
    )
    m2 = transforms[:, 2]
    t = 2 * np.log(opacities * 255)
    is_open = t * (m2[:, 0] ** 2 + m2[:, 1] ** 2) > m2[:, 2] ** 2
    means2d, radii = (np.asarray(a).reshape(n, 2) for a in (info.means2d, info.radii))
    chosen = np.flatnonzero(is_open & np.all(radii > 0, axis=1))
    py, px = np.mgrid[:height, :width] + 0.5
    n_seen, is_extra = 0, []
    for i in chosen[:300]:
        m0, m1, m2 = transforms[i]
        ray = np.cross(px[..., None] * m2 - m0, py[..., None] * m2 - m1)
        r2 = (ray[..., 0] ** 2 + ray[..., 1] ** 2) / ray[..., 2] ** 2
        seen = (r2 < 0.999 * t[i]).reshape(height // ts, ts, width // ts, ts).any(axis=(1, 3))
        for axis in (0, 1):  # rows and columns
            first_pixel = ts * np.arange(seen.shape[axis])
            center, radius = means2d[i, 1 - axis], radii[i, 1 - axis]
            is_in_box = (first_pixel < center + radius) & (first_pixel + ts > center - radius)
            seen &= np.expand_dims(is_in_box, 1 - axis)
        assert not np.any(seen.reshape(-1) & ~is_listed[i])
        n_seen += seen.any()
        if not np.any(r2 < 1.01 * t[i]):
            is_extra.append(is_listed[i].any())
    assert n_seen > 50 and len(is_extra) > 50
    # Rounding errors keep the lists of a few that no pixel sees.
    assert np.mean(is_extra) < 0.05


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_pallas_2dgs_fused_bwd_variants():
    """Fused MLIR 2DGS fwd+bwd matches CuTe across cdim=1..4, distloss, absgrad, and empty bg."""
    from splatax._src.cute.rasterize_2dgs import rasterize_2dgs_cute
    from splatax._src.ops.intersection import encode_tile_offsets, intersect_tiles
    from splatax._src.pallas.rasterize_2dgs import rasterize_2dgs_pallas

    ts = 16
    configs = [
        (1, 37, 53, 250, 1, False, False, False, False, False),
        (2, 48, 64, 300, 3, True, True, True, True, False),
        (1, 50, 70, 300, 4, True, True, False, True, False),
        (2, 32, 48, 40, 3, True, True, False, True, True),
    ]
    for idx, (
        n_imgs,
        h_px,
        w_px,
        m_cnt,
        cdim,
        distloss,
        absgrad,
        has_mask,
        has_bg,
        empty,
    ) in enumerate(configs):
        rng = np.random.default_rng(900 + idx)
        tw, th = (w_px + ts - 1) // ts, (h_px + ts - 1) // ts
        m2_np = np.stack(
            [rng.uniform(0, w_px, (n_imgs, m_cnt)), rng.uniform(0, h_px, (n_imgs, m_cnt))], axis=-1
        ).astype(np.float32)
        m2d = jnp.asarray(m2_np)
        ang = rng.uniform(0.0, 2.0 * np.pi, size=(n_imgs, m_cnt))
        su = rng.uniform(1.0, 4.0, size=(n_imgs, m_cnt))
        sv = rng.uniform(1.0, 4.0, size=(n_imgs, m_cnt))
        ca, sa = np.cos(ang), np.sin(ang)
        rt_np = np.zeros((n_imgs, m_cnt, 3, 3), dtype=np.float32)
        rt_np[..., 0, 0] = ca / su
        rt_np[..., 0, 1] = -sa / sv
        rt_np[..., 0, 2] = m2_np[..., 0]
        rt_np[..., 1, 0] = sa / su
        rt_np[..., 1, 1] = ca / sv
        rt_np[..., 1, 2] = m2_np[..., 1]
        rt_np[..., 2, 0] = rng.uniform(-0.002, 0.002, size=(n_imgs, m_cnt))
        rt_np[..., 2, 1] = rng.uniform(-0.002, 0.002, size=(n_imgs, m_cnt))
        rt_np[..., 2, 2] = 1.0
        rt = jnp.asarray(rt_np)

        col = jnp.asarray(rng.uniform(0.1, 1.0, size=(n_imgs, m_cnt, cdim)), dtype=jnp.float32)
        opa = jnp.asarray(rng.uniform(0.1, 0.9, size=(n_imgs, m_cnt)), dtype=jnp.float32)
        nor = jnp.asarray(rng.normal(size=(n_imgs, m_cnt, 3)), dtype=jnp.float32)
        den = jnp.zeros((n_imgs, m_cnt, 2), dtype=jnp.float32)
        bg = (
            jnp.asarray(rng.uniform(0.0, 1.0, size=(n_imgs, cdim)), dtype=jnp.float32)
            if has_bg
            else None
        )
        mask = None
        if has_mask:
            mk = rng.uniform(size=(n_imgs, th, tw)) > 0.25
            mk[0, 0, 0] = False
            mask = jnp.asarray(mk, dtype=jnp.bool_)
        if empty:
            offs = jnp.zeros((n_imgs, th, tw), dtype=jnp.int32)
            fids = jnp.zeros((0,), dtype=jnp.int32)
            pc = jnp.array([0], dtype=jnp.int32)
        else:
            rad = jnp.full((n_imgs, m_cnt, 2), 6, dtype=jnp.int32)
            dep = jnp.asarray(rng.uniform(0.5, 10.0, size=(n_imgs, m_cnt)), dtype=jnp.float32)
            _, isect_ids, fids, pc_arr = intersect_tiles(
                m2d, rad, dep, ts, tw, th, _return_pair_count=True
            )
            offs = encode_tile_offsets(isect_ids, n_imgs, tw, th, _pair_count=pc_arr)
            pc = pc_arr if idx % 2 == 1 else None
            if pc is None:
                fids = fids[: int(pc_arr[0])]

        v_rgb = jnp.asarray(rng.normal(size=(n_imgs, h_px, w_px, cdim)), dtype=jnp.float32)
        v_alp = jnp.asarray(rng.normal(size=(n_imgs, h_px, w_px, 1)), dtype=jnp.float32)
        v_nor = jnp.asarray(rng.normal(size=(n_imgs, h_px, w_px, 3)), dtype=jnp.float32)
        v_dst = jnp.asarray(rng.normal(size=(n_imgs, h_px, w_px, 1)), dtype=jnp.float32)
        v_med = jnp.zeros((n_imgs, h_px, w_px, 1), dtype=jnp.float32)

        def _fwd_only(fn):
            return fn(
                m2d,
                rt,
                col,
                opa,
                nor,
                den,
                w_px,
                h_px,
                ts,
                offs,
                fids,
                backgrounds=bg,
                masks=mask,
                absgrad=absgrad,
                distloss=distloss,
                pair_count=pc,
            )

        cf0 = jax.jit(lambda: _fwd_only(rasterize_2dgs_cute))()
        j_p0 = jax.jit(lambda: _fwd_only(rasterize_2dgs_pallas))
        pf0, pf0_2 = j_p0(), j_p0()
        for cf_v, pf_v, pf2_v in zip(cf0, pf0, pf0_2, strict=True):
            np.testing.assert_array_equal(np.asarray(pf_v), np.asarray(pf2_v))
            np.testing.assert_allclose(np.asarray(pf_v), np.asarray(cf_v), rtol=1e-4, atol=1e-4)

        def _vjp_run(fn):
            def _c(m2, r, cl, op, nr, dn, bg_i):
                return fn(
                    m2,
                    r,
                    cl,
                    op,
                    nr,
                    dn,
                    w_px,
                    h_px,
                    ts,
                    offs,
                    fids,
                    backgrounds=bg_i,
                    masks=mask,
                    absgrad=absgrad,
                    distloss=distloss,
                    pair_count=pc,
                )

            f_out, vfn = jax.vjp(_c, m2d, rt, col, opa, nor, den, bg)
            return f_out, vfn((v_rgb, v_alp, v_nor, v_dst, v_med))

        cf, cg = jax.jit(lambda: _vjp_run(rasterize_2dgs_cute))()
        pf, pg = jax.jit(lambda: _vjp_run(rasterize_2dgs_pallas))()
        for cf_v, pf_v in zip(cf, pf, strict=True):
            np.testing.assert_allclose(np.asarray(pf_v), np.asarray(cf_v), rtol=1e-4, atol=1e-4)
        if empty and has_bg:
            for p_non_bg in pg[:6]:
                np.testing.assert_array_equal(np.asarray(p_non_bg), 0.0)
            ana_bg = np.asarray(v_rgb.sum(axis=(1, 2)))
            np.testing.assert_allclose(np.asarray(pg[6]), ana_bg, rtol=1e-4, atol=1e-4)
        else:
            for c_g, p_g in zip(cg, pg, strict=True):
                if c_g is None and p_g is None:
                    continue
                np.testing.assert_allclose(np.asarray(p_g), np.asarray(c_g), rtol=5e-4, atol=2e-4)


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("distloss", [False, True])
def test_pallas_2dgs_depth_feature_split_matches_concat(distloss, monkeypatch):
    """depth_feature on the compact path renders and differentiates like the concatenated channel."""
    import splatax._src.pallas.rasterize_2dgs as r2d
    from splatax._src.ops.intersection import encode_tile_offsets, intersect_tiles

    rng = np.random.default_rng(321)
    m_cnt, w_px, h_px, ts = 700, 80, 64, 16
    tw, th = w_px // ts, h_px // ts
    m2_np = np.stack(
        [rng.uniform(0, w_px, (1, m_cnt)), rng.uniform(0, h_px, (1, m_cnt))], axis=-1
    ).astype(np.float32)
    ang = rng.uniform(0.0, 2.0 * np.pi, size=(1, m_cnt))
    su, sv = rng.uniform(1.0, 4.0, size=(2, 1, m_cnt))
    rt_np = np.zeros((1, m_cnt, 3, 3), dtype=np.float32)
    rt_np[..., 0, 0], rt_np[..., 0, 1] = np.cos(ang) / su, -np.sin(ang) / sv
    rt_np[..., 1, 0], rt_np[..., 1, 1] = np.sin(ang) / su, np.cos(ang) / sv
    rt_np[..., 0, 2], rt_np[..., 1, 2], rt_np[..., 2, 2] = m2_np[..., 0], m2_np[..., 1], 1.0
    m2d, rt = jnp.asarray(m2_np), jnp.asarray(rt_np)
    col = jnp.asarray(rng.uniform(0.1, 1.0, size=(1, m_cnt, 3)), dtype=jnp.float32)
    dep = jnp.asarray(rng.uniform(0.5, 10.0, size=(1, m_cnt)), dtype=jnp.float32)
    opa = jnp.asarray(rng.uniform(0.1, 0.9, size=(1, m_cnt)), dtype=jnp.float32)
    nor = jnp.asarray(rng.normal(size=(1, m_cnt, 3)), dtype=jnp.float32)
    den = jnp.zeros((1, m_cnt, 2), dtype=jnp.float32)
    rad = jnp.full((1, m_cnt, 2), 6, dtype=jnp.int32)
    _, isect_ids, fids, pc = intersect_tiles(m2d, rad, dep, ts, tw, th, _return_pair_count=True)
    offs = encode_tile_offsets(isect_ids, 1, tw, th, _pair_count=pc)
    vis = (jnp.arange(m_cnt, dtype=jnp.int32), jnp.array([m_cnt], dtype=jnp.int32))
    cots = tuple(
        jnp.asarray(rng.normal(size=(1, h_px, w_px, c)), dtype=jnp.float32) for c in (4, 1, 3, 1)
    ) + (jnp.zeros((1, h_px, w_px, 1), dtype=jnp.float32),)
    splits = []
    orig_op = r2d._rast2d_pallas_op

    def spy(*a):
        splits.append(a[-3])  # dep_split
        return orig_op(*a)

    monkeypatch.setattr(r2d, "_rast2d_pallas_op", spy)

    def run(m, r, c, d, o, n, e, split):
        kw = dict(distloss=distloss, pair_count=pc, compact_vis=vis)
        if split:
            return r2d.rasterize_2dgs_pallas(
                m, r, c, o, n, e, w_px, h_px, ts, offs, fids, depth_feature=d, **kw
            )
        feats = jnp.concatenate([c, d[..., None]], axis=-1)
        return r2d.rasterize_2dgs_pallas(m, r, feats, o, n, e, w_px, h_px, ts, offs, fids, **kw)

    outs, grads = [], []
    for split in (False, True):
        out, vfn = jax.vjp(lambda *a, s=split: run(*a, s), m2d, rt, col, dep, opa, nor, den)
        outs.append(out)
        grads.append(vfn(cots))
    assert splits == [False, True]
    for a, b in zip(*outs, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    for a, b in zip(*grads, strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("pallas", marks=pytest.mark.pallas),
        pytest.param("cute", marks=pytest.mark.cute),
    ],
)
@pytest.mark.parametrize("seed", [750, 751])
def test_2dgs_warp_culling_is_exact(seed: int, backend: str, monkeypatch: pytest.MonkeyPatch):
    """Per-warp culling in the fused 2DGS kernels never drops a contributing surfel.

    With culling on and off, the forward outputs are bit-identical on the AoS and the SoA path,
    and the gradients agree up to the summation order of the float atomics.
    """
    if backend == "cute":
        import splatax._src.cute.rasterize_2dgs as r2d

        rasterize, culling = r2d.rasterize_2dgs_cute, r2d
    else:
        import splatax._src.pallas.rasterize_2dgs as r2d
        from splatax._src.pallas import _rasterize_2dgs_aux as culling

        rasterize = r2d.rasterize_2dgs_pallas

    rng = np.random.default_rng(seed)
    m_cnt, w_px, h_px, ts, cdim = 1200, 96, 64, 16, 4
    tw, th = w_px // ts, h_px // ts
    k_mat = np.array([[70.0, 0.0, w_px / 2.0], [0.0, 70.0, h_px / 2.0], [0.0, 0.0, 1.0]])

    def unit(v: np.ndarray) -> np.ndarray:
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    # Surfels from 0.15 to 6 units away, sizes over three orders of magnitude, a third of them
    # within two degrees of edge-on, and opacities around the alpha threshold.
    depth = np.exp(rng.uniform(np.log(0.15), np.log(6.0), m_cnt))
    mean = np.stack(
        [rng.uniform(-0.8, 0.8, m_cnt) * depth, rng.uniform(-0.6, 0.6, m_cnt) * depth, depth],
        axis=-1,
    )
    view = unit(mean)
    normal = unit(rng.normal(size=(m_cnt, 3)))
    edge_on = rng.random(m_cnt) < 1.0 / 3.0
    tilt = np.deg2rad(rng.uniform(0.0, 2.0, m_cnt))[:, None]
    in_plane = unit(np.cross(view, rng.normal(size=(m_cnt, 3))))
    normal[edge_on] = (np.cos(tilt) * in_plane + np.sin(tilt) * view)[edge_on]
    t_u = unit(np.cross(normal, rng.normal(size=(m_cnt, 3))))
    t_v = np.cross(normal, t_u)
    s_uv = np.exp(rng.uniform(np.log(1e-3), np.log(0.6), size=(m_cnt, 2)))
    rt = k_mat @ np.stack([s_uv[:, :1] * t_u, s_uv[:, 1:] * t_v, mean], axis=-1)
    # A few broken ray transforms.
    rt[0] = np.nan
    rt[1] = np.inf
    rt[2] = 0.0
    rt[3] = np.outer([1.0, 2.0, 3.0], [1.0, -1.0, 40.0])
    rt[4] *= 1e30
    rt[5, :, 2] *= -1.0
    # Projected centres as in project_2dgs.
    sign = np.array([1.0, 1.0, -1.0])
    with np.errstate(all="ignore"):
        dist = np.sum(sign * rt[:, 2] * rt[:, 2], axis=-1)
        f = sign / np.where(np.abs(dist) > 1e-12, dist, 1.0)[:, None]
        m2d = np.stack(
            [np.sum(f * rt[:, 0] * rt[:, 2], -1), np.sum(f * rt[:, 1] * rt[:, 2], -1)], -1
        )
    opac = np.where(
        rng.random(m_cnt) < 0.5,
        rng.uniform(0.8, 3.0, m_cnt) / 255.0,
        rng.uniform(0.02, 0.95, m_cnt),
    )
    colors = rng.uniform(0.0, 1.0, size=(m_cnt, cdim))

    # Every tile lists every surfel, so the per-warp culling is the only filter.
    n_isects = th * tw * m_cnt
    offs = jnp.asarray((np.arange(th * tw) * m_cnt).reshape(1, th, tw), dtype=jnp.int32)
    fids = jnp.asarray(np.tile(np.arange(m_cnt), th * tw), dtype=jnp.int32)
    cts = tuple(
        jnp.asarray(rng.normal(size=(1, h_px, w_px, c)), dtype=jnp.float32) for c in (cdim, 1, 3, 1)
    ) + (jnp.zeros((1, h_px, w_px, 1), dtype=jnp.float32),)

    def inputs(m_rows: int) -> tuple[jax.Array, ...]:
        """Surfel arrays padded with ``m_rows - m_cnt`` rows that no tile lists."""

        def pad(arr: np.ndarray) -> jax.Array:
            out = np.zeros((1, m_rows, *arr.shape[1:]), dtype=np.float32)
            out[0, :m_cnt] = arr
            return jnp.asarray(out)

        return pad(m2d), pad(rt), pad(colors), pad(opac), pad(normal), pad(np.zeros((m_cnt, 2)))

    def render(*args: jax.Array) -> tuple[jax.Array, ...]:
        return rasterize(*args, w_px, h_px, ts, offs, fids, distloss=True)

    def clear_cute_calls() -> None:
        # The cached CuTe calls hold the culling switch.
        if backend == "cute":
            r2d._get_rast2d_fwd_call.cache_clear()
            r2d._get_rast2d_bwd_call.cache_clear()

    def run(cull: bool) -> tuple[str, list[np.ndarray], list[np.ndarray]]:
        monkeypatch.setattr(culling, "_CULL_2DGS", cull)
        clear_cute_calls()
        hlo = jax.jit(lambda: render(*inputs(m_cnt))).lower().as_text()
        # The forward pass takes the AoS kernel when the pairs are at least twice the surfels.
        assert r2d._should_use_aos_2dgs(ts, cdim, m_cnt, n_isects, False)
        assert not r2d._should_use_aos_2dgs(ts, cdim, n_isects, n_isects, False)
        fwd = [
            np.asarray(v)
            for m_rows in (m_cnt, n_isects)
            for v in jax.jit(lambda m=m_rows: render(*inputs(m)))()
        ]
        grads = jax.jit(lambda: jax.vjp(render, *inputs(m_cnt))[1](cts))()
        return hlo, fwd, [np.asarray(g) for g in grads[:5]]

    hlo_on, fwd_on, grads_on = run(True)
    hlo_off, fwd_off, grads_off = run(False)
    clear_cute_calls()
    if backend == "pallas":
        assert hlo_on != hlo_off  # the switch really rebuilt the kernels
    assert float(fwd_off[1].max()) > 0.5
    for got, ref in zip(fwd_on, fwd_off, strict=True):
        assert np.array_equal(got, ref, equal_nan=True)
    for got, ref in zip(grads_on, grads_off, strict=True):
        scale = float(np.nanmax(np.abs(ref))) if np.isfinite(ref).any() else 1.0
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5 * max(scale, 1.0))


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("pallas", marks=pytest.mark.pallas),
        pytest.param("cute", marks=pytest.mark.cute),
    ],
)
def test_2dgs_center_far_outside_of_the_image(backend: str):
    """The image of a surfel is right if its center is up to 1e8 pixels away.

    This happens if the ellipse of one standard deviation almost touches the plane of the camera.
    """
    from splatax._src.pure_jax.rasterize_2dgs import _rasterize_to_pixels_2dgs

    if backend == "cute":
        from splatax._src.cute.rasterize_2dgs import rasterize_2dgs_cute as rasterize
    else:
        from splatax._src.pallas.rasterize_2dgs import rasterize_2dgs_pallas as rasterize

    # One surfel in each image
    rng = np.random.default_rng(0)
    n, w_px, h_px, ts = 48, 96, 64, 16
    tiles = (h_px // ts) * (w_px // ts)
    k_mat = np.array([[70.0, 0.0, w_px / 2.0], [0.0, 70.0, h_px / 2.0], [0.0, 0.0, 1.0]])
    depth = np.exp(rng.uniform(np.log(0.01), np.log(2.0), n))
    u, v, mean = rng.uniform(-0.8, 0.8, size=(3, n, 3))
    gap = np.exp(rng.uniform(np.log(1e-6), np.log(1e-2), n)) * rng.choice([-1.0, 1.0], n)
    u[:, 2], v[:, 2], mean[:, 2] = 1.0 + gap, 0.0, 1.0
    transforms = k_mat @ (np.stack([u, v, mean], axis=-1) * depth[:, None, None])
    m0, m1, m2 = np.moveaxis(transforms.astype(np.float32).astype(np.float64), 1, 0)
    form = m2 * [1.0, 1.0, -1.0]
    means2d = (
        np.stack([np.sum(m * form, -1) for m in (m0, m1)], -1) / np.sum(m2 * form, -1)[:, None]
    )
    assert np.abs(means2d).max() > 1e7
    surfels = (
        means2d,
        transforms,
        rng.uniform(0.1, 1.0, size=(n, 3)),
        rng.uniform(0.2, 0.9, n),
        rng.normal(size=(n, 3)),
        np.zeros((n, 2)),
    )
    cotangents = [rng.normal(size=(n, h_px, w_px, c)) for c in (3, 1, 3, 1)]

    def run(function, dtype) -> tuple[list[np.ndarray], list[np.ndarray]]:
        offsets = jnp.arange(n * tiles, dtype=jnp.int32).reshape(n, h_px // ts, w_px // ts)
        ids = jnp.repeat(jnp.arange(n, dtype=jnp.int32), tiles)

        def images(*args):
            return function(*args, w_px, h_px, ts, offsets, ids)[:4]

        args = [jnp.asarray(x.astype(np.float32), dtype)[:, None] for x in surfels]
        out, pullback = jax.vjp(images, *args)
        grads = pullback(tuple(jnp.asarray(x, dtype) for x in cotangents))
        return [np.asarray(x) for x in out], [np.asarray(x[:, 0]) for x in grads[:5]]

    with jax.enable_x64(True):
        expected, expected_grads = run(_rasterize_to_pixels_2dgs, jnp.float64)
    out, grads = run(rasterize, jnp.float32)
    assert np.mean(expected[1] > 0.0) > 0.2
    for x, y in zip(out, expected, strict=True):
        np.testing.assert_allclose(x, y, atol=1e-4)
    for x, y in zip(grads, expected_grads, strict=True):
        x, y = x.reshape(n, -1), y.reshape(n, -1)
        assert np.all(np.abs(x - y) <= 1e-4 * np.abs(y).max(axis=1, keepdims=True))


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("pallas", marks=pytest.mark.pallas),
        pytest.param("cute", marks=pytest.mark.cute),
    ],
)
def test_2dgs_tile_lists_of_surfels_seen_edge_on(backend: str):
    """A tile lists each surfel that covers one of its pixels, and not many others.

    This only holds for the tiles that the box of ``radii`` touches, like in gsplat.
    """
    rng = np.random.default_rng(0)
    n, width, height, focal, ts = 60_000, 4096, 2048, 3600.0, 16
    quats = rng.normal(size=(n, 4)).astype(np.float32)
    axes = Rotation.from_quat(quats, scalar_first=True).as_matrix()
    # Positions from which the camera is almost in the plane of the surfel
    tilt = np.exp(rng.uniform(np.log(1e-5), np.log(0.1), n)) * rng.choice([-1.0, 1.0], n)
    u = rng.uniform(-0.5, 0.5, n) * width / focal
    v = (tilt - axes[:, 2, 2] - axes[:, 0, 2] * u) / axes[:, 1, 2]
    kept = np.abs(v) < 0.45 * height / focal
    quats, axes, u, v = quats[kept], axes[kept], u[kept], v[kept]
    n = len(u)
    depth = rng.uniform(1.0, 8.0, n)[:, None]
    means = (np.stack([u, v, np.ones(n)], axis=1) * depth).astype(np.float32)
    # One standard deviation is 0.5 to 30 pixels long.
    sizes = np.exp(rng.uniform(np.log(0.5), np.log(30.0), size=(n, 3)))
    scales = (sizes * depth / focal).astype(np.float32)
    opacities = rng.uniform(0.02, 0.99, n).astype(np.float32)
    k_mat = np.array([[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]])
    with _backend_env(backend):
        info = render(
            ActivatedGaussians(
                *(jnp.asarray(a) for a in (means, quats, scales, opacities)),
                jnp.zeros((n, 1, 3)),
                jnp.zeros((n, 0, 3)),
            ),
            Cameras(jnp.eye(4)[None], jnp.asarray(k_mat[None], jnp.float32), width, height),
            RenderConfig(method="2dgs", info=True),
        ).info
    num_pairs, size = int(info.tiles.num_pairs), np.array([width, height]) // ts
    first = np.append(np.asarray(info.tiles.offsets).reshape(-1), num_pairs)
    tiles = [[] for _ in range(n)]
    listed = np.repeat(np.arange(size.prod()), np.diff(first))
    for i, tile in zip(np.asarray(info.tiles.gaussian_ids)[:num_pairs], listed, strict=True):
        tiles[i].append(tile)

    transforms = k_mat @ np.concatenate(
        [axes[:, :, :2] * scales[:, None, :2], means[:, :, None]], 2
    )
    means2d, radii = (np.asarray(a).reshape(n, 2) for a in (info.means2d, info.radii))
    low = np.clip(np.floor((means2d - radii) / ts), 0, size).astype(int) * ts
    high = np.clip(np.ceil((means2d + radii) / ts), 0, size).astype(int) * ts
    num_covered = 0
    for i in np.flatnonzero(np.all(radii > 0, axis=1)):
        m0, m1, m2 = transforms[i]
        py, px = np.mgrid[low[i, 1] : high[i, 1], low[i, 0] : high[i, 0]]
        ray = np.cross((px[..., None] + 0.5) * m2 - m0, (py[..., None] + 0.5) * m2 - m1)
        alpha = opacities[i] * np.exp(
            -0.5 * (ray[..., 0] ** 2 + ray[..., 1] ** 2) / ray[..., 2] ** 2
        )
        covered = np.unique((py // ts * size[0] + px // ts)[alpha > 1.001 / 255.0])
        assert set(covered) <= set(tiles[i])
        num_covered += len(covered)
    # If rounding errors decide about the ellipse of a surfel, its list has all tiles of the box.
    assert num_pairs < 3.5 * num_covered


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("pinhole", [True, False])
@pytest.mark.parametrize("ts", [8, 16])
def test_pallas_eval3d_warp_culling_is_exact(
    ts: int, pinhole: bool, monkeypatch: pytest.MonkeyPatch
):
    """Per-warp culling in the fused Eval3D kernels never drops a contributing Gaussian.

    With culling on and off, the forward outputs are bit-identical on the AoS and the SoA path,
    and the gradients agree up to the summation order of the float atomics.
    """
    import splatax._src.pallas.rasterize_eval3d as r3d
    from splatax._src.pallas import _rasterize_eval3d_aux

    rng = np.random.default_rng(760 + ts + int(pinhole))
    n_pts, w_px, h_px, cdim, focal = 900, 64, 48, 3, 50.0
    tw, th = w_px // ts, h_px // ts
    # Gaussians from 0.2 to 6 units away, sizes over three orders of magnitude, a quarter of them
    # needles, opacities around the alpha threshold, and a few broken ones.
    depth = np.exp(rng.uniform(np.log(0.2), np.log(6.0), n_pts))
    means = np.stack(
        [rng.uniform(-0.7, 0.7, n_pts) * depth, rng.uniform(-0.5, 0.5, n_pts) * depth, depth], -1
    )
    quats = rng.normal(size=(n_pts, 4))
    scales = np.exp(rng.uniform(np.log(1e-3), np.log(0.5), size=(n_pts, 3)))
    scales[rng.random(n_pts) < 0.25, 1:] *= 1e-3
    opac = np.where(
        rng.random(n_pts) < 0.5,
        rng.uniform(0.8, 3.0, n_pts) / 255.0,
        rng.uniform(0.02, 0.95, n_pts),
    )
    means[0] = np.nan
    means[1, 2] = -1.0
    scales[2] = 0.0
    scales[3] = np.inf
    quats[4] = 0.0
    colors = rng.uniform(0.0, 1.0, size=(n_pts, cdim))

    if pinhole:
        cam = np.zeros(16)
        cam[3:12] = np.eye(3).reshape(-1)
        cam[12:14] = 1.0 / focal
        cam[14:16] = (w_px / 2.0, h_px / 2.0)
        pin_cam = jnp.asarray(cam.reshape(1, 1, 16), dtype=jnp.float32)
        rays: tuple[jax.Array | None, ...] = (None, None, None)
    else:
        # Per-pixel ray origins, as with a rolling shutter, and a few invalid rays.
        pin_cam = None
        yy, xx = np.mgrid[0:h_px, 0:w_px]
        rd = np.stack(
            [(xx + 0.5 - w_px / 2.0) / focal, (yy + 0.5 - h_px / 2.0) / focal, np.ones(xx.shape)],
            axis=-1,
        )
        rd /= np.linalg.norm(rd, axis=-1, keepdims=True)
        rays = (
            jnp.asarray(rng.uniform(-0.02, 0.02, size=(1, h_px, w_px, 3)), dtype=jnp.float32),
            jnp.asarray(rd[None], dtype=jnp.float32),
            jnp.asarray(rng.random((1, h_px, w_px)) > 0.1),
        )

    # Every tile lists every Gaussian, so the per-warp culling is the only filter.
    n_isects = th * tw * n_pts
    offs = jnp.asarray((np.arange(th * tw) * n_pts).reshape(1, 1, th, tw), dtype=jnp.int32)
    fids = jnp.asarray(np.tile(np.arange(n_pts), th * tw), dtype=jnp.int32)
    cts = tuple(
        jnp.asarray(rng.normal(size=(1, 1, h_px, w_px, c)), dtype=jnp.float32) for c in (cdim, 1, 3)
    )

    def inputs(m_rows: int) -> tuple[jax.Array, ...]:
        """Gaussian arrays padded with ``m_rows - n_pts`` rows that no tile lists."""

        def pad(arr: np.ndarray, n_lead: int) -> jax.Array:
            out = np.zeros((*(1,) * n_lead, m_rows, *arr.shape[1:]), dtype=np.float32)
            out[(0,) * n_lead + (slice(0, n_pts),)] = arr
            return jnp.asarray(out)

        return pad(means, 1), pad(quats, 1), pad(scales, 1), pad(colors, 2), pad(opac, 2)

    def render(*args: jax.Array) -> tuple[jax.Array, ...]:
        out = r3d.rasterize_eval3d_pallas(
            *args,
            *rays,
            w_px,
            h_px,
            ts,
            offs,
            fids,
            return_normals=True,
            return_last_ids=False,
            pinhole_cam=pin_cam,
        )
        return tuple(x for x in out if x is not None)

    def run(cull: bool) -> tuple[str, list[np.ndarray], list[np.ndarray]]:
        monkeypatch.setattr(_rasterize_eval3d_aux, "_CULL_EVAL3D", cull)
        hlo = jax.jit(lambda: render(*inputs(n_pts))).lower().as_text()
        # The forward pass takes the AoS kernel when the pairs are at least twice the Gaussians.
        assert r3d._should_use_aos_eval3d(ts, cdim, n_pts, n_pts, n_isects, False)
        assert not r3d._should_use_aos_eval3d(ts, cdim, n_isects, n_isects, n_isects, False)
        fwd = [
            np.asarray(v)
            for m_rows in (n_pts, n_isects)
            for v in jax.jit(lambda m=m_rows: render(*inputs(m)))()
        ]
        grads = jax.jit(lambda: jax.vjp(render, *inputs(n_pts))[1](cts))()
        return hlo, fwd, [np.asarray(g) for g in grads]

    hlo_on, fwd_on, grads_on = run(True)
    hlo_off, fwd_off, grads_off = run(False)
    assert hlo_on != hlo_off  # the switch really rebuilt the kernels
    assert float(fwd_off[1].max()) > 0.5
    for got, ref in zip(fwd_on, fwd_off, strict=True):
        assert np.array_equal(got, ref, equal_nan=True)
    for got, ref in zip(grads_on, grads_off, strict=True):
        scale = float(np.nanmax(np.abs(ref))) if np.isfinite(ref).any() else 1.0
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5 * max(scale, 1.0))


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("ts", [8, 16])
def test_pallas_eval3d_chunk_terminators(ts: int):
    """A negative id ends the entire tile, including the rest of a 64-entry chunk."""
    from splatax._src.pallas.rasterize_eval3d import rasterize_eval3d_pallas

    # Every Gaussian reaches every pixel. Leave valid ids after each terminator,
    # and limit the final partial tile by pair_count alone.
    counts = np.array([0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 71], np.int32)
    width, height = counts.size * ts - 1, 5
    capacity = 73
    ids = np.tile(np.arange(capacity, dtype=np.int32), (counts.size, 1))
    ids[np.arange(counts.size - 1), counts[:-1]] = -1
    offsets = jnp.arange(counts.size, dtype=jnp.int32).reshape(1, 1, -1) * capacity
    pair_count = jnp.array([ids.size - capacity + counts[-1]], jnp.int32)
    cam = jnp.array(
        [[0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1 / 512, 1 / 512, width / 2, 2]], jnp.float32
    )
    expected = np.repeat(counts, ts)[:width]
    for n in (capacity, ids.size):  # AoS and SoA forward paths
        _, _, last, samples, _ = rasterize_eval3d_pallas(
            jnp.tile(jnp.array([[0.0, 0.0, 2.0]], jnp.float32), (n, 1)),
            jnp.tile(jnp.array([[1.0, 0.0, 0.0, 0.0]], jnp.float32), (n, 1)),
            jnp.ones((n, 3), jnp.float32),
            jnp.ones((1, n, 3), jnp.float32),
            jnp.full((1, n), 0.01, jnp.float32),
            None,
            None,
            None,
            width,
            height,
            ts,
            offsets,
            jnp.asarray(ids.ravel()),
            pinhole_cam=cam,
            pair_count=pair_count,
            return_sample_counts=True,
        )
        np.testing.assert_array_equal(samples, np.broadcast_to(expected, (1, height, width)))
        np.testing.assert_array_equal(last, np.broadcast_to(expected - 1, (1, height, width)))


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_pallas_eval3d_fused_bwd_variants():
    """Fused MLIR Eval3D fwd+bwd matches CuTe across pinhole/dense rays, hit_dist, normals, bg."""
    from splatax._src.cute.rasterize_eval3d import rasterize_eval3d_cute
    from splatax._src.ops.intersection import encode_tile_offsets, intersect_tiles
    from splatax._src.pallas.rasterize_eval3d import rasterize_eval3d_pallas

    ts = 16
    configs = [
        (2, 2, 37, 53, 250, 4, True, True, True, True, True, False),
        (1, 2, 48, 64, 200, 3, False, False, False, False, True, False),
        (1, 1, 50, 70, 200, 1, True, False, True, True, False, False),
        (1, 2, 32, 48, 40, 3, True, True, True, False, True, True),
    ]
    for idx, (
        b_sz,
        c_sz,
        h_px,
        w_px,
        n_pts,
        cdim,
        pinhole,
        hit_dist,
        ret_nor,
        has_mask,
        has_bg,
        empty,
    ) in enumerate(configs):
        rng = np.random.default_rng(950 + idx)
        n_imgs = b_sz * c_sz
        tw, th = (w_px + ts - 1) // ts, (h_px + ts - 1) // ts
        means = jnp.asarray(rng.uniform(-0.8, 0.8, size=(b_sz, n_pts, 3)), dtype=jnp.float32)
        means = means.at[..., 2].set(
            jnp.asarray(rng.uniform(2.0, 5.0, size=(b_sz, n_pts)), dtype=jnp.float32)
        )
        quats = jnp.asarray(rng.standard_normal((b_sz, n_pts, 4)), dtype=jnp.float32)
        scales = jnp.asarray(rng.uniform(0.03, 0.25, size=(b_sz, n_pts, 3)), dtype=jnp.float32)
        cols = jnp.asarray(rng.uniform(0.1, 1.0, size=(b_sz, c_sz, n_pts, cdim)), dtype=jnp.float32)
        opas = jnp.asarray(rng.uniform(0.1, 0.9, size=(b_sz, c_sz, n_pts)), dtype=jnp.float32)
        bg = (
            jnp.asarray(rng.uniform(0.0, 1.0, size=(b_sz, c_sz, cdim)), dtype=jnp.float32)
            if has_bg
            else None
        )

        if pinhole:
            pcam = np.zeros((b_sz, c_sz, 16), dtype=np.float32)
            pcam[..., 0:3] = rng.uniform(-0.05, 0.05, size=(b_sz, c_sz, 3))
            pcam[..., 3:12] = np.eye(3, dtype=np.float32).reshape(1, 1, 9)
            pcam[..., 12] = 1.0 / 60.0
            pcam[..., 13] = 1.0 / 60.0
            pcam[..., 14] = w_px * 0.5
            pcam[..., 15] = h_px * 0.5
            pin_cam = jnp.asarray(pcam, dtype=jnp.float32)
            ro = rd = rv = None
        else:
            pin_cam = None
            ro = jnp.asarray(
                rng.uniform(-0.1, 0.1, size=(n_imgs, h_px, w_px, 3)), dtype=jnp.float32
            )
            rd_np = np.zeros((n_imgs, h_px, w_px, 3), dtype=np.float32)
            yy, xx = np.mgrid[0:h_px, 0:w_px]
            rd_np[..., 0] = (xx + 0.5 - w_px * 0.5) / 60.0
            rd_np[..., 1] = (yy + 0.5 - h_px * 0.5) / 60.0
            rd_np[..., 2] = 1.0
            rd_np /= np.linalg.norm(rd_np, axis=-1, keepdims=True)
            rd = jnp.asarray(rd_np, dtype=jnp.float32)
            rv = jnp.asarray(rng.uniform(size=(n_imgs, h_px, w_px)) > 0.15, dtype=jnp.bool_)

        mask = None
        if has_mask:
            mk = rng.uniform(size=(b_sz, c_sz, th, tw)) > 0.25
            mk[0, 0, 0, 0] = False
            mask = jnp.asarray(mk, dtype=jnp.bool_)

        if empty:
            offs = jnp.zeros((b_sz, c_sz, th, tw), dtype=jnp.int32)
            fids = jnp.zeros((0,), dtype=jnp.int32)
            pc = jnp.array([0], dtype=jnp.int32)
        else:
            m2d = jnp.stack(
                [
                    means[..., 0] / means[..., 2] * 60.0 + w_px * 0.5,
                    means[..., 1] / means[..., 2] * 60.0 + h_px * 0.5,
                ],
                axis=-1,
            )
            m2d_bc = jnp.broadcast_to(m2d[:, None, :, :], (b_sz, c_sz, n_pts, 2))
            rad = jnp.full((b_sz, c_sz, n_pts, 2), 6, dtype=jnp.int32)
            dep = jnp.broadcast_to(means[:, None, :, 2], (b_sz, c_sz, n_pts))
            _, isect_ids, fids, pc_arr = intersect_tiles(
                m2d_bc, rad, dep, ts, tw, th, _return_pair_count=True
            )
            offs = encode_tile_offsets(isect_ids, n_imgs, tw, th, _pair_count=pc_arr).reshape(
                b_sz, c_sz, th, tw
            )
            pc = pc_arr if idx % 2 == 0 else None
            if pc is None:
                fids = fids[: int(pc_arr[0])]

        v_rgb = jnp.asarray(rng.normal(size=(b_sz, c_sz, h_px, w_px, cdim)), dtype=jnp.float32)
        v_alp = jnp.asarray(rng.normal(size=(b_sz, c_sz, h_px, w_px, 1)), dtype=jnp.float32)
        v_nor = (
            jnp.asarray(rng.normal(size=(b_sz, c_sz, h_px, w_px, 3)), dtype=jnp.float32)
            if ret_nor
            else jnp.zeros((1,), dtype=jnp.float32)
        )

        def _fwd_only(fn):
            return fn(
                means,
                quats,
                scales,
                cols,
                opas,
                ro,
                rd,
                rv,
                w_px,
                h_px,
                ts,
                offs,
                fids,
                backgrounds=bg,
                masks=mask,
                use_hit_distance=hit_dist,
                return_normals=ret_nor,
                return_sample_counts=True,
                return_last_ids=True,
                pinhole_cam=pin_cam,
                pair_count=pc,
            )

        cf0 = jax.jit(lambda: _fwd_only(rasterize_eval3d_cute))()
        j_p0 = jax.jit(lambda: _fwd_only(rasterize_eval3d_pallas))
        pf0, pf0_2 = j_p0(), j_p0()
        for cf_v, pf_v, pf2_v in zip(cf0, pf0, pf0_2, strict=True):
            if cf_v is None and pf_v is None:
                continue
            np.testing.assert_array_equal(np.asarray(pf_v), np.asarray(pf2_v))
            np.testing.assert_allclose(np.asarray(pf_v), np.asarray(cf_v), rtol=1e-4, atol=1e-4)

        def _vjp_run(fn, cotangents):
            def _c(m, q, s, cl, op, bg_i):
                rgb, alp, _lid, _cnt, nor = fn(
                    m,
                    q,
                    s,
                    cl,
                    op,
                    ro,
                    rd,
                    rv,
                    w_px,
                    h_px,
                    ts,
                    offs,
                    fids,
                    backgrounds=bg_i,
                    masks=mask,
                    use_hit_distance=hit_dist,
                    return_normals=ret_nor,
                    return_sample_counts=True,
                    return_last_ids=True,
                    pinhole_cam=pin_cam,
                    pair_count=pc,
                )
                return rgb, alp, (nor if ret_nor else jnp.zeros((1,), dtype=jnp.float32))

            f_out, vfn = jax.vjp(_c, means, quats, scales, cols, opas, bg)
            return f_out, vfn(cotangents)

        cute_vjp = jax.jit(lambda ct: _vjp_run(rasterize_eval3d_cute, ct))
        pallas_vjp = jax.jit(lambda ct: _vjp_run(rasterize_eval3d_pallas, ct))
        cotangents = (v_rgb, v_alp, v_nor)
        cf, cg = cute_vjp(cotangents)
        pf, pg = pallas_vjp(cotangents)
        for cf_v, pf_v in zip(cf, pf, strict=True):
            np.testing.assert_allclose(np.asarray(pf_v), np.asarray(cf_v), rtol=1e-4, atol=1e-4)
        if empty and has_bg:
            for p_non_bg in pg[:5]:
                np.testing.assert_array_equal(np.asarray(p_non_bg), 0.0)
            ana_bg = np.asarray(v_rgb.sum(axis=(2, 3)))
            np.testing.assert_allclose(np.asarray(pg[5]), ana_bg, rtol=1e-4, atol=1e-4)
        else:
            for c_g, p_g in zip(cg, pg, strict=True):
                if c_g is None and p_g is None:
                    continue
                np.testing.assert_allclose(np.asarray(p_g), np.asarray(c_g), rtol=5e-4, atol=2e-4)

        if idx == 0:
            # Tile columns receive only color/depth, only alpha, only normals, or nothing.
            tile = jnp.arange(w_px) // ts
            partial = tuple(
                jnp.where((tile == i)[:, None], v, 0.0) for i, v in enumerate(cotangents)
            )
            _, cg = cute_vjp(partial)
            _, pg = pallas_vjp(partial)
            for c_g, p_g in zip(cg, pg, strict=True):
                np.testing.assert_allclose(p_g, c_g, rtol=5e-4, atol=2e-4)
            _, zeros = pallas_vjp(jax.tree.map(jnp.zeros_like, cotangents))
            for g in zeros:
                np.testing.assert_array_equal(g, 0.0)


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_pallas_eval3d_generic_bwd_and_ray_grads_parity():
    """Generic Pallas Eval3D backward (cdim > 4) and ray-grad kernel match CuTe."""
    from splatax._src.cute.rasterize_eval3d import rasterize_eval3d_cute
    from splatax._src.ops.intersection import encode_tile_offsets, intersect_tiles
    from splatax._src.pallas.rasterize_eval3d import rasterize_eval3d_pallas

    ts = 16
    # (cdim, pinhole, empty, has_bg): covers prefetch/batch_col True (6) & False (9),
    # pinhole_inline True & False ray grads, hit_distance, normals, mask, bg, and empty exit.
    configs = [
        (6, True, False, True),
        (9, False, False, True),
        (6, False, True, False),
    ]
    for idx, (cdim, pinhole, empty, has_bg) in enumerate(configs):
        rng = np.random.default_rng(1050 + idx)
        b_sz, c_sz, h_px, w_px, n_pts = 1, 2, 32, 48, 80
        n_imgs = b_sz * c_sz
        tw, th = (w_px + ts - 1) // ts, (h_px + ts - 1) // ts
        means = jnp.asarray(rng.uniform(-0.7, 0.7, size=(b_sz, n_pts, 3)), dtype=jnp.float32)
        means = means.at[..., 2].set(
            jnp.asarray(rng.uniform(2.0, 4.5, size=(b_sz, n_pts)), dtype=jnp.float32)
        )
        quats = jnp.asarray(rng.standard_normal((b_sz, n_pts, 4)), dtype=jnp.float32)
        scales = jnp.asarray(rng.uniform(0.05, 0.22, size=(b_sz, n_pts, 3)), dtype=jnp.float32)
        cols = jnp.asarray(rng.uniform(0.1, 1.0, size=(b_sz, c_sz, n_pts, cdim)), dtype=jnp.float32)
        opas = jnp.asarray(rng.uniform(0.15, 0.85, size=(b_sz, c_sz, n_pts)), dtype=jnp.float32)
        bg = (
            jnp.asarray(rng.uniform(0.0, 1.0, size=(b_sz, c_sz, cdim)), dtype=jnp.float32)
            if has_bg
            else None
        )
        mask = jnp.ones((b_sz, c_sz, th, tw), dtype=jnp.bool_).at[0, 0, 0, 0].set(False)

        if pinhole:
            pcam = np.zeros((b_sz, c_sz, 16), dtype=np.float32)
            pcam[..., 0:3] = rng.uniform(-0.05, 0.05, size=(b_sz, c_sz, 3))
            pcam[..., 3:12] = np.eye(3, dtype=np.float32).reshape(1, 1, 9)
            pcam[..., 12] = 1.0 / 50.0
            pcam[..., 13] = 1.0 / 50.0
            pcam[..., 14] = w_px * 0.5
            pcam[..., 15] = h_px * 0.5
            pin_cam = jnp.asarray(pcam, dtype=jnp.float32)
            ro = rd = rv = None
        else:
            pin_cam = None
            ro = jnp.asarray(
                rng.uniform(-0.08, 0.08, size=(n_imgs, h_px, w_px, 3)), dtype=jnp.float32
            )
            rd_np = np.zeros((n_imgs, h_px, w_px, 3), dtype=np.float32)
            yy, xx = np.mgrid[0:h_px, 0:w_px]
            rd_np[..., 0] = (xx + 0.5 - w_px * 0.5) / 50.0
            rd_np[..., 1] = (yy + 0.5 - h_px * 0.5) / 50.0
            rd_np[..., 2] = 1.0
            rd_np /= np.linalg.norm(rd_np, axis=-1, keepdims=True)
            rd = jnp.asarray(rd_np, dtype=jnp.float32)
            rv = jnp.asarray(rng.uniform(size=(n_imgs, h_px, w_px)) > 0.1, dtype=jnp.bool_)

        if empty:
            offs = jnp.zeros((b_sz, c_sz, th, tw), dtype=jnp.int32)
            fids = jnp.zeros((0,), dtype=jnp.int32)
        else:
            m2d = jnp.stack(
                [
                    means[..., 0] / means[..., 2] * 50.0 + w_px * 0.5,
                    means[..., 1] / means[..., 2] * 50.0 + h_px * 0.5,
                ],
                axis=-1,
            )
            m2d_bc = jnp.broadcast_to(m2d[:, None, :, :], (b_sz, c_sz, n_pts, 2))
            rad = jnp.full((b_sz, c_sz, n_pts, 2), 6, dtype=jnp.int32)
            dep = jnp.broadcast_to(means[:, None, :, 2], (b_sz, c_sz, n_pts))
            _, isect_ids, fids, pc_arr = intersect_tiles(
                m2d_bc, rad, dep, ts, tw, th, _return_pair_count=True
            )
            offs = encode_tile_offsets(isect_ids, n_imgs, tw, th, _pair_count=pc_arr).reshape(
                b_sz, c_sz, th, tw
            )
            fids = fids[: int(pc_arr[0])]

        v_rgb = jnp.asarray(rng.normal(size=(b_sz, c_sz, h_px, w_px, cdim)), dtype=jnp.float32)
        v_alp = jnp.asarray(rng.normal(size=(b_sz, c_sz, h_px, w_px, 1)), dtype=jnp.float32)
        v_nor = jnp.asarray(rng.normal(size=(b_sz, c_sz, h_px, w_px, 3)), dtype=jnp.float32)
        cotangents = (v_rgb, v_alp, v_nor)

        def _vjp_run(fn):
            if pinhole:

                def _fn(m, q, s, cl, op, bg_i, pcam_i):
                    rgb, alp, _, _, nor = fn(
                        m,
                        q,
                        s,
                        cl,
                        op,
                        None,
                        None,
                        None,
                        w_px,
                        h_px,
                        ts,
                        offs,
                        fids,
                        backgrounds=bg_i,
                        masks=mask,
                        use_hit_distance=True,
                        return_normals=True,
                        pinhole_cam=pcam_i,
                        compute_ray_grad=True,
                    )
                    return rgb, alp, nor

                out, vfn = jax.vjp(_fn, means, quats, scales, cols, opas, bg, pin_cam)
            else:

                def _fn(m, q, s, cl, op, bg_i, ro_i, rd_i):
                    rgb, alp, _, _, nor = fn(
                        m,
                        q,
                        s,
                        cl,
                        op,
                        ro_i,
                        rd_i,
                        rv,
                        w_px,
                        h_px,
                        ts,
                        offs,
                        fids,
                        backgrounds=bg_i,
                        masks=mask,
                        use_hit_distance=True,
                        return_normals=True,
                        compute_ray_grad=True,
                    )
                    return rgb, alp, nor

                out, vfn = jax.vjp(_fn, means, quats, scales, cols, opas, bg, ro, rd)
            return out, vfn(cotangents)

        cf, cg = jax.jit(lambda: _vjp_run(rasterize_eval3d_cute))()
        pf, pg = jax.jit(lambda: _vjp_run(rasterize_eval3d_pallas))()
        for cf_v, pf_v in zip(cf, pf, strict=True):
            np.testing.assert_allclose(np.asarray(pf_v), np.asarray(cf_v), rtol=1e-4, atol=1e-4)
        for c_g, p_g in zip(cg, pg, strict=True):
            if c_g is None and p_g is None:
                continue
            np.testing.assert_allclose(np.asarray(p_g), np.asarray(c_g), rtol=1e-3, atol=5e-4)


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_3dgs_aos_cp_async_fwd_bwd_parity_and_determinism():
    """Verify CuTe and Pallas 3DGS AoS/cp.async and SoA paths match pure JAX across features."""
    from splatax._src.cute.rasterize import rasterize_3dgs_cute
    from splatax._src.pallas.rasterize import rasterize_3dgs_pallas
    from splatax._src.pure_jax.rasterize import _rasterize_to_pixels

    rng = np.random.default_rng(2026)

    def _build_scene(cdim: int, *, m_count: int, n_isects: int, h_px: int, w_px: int):
        ts = 16
        th, tw = (h_px + ts - 1) // ts, (w_px + ts - 1) // ts
        n_tiles = th * tw
        m2d = jnp.asarray(rng.uniform(0.0, float(w_px), size=(m_count, 2)), dtype=jnp.float32)
        m2d = m2d.at[:, 1].set(
            jnp.asarray(rng.uniform(0.0, float(h_px), size=(m_count,)), dtype=jnp.float32)
        )
        con = jnp.asarray(rng.uniform(0.04, 0.25, size=(m_count, 3)), dtype=jnp.float32)
        con = con.at[:, 1].set(
            jnp.asarray(rng.uniform(-0.03, 0.03, size=(m_count,)), dtype=jnp.float32)
        )
        col = jnp.asarray(rng.uniform(0.05, 0.95, size=(m_count, cdim)), dtype=jnp.float32)
        opa = jnp.asarray(rng.uniform(0.15, 0.9, size=(m_count,)), dtype=jnp.float32)
        if n_isects > 0:
            fids = jnp.asarray(rng.integers(0, m_count, size=(n_isects,)), dtype=jnp.int32)
            base_c = n_isects // n_tiles
            counts = np.full((n_tiles,), base_c, dtype=np.int32)
            counts[-1] += n_isects - int(counts.sum())
            offs = jnp.asarray(
                np.concatenate([np.zeros((1,), dtype=np.int32), np.cumsum(counts)[:-1]]).reshape(
                    1, th, tw
                ),
                dtype=jnp.int32,
            )
        else:
            fids = jnp.zeros((0,), dtype=jnp.int32)
            offs = jnp.zeros((1, th, tw), dtype=jnp.int32)
        bg = jnp.asarray(rng.uniform(0.1, 0.8, size=(1, cdim)), dtype=jnp.float32)
        msk = jnp.asarray((rng.random((1, th, tw)) > 0.2), dtype=jnp.bool_)
        return m2d, con, col, opa, offs, fids, bg, msk, ts

    # 1. Sparse forward (use_aos=False, n_isects < 2 * M) across cdim=1..4 on non-multiple dims
    for cdim in (1, 2, 3, 4):
        h_px, w_px, m_count, n_isects = 37, 53, 64, 48
        m2d, con, col, opa, offs, fids, bg, _msk, ts = _build_scene(
            cdim, m_count=m_count, n_isects=n_isects, h_px=h_px, w_px=w_px
        )
        jr, ja = jax.jit(
            lambda m, c, cl, o, b: _rasterize_to_pixels(
                m, c, cl, o, w_px, h_px, ts, offs, fids, backgrounds=b
            )
        )(m2d, con, col, opa, bg)
        for fn in (rasterize_3dgs_cute, rasterize_3dgs_pallas):
            fr, fa = jax.jit(
                lambda m, c, cl, o, b: fn(m, c, cl, o, w_px, h_px, ts, offs, fids, backgrounds=b)
            )(m2d, con, col, opa, bg)
            np.testing.assert_allclose(np.asarray(fr), np.asarray(jr), rtol=2e-4, atol=2e-4)
            np.testing.assert_allclose(np.asarray(fa), np.asarray(ja), rtol=2e-4, atol=2e-4)

    # 2. Dense AoS/cp.async fwd + VJP parity across cdim=1..4, bg, mask, absgrad, alpha_grad=False, pair_count, empty+bg
    variants = [
        # (cdim, h_px, w_px, m_count, n_isects, has_bg, has_mask, absgrad, has_alpha_grad, trim_pc)
        (1, 37, 53, 64, 480, False, False, False, True, 0),
        (2, 37, 53, 64, 480, True, False, True, True, 0),
        (3, 37, 53, 64, 480, True, True, True, True, 7),
        (4, 37, 53, 64, 480, True, True, False, False, 5),
        (3, 32, 32, 16, 0, True, False, True, True, 0),
    ]
    for (
        cdim,
        h_px,
        w_px,
        m_count,
        n_isects,
        has_bg,
        has_mask,
        use_abs,
        alpha_grad,
        trim_pc,
    ) in variants:
        m2d, con, col, opa, offs, fids, bg, msk, ts = _build_scene(
            cdim, m_count=m_count, n_isects=n_isects, h_px=h_px, w_px=w_px
        )
        car = jnp.zeros_like(m2d)
        bg_in = bg if has_bg else jnp.zeros((1, cdim), dtype=jnp.float32)
        msk_in = msk if has_mask else None
        pc_val = max(n_isects - trim_pc, 0)
        pc_in = jnp.array(pc_val, dtype=jnp.int32) if (trim_pc > 0 and n_isects > 0) else None
        fids_ref = fids[:pc_val] if trim_pc > 0 else fids

        v_rgb = jnp.asarray(rng.standard_normal((1, h_px, w_px, cdim)), dtype=jnp.float32)
        v_alp = jnp.asarray(rng.standard_normal((1, h_px, w_px, 1)), dtype=jnp.float32)

        def _ref_run(m, c, cl, o, b, cr):
            r, a = _rasterize_to_pixels(
                m,
                c,
                cl,
                o,
                w_px,
                h_px,
                ts,
                offs,
                fids_ref,
                backgrounds=b if has_bg else None,
                masks=msk_in,
                absgrad=use_abs,
                absgrad_carrier=cr if use_abs else None,
            )
            return r, a

        def _kern_run(fn, m, c, cl, o, b, cr):
            return fn(
                m,
                c,
                cl,
                o,
                w_px,
                h_px,
                ts,
                offs,
                fids,
                backgrounds=b if has_bg else None,
                masks=msk_in,
                absgrad=use_abs,
                absgrad_carrier=cr if use_abs else None,
                pair_count=pc_in,
                has_alpha_grad=alpha_grad,
            )

        v_alp_ref = v_alp if alpha_grad else jnp.zeros_like(v_alp)
        jr, jvjp = jax.jit(lambda: jax.vjp(_ref_run, m2d, con, col, opa, bg_in, car))()
        jg = jax.jit(lambda: jvjp((v_rgb, v_alp_ref)))()

        for fn in (rasterize_3dgs_cute, rasterize_3dgs_pallas):
            fr, fvjp = jax.jit(
                lambda: jax.vjp(lambda *x: _kern_run(fn, *x), m2d, con, col, opa, bg_in, car)
            )()
            fg = jax.jit(lambda: fvjp((v_rgb, v_alp)))()
            np.testing.assert_allclose(np.asarray(fr[0]), np.asarray(jr[0]), rtol=2e-4, atol=2e-4)
            np.testing.assert_allclose(np.asarray(fr[1]), np.asarray(jr[1]), rtol=2e-4, atol=2e-4)
            if n_isects == 0 and has_bg:
                for g_non_bg in (*fg[:4], fg[5]):
                    np.testing.assert_array_equal(np.asarray(g_non_bg), 0.0)
                np.testing.assert_allclose(
                    np.asarray(fg[4]), np.asarray(v_rgb.sum(axis=(1, 2))), rtol=2e-4, atol=2e-4
                )
            else:
                for idx_g, (cg_i, jg_i) in enumerate(zip(fg, jg, strict=True)):
                    if not has_bg and idx_g == 4:
                        continue
                    if not use_abs and idx_g == 5:
                        continue
                    np.testing.assert_allclose(
                        np.asarray(cg_i), np.asarray(jg_i), rtol=5e-4, atol=2e-4
                    )

    # 3. 5-run determinism on dense cdim=3 AoS fwd+bwd
    h_px, w_px = 37, 53
    m2d, con, col, opa, offs, fids, bg, msk, ts = _build_scene(
        3, m_count=64, n_isects=480, h_px=h_px, w_px=w_px
    )
    car = jnp.zeros_like(m2d)
    v_rgb = jnp.asarray(rng.standard_normal((1, h_px, w_px, 3)), dtype=jnp.float32)
    v_alp = jnp.asarray(rng.standard_normal((1, h_px, w_px, 1)), dtype=jnp.float32)
    for fn in (rasterize_3dgs_cute, rasterize_3dgs_pallas):

        def _det_step(m, c, cl, o, b, cr):
            out, vfn = jax.vjp(
                lambda *x: fn(
                    *x[:4],
                    w_px,
                    h_px,
                    ts,
                    offs,
                    fids,
                    backgrounds=x[4],
                    masks=msk,
                    absgrad=True,
                    absgrad_carrier=x[5],
                ),
                m,
                c,
                cl,
                o,
                b,
                cr,
            )
            return out, vfn((v_rgb, v_alp))

        j_det = jax.jit(_det_step)
        out0, grad0 = j_det(m2d, con, col, opa, bg, car)
        for _ in range(4):
            out_i, grad_i = j_det(m2d, con, col, opa, bg, car)
            for a0, ai in zip(out0, out_i, strict=True):
                np.testing.assert_array_equal(np.asarray(a0), np.asarray(ai))
            for g0, gi in zip(grad0, grad_i, strict=True):
                np.testing.assert_allclose(np.asarray(g0), np.asarray(gi), rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.pallas
def test_rasterize_3dgs_absgrad_scalar_back_parity():
    """scalar_back + 11-field butterfly + in-place flush zeroing must match non-scalar_back absgrad."""
    from splatax._src.pallas.isect import isect_offset_encode_pallas, isect_tiles_pallas
    from splatax._src.pallas.rasterize import rasterize_3dgs_pallas

    rng = np.random.default_rng(777)
    n = 384  # > _BWD_SPLIT_STRIDE=128 per dense tile so split-k + multi-chunk in-place zeroing run
    w_px, h_px, ts = 64, 48, 16
    tw, th = w_px // ts, h_px // ts

    m2d = jnp.asarray(rng.uniform([4.0, 4.0], [w_px - 4.0, h_px - 4.0], (1, n, 2)), jnp.float32)
    depths = jnp.asarray(rng.uniform(1.0, 10.0, (1, n)), jnp.float32)
    con = jnp.asarray(
        np.stack(
            [
                rng.uniform(0.01, 0.08, (1, n)),
                rng.uniform(-0.005, 0.005, (1, n)),
                rng.uniform(0.01, 0.08, (1, n)),
            ],
            axis=-1,
        ),
        jnp.float32,
    )
    opa = jnp.asarray(rng.uniform(0.02, 0.25, (1, n)), jnp.float32)
    col = jnp.asarray(rng.uniform(0.0, 1.0, (1, n, 3)), jnp.float32)
    # Clamp some channels to exact 0.0 to verify mask_sh_grad gating on balanced warps
    col = col.at[0, ::3, 0].set(0.0).at[0, 1::3, 1].set(0.0).at[0, 2::3, 2].set(0.0)
    rad = jnp.full((1, n, 2), 32, dtype=jnp.int32)
    rad = rad.at[0, -17:].set(0)  # invisible tail

    _, isect_ids, fids, pc = isect_tiles_pallas(
        m2d,
        rad,
        depths,
        ts,
        tw,
        th,
        conics=con,
        opacities=opa,
        max_isects=32_768,
        skip_tail=True,
        return_pair_count=True,
    )
    offs = isect_offset_encode_pallas(isect_ids, 1, tw, th, pair_count=pc)
    vis_ids = jnp.arange(n, dtype=jnp.int32)
    vis_cnt = jnp.array([n], dtype=jnp.int32)
    v_rgb = jnp.asarray(rng.standard_normal((1, h_px, w_px, 3)), jnp.float32)
    car = jnp.zeros_like(m2d)

    def _run(use_scalar_back: bool):
        def _fwd(m, c, cl, o, cr):
            rgb, _ = rasterize_3dgs_pallas(
                m,
                c,
                cl,
                o,
                w_px,
                h_px,
                ts,
                offs,
                fids,
                absgrad=True,
                absgrad_carrier=cr,
                pair_count=pc,
                has_alpha_grad=False,
                compact_vis=(vis_ids, vis_cnt) if use_scalar_back else None,
                radii=rad if use_scalar_back else None,
                skip_invisible_zero=use_scalar_back,
                mask_sh_grad=use_scalar_back,
            )
            return rgb

        rgb, vjp_fn = jax.vjp(_fwd, m2d, con, col, opa, car)
        return rgb, vjp_fn(v_rgb)

    rgb_sb, grads_sb = jax.jit(lambda: _run(True))()
    rgb_ref, grads_ref = jax.jit(lambda: _run(False))()
    np.testing.assert_allclose(np.asarray(rgb_sb), np.asarray(rgb_ref), rtol=1e-5, atol=1e-5)
    # Compare means2d, conics, opacities, and absgrad (colors masked where col == 0 in scalar_back)
    for idx_g in (0, 1, 3, 4):
        np.testing.assert_allclose(
            np.asarray(grads_sb[idx_g]), np.asarray(grads_ref[idx_g]), rtol=5e-4, atol=2e-4
        )
    expected_gcol = jnp.where(col > 0.0, grads_ref[2], 0.0)
    np.testing.assert_allclose(
        np.asarray(grads_sb[2]), np.asarray(expected_gcol), rtol=5e-4, atol=2e-4
    )


@pytest.mark.gpu
@pytest.mark.pallas
def test_rasterize_3dgs_halfwarp_4x4_and_topbot_8x4_parity():
    """4x4 half-warp fwd (+ Split-K) and Top/Bot 8x4 bwd match pure-JAX reference."""
    from splatax._src.pallas.isect import isect_offset_encode_pallas, isect_tiles_pallas
    from splatax._src.pallas.rasterize import rasterize_3dgs_pallas
    from splatax._src.pure_jax.rasterize import _rasterize_to_pixels

    ts = 16
    # Non-multiple-of-16 dims (53x41) exercise partial OOB 4x4 half-warps, empty tiles,
    # and dense (>128/tile) Split-K checkpoints in both AoS (cdim=3,4) and non-RGB modes.
    configs = [
        (53, 41, 3, False, False, False, False),
        (53, 41, 3, True, True, True, True),
        (53, 41, 4, True, False, True, False),
    ]
    for cfg_i, (w_px, h_px, cdim, has_bg, has_mask, has_alpha_grad, absgrad) in enumerate(configs):
        rng = np.random.default_rng(1200 + cfg_i)
        tw, th = (w_px + ts - 1) // ts, (h_px + ts - 1) // ts
        n = 320
        # Place all Gaussians in x >= 20 so tile column 0 is completely empty (empty-tile barrier test)
        # while tiles in x >= 20 exceed _BWD_SPLIT_STRIDE=128 (Split-K half_warp_4x4 test).
        m2d = jnp.asarray(
            rng.uniform([20.0, 2.0], [w_px - 1.0, h_px - 1.0], (1, n, 2)), jnp.float32
        )
        depths = jnp.asarray(rng.uniform(1.0, 10.0, (1, n)), jnp.float32)
        con = jnp.asarray(
            np.stack(
                [
                    rng.uniform(0.015, 0.08, (1, n)),
                    rng.uniform(-0.005, 0.005, (1, n)),
                    rng.uniform(0.015, 0.08, (1, n)),
                ],
                axis=-1,
            ),
            jnp.float32,
        )
        opa = jnp.asarray(rng.uniform(0.02, 0.25, (1, n)), jnp.float32)
        col = jnp.asarray(rng.uniform(0.05, 1.0, (1, n, cdim)), jnp.float32)
        rad = jnp.full((1, n, 2), 28, dtype=jnp.int32)
        bg = jnp.asarray(rng.uniform(0.0, 1.0, (1, cdim)), jnp.float32) if has_bg else None
        msk = (
            jnp.asarray(rng.uniform(0.0, 1.0, (1, th, tw)) > 0.25, jnp.bool_) if has_mask else None
        )

        _, isect_ids, fids, pc = isect_tiles_pallas(
            m2d,
            rad,
            depths,
            ts,
            tw,
            th,
            conics=con,
            opacities=opa,
            max_isects=32_768,
            skip_tail=True,
            return_pair_count=True,
        )
        offs = isect_offset_encode_pallas(isect_ids, 1, tw, th, pair_count=pc)
        v_rgb = jnp.asarray(rng.standard_normal((1, h_px, w_px, cdim)), jnp.float32)
        v_alp = (
            jnp.asarray(rng.standard_normal((1, h_px, w_px, 1)), jnp.float32)
            if has_alpha_grad
            else jnp.zeros((1, h_px, w_px, 1), jnp.float32)
        )
        car = jnp.zeros_like(m2d)

        def _pallas_vjp(m, c, cl, o, b, cr):
            def _f(m_, c_, cl_, o_, b_, cr_):
                return rasterize_3dgs_pallas(
                    m_,
                    c_,
                    cl_,
                    o_,
                    w_px,
                    h_px,
                    ts,
                    offs,
                    fids,
                    backgrounds=b_ if has_bg else None,
                    masks=msk,
                    absgrad=absgrad,
                    absgrad_carrier=cr_ if absgrad else None,
                    pair_count=pc,
                    has_alpha_grad=has_alpha_grad,
                    radii=rad,
                    skip_invisible_zero=not absgrad,
                )

            out, vjp_fn = jax.vjp(_f, m, c, cl, o, b, cr)
            return out, vjp_fn((v_rgb, v_alp))

        fids_trim = fids[: int(pc[0])]

        def _jax_vjp(m, c, cl, o, b, cr):
            def _f(m_, c_, cl_, o_, b_, cr_):
                return _rasterize_to_pixels(
                    m_,
                    c_,
                    cl_,
                    o_,
                    w_px,
                    h_px,
                    ts,
                    offs,
                    fids_trim,
                    backgrounds=b_ if has_bg else None,
                    masks=msk,
                    absgrad=absgrad,
                    absgrad_carrier=cr_ if absgrad else None,
                )

            out, vjp_fn = jax.vjp(_f, m, c, cl, o, b, cr)
            return out, vjp_fn((v_rgb, v_alp))

        bg_arg = bg if bg is not None else jnp.zeros((1, cdim), jnp.float32)
        (p_rgb, p_alp), p_grads = jax.jit(_pallas_vjp)(m2d, con, col, opa, bg_arg, car)
        (j_rgb, j_alp), j_grads = jax.jit(_jax_vjp)(m2d, con, col, opa, bg_arg, car)
        np.testing.assert_allclose(np.asarray(p_rgb), np.asarray(j_rgb), rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(np.asarray(p_alp), np.asarray(j_alp), rtol=2e-4, atol=2e-4)
        check_idxs = [0, 1, 2, 3]
        if has_bg:
            check_idxs.append(4)
        if absgrad:
            check_idxs.append(5)
        for idx_g in check_idxs:
            np.testing.assert_allclose(
                np.asarray(p_grads[idx_g]), np.asarray(j_grads[idx_g]), rtol=2e-3, atol=5e-4
            )


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_pallas_2dgs_fused_bwd_splitk_and_partial_cotangents(monkeypatch: pytest.MonkeyPatch):
    """2DGS fused backward matches CuTe on Split-K and zero normal/alpha cotangents."""
    import splatax._src.pallas.rasterize_2dgs as r2d
    from splatax._src.cute.rasterize_2dgs import rasterize_2dgs_cute
    from splatax._src.ops.intersection import encode_tile_offsets, intersect_tiles

    ts, h_px, w_px, cdim = 16, 48, 64, 4
    tw, th = w_px // ts, h_px // ts
    rng = np.random.default_rng(1203)

    def _make_scene(m_cnt: int, rad_val: int):
        m2_np = np.stack(
            [rng.uniform(0, w_px, (1, m_cnt)), rng.uniform(0, h_px, (1, m_cnt))], axis=-1
        ).astype(np.float32)
        ang = rng.uniform(0.0, 2.0 * np.pi, size=(1, m_cnt))
        su = rng.uniform(1.5, 5.0, size=(1, m_cnt))
        sv = rng.uniform(1.5, 5.0, size=(1, m_cnt))
        ca, sa = np.cos(ang), np.sin(ang)
        rt_np = np.zeros((1, m_cnt, 3, 3), dtype=np.float32)
        rt_np[..., 0, 0] = ca / su
        rt_np[..., 0, 1] = -sa / sv
        rt_np[..., 0, 2] = m2_np[..., 0]
        rt_np[..., 1, 0] = sa / su
        rt_np[..., 1, 1] = ca / sv
        rt_np[..., 1, 2] = m2_np[..., 1]
        rt_np[..., 2, 0] = rng.uniform(-0.002, 0.002, size=(1, m_cnt))
        rt_np[..., 2, 1] = rng.uniform(-0.002, 0.002, size=(1, m_cnt))
        rt_np[..., 2, 2] = 1.0
        m2d = jnp.asarray(m2_np)
        rt = jnp.asarray(rt_np)
        col = jnp.asarray(rng.uniform(0.1, 1.0, (1, m_cnt, cdim)), jnp.float32)
        opa = jnp.asarray(rng.uniform(0.05, 0.35, (1, m_cnt)), jnp.float32)
        nor = jnp.asarray(rng.normal(size=(1, m_cnt, 3)), jnp.float32)
        den = jnp.zeros((1, m_cnt, 2), jnp.float32)
        rad = jnp.full((1, m_cnt, 2), rad_val, dtype=jnp.int32)
        dep = jnp.asarray(rng.uniform(0.5, 8.0, (1, m_cnt)), jnp.float32)
        _, ids, fids, pc = intersect_tiles(m2d, rad, dep, ts, tw, th, _return_pair_count=True)
        offs = encode_tile_offsets(ids, 1, tw, th, _pair_count=pc)
        return m2d, rt, col, opa, nor, den, offs, fids, pc

    v_rgb = jnp.asarray(rng.normal(size=(1, h_px, w_px, cdim)), jnp.float32)
    v_alp_nz = jnp.asarray(rng.normal(size=(1, h_px, w_px, 1)), jnp.float32)
    v_nor_nz = jnp.asarray(rng.normal(size=(1, h_px, w_px, 3)), jnp.float32)
    v_dst_nz = jnp.asarray(rng.normal(size=(1, h_px, w_px, 1)), jnp.float32)

    # Across (distloss, absgrad, has_bg, has_normal/alpha_grad)
    m2d, rt, col, opa, nor, den, offs, fids, pc = _make_scene(m_cnt=240, rad_val=24)
    n_pairs = int(pc[0])
    assert n_pairs >= 16 * 64
    bg_val = jnp.asarray(rng.uniform(0.0, 1.0, (1, cdim)), jnp.float32)

    with monkeypatch.context() as mp:
        mp.setattr(r2d, "_BWD_SPLIT_STRIDE", 64)
        for distloss, absgrad, has_bg, has_aux in (
            (True, False, False, True),
            (True, True, True, True),
            (False, False, True, False),
            (False, True, False, False),
        ):
            assert r2d._bwd_split_max_ckpts(ts, cdim, True, n_pairs) > 0
            bg = bg_val if has_bg else jnp.zeros((1, cdim), jnp.float32)

            def _grad_fn(fn, _hbg=has_bg, _dl=distloss, _ag=absgrad, _aux=has_aux):
                def _loss(m2, r, cl, op, nr, dn, b):
                    rc, ra, rn, rs, _ = fn(
                        m2,
                        r,
                        cl,
                        op,
                        nr,
                        dn,
                        w_px,
                        h_px,
                        ts,
                        offs,
                        fids,
                        backgrounds=b if _hbg else None,
                        absgrad=_ag,
                        distloss=_dl,
                        pair_count=pc,
                        **(
                            {"skip_aux_outputs": not _aux}
                            if fn is r2d.rasterize_2dgs_pallas
                            else {}
                        ),
                    )
                    loss = jnp.sum(rc * v_rgb)
                    if _aux:
                        loss = loss + jnp.sum(ra * v_alp_nz) + jnp.sum(rn * v_nor_nz)
                    if _dl:
                        loss = loss + jnp.sum(rs * v_dst_nz)
                    return loss

                return jax.grad(_loss, argnums=(0, 1, 2, 3, 4, 5, 6))(
                    m2d, rt, col, opa, nor, den, bg
                )

            cg = jax.jit(lambda: _grad_fn(rasterize_2dgs_cute))()
            pg = jax.jit(lambda: _grad_fn(r2d.rasterize_2dgs_pallas))()
            for idx_g, (c_g, p_g) in enumerate(zip(cg, pg, strict=True)):
                if idx_g == 6 and not has_bg:
                    continue
                if idx_g == 4 and not has_aux:
                    np.testing.assert_array_equal(np.asarray(p_g), 0.0)
                    continue
                np.testing.assert_allclose(np.asarray(p_g), np.asarray(c_g), rtol=5e-4, atol=2e-4)
