# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for 2DGS: images, normals, median depth, distortion, and lists of contributions."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _pallas_helpers import _backend_env, _rel_l2
from splatax import ActivatedGaussians, Cameras, RenderConfig, ops, render
from splatax._src.ops.depth import depth_to_normal_cam
from splatax.rendering._common import StepOptions
from splatax.rendering._gaussians_2d import render_2d
from splatax.train._loss import fused_geometry_loss


def _make_scene(N: int = 16, C: int = 2, size=(32, 32)):
    """Gaussians with spherical harmonics of degree 1, one color for each, and cameras."""
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(20), 5)
    means = jax.random.uniform(k1, (N, 3), minval=-0.8, maxval=0.8, dtype=jnp.float32)
    coeffs = jax.random.uniform(k5, (N, 4, 3), minval=0.1, maxval=0.9, dtype=jnp.float32)
    gaussians = ActivatedGaussians(
        means=means.at[:, 2].add(3.5),
        quats=jax.random.normal(k2, (N, 4), dtype=jnp.float32),
        scales=jax.random.uniform(k3, (N, 3), minval=0.1, maxval=0.35, dtype=jnp.float32),
        opacities=jax.random.uniform(k4, (N,), minval=0.3, maxval=0.85, dtype=jnp.float32),
        sh0=coeffs[:, :1],
        shN=coeffs[:, 1:],
    )
    viewmats = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32), (C, 4, 4)).copy()
    if C > 1:
        viewmats = viewmats.at[1, 0, 3].set(0.2)
    K = jnp.array([[36.0, 0.0, 16.0], [0.0, 36.0, 16.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)
    return gaussians, coeffs[:, 0], Cameras(viewmats, jnp.broadcast_to(K, (C, 3, 3)), *size)


@pytest.mark.parametrize("depth", [None, "accumulated", "expected"])
def test_2dgs_forward_and_backward(depth):
    gaussians, _, cameras = _make_scene()
    config = RenderConfig(
        method="2dgs", depth=depth, normals=True, median_depth=True, distortion=depth is not None
    )

    def loss_fn(gaussians, perturbation):
        out = render(gaussians, cameras, config, means2d_perturbation=perturbation)
        images = [out.rgb, out.alpha, out.normals, out.median_depth]
        images += [] if depth is None else [out.depth, out.distortion]
        return sum(jnp.sum(image**2) for image in images), out

    (loss, out), grads = jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(
        gaussians, jnp.zeros((2, 16, 2))
    )
    assert jnp.isfinite(loss)
    for name, channels in (("rgb", 3), ("alpha", 1), ("normals", 3), ("median_depth", 1)):
        assert getattr(out, name).shape == (2, 32, 32, channels)
    for image in (out.depth, out.distortion):
        assert image is None if depth is None else image.shape == (2, 32, 32, 1)
    for grad in jax.tree.leaves(grads):
        assert jnp.all(jnp.isfinite(grad)) and jnp.any(grad)
    # Nothing depends on the third scale.
    assert not jnp.any(grads[0].scales[:, 2]) and jnp.all(jnp.any(grads[1], axis=(0, 1)))


def _rotated_view():
    """One scene and a camera rotated about all three axes, which still sees the scene."""
    gaussians, _, cameras = _make_scene(C=1)
    a, b = 0.6, 0.15
    rz = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(b), -np.sin(b)], [0.0, np.sin(b), np.cos(b)]])
    rotation = jnp.asarray(rz @ rx, dtype=jnp.float32)
    viewmats = jnp.eye(4, dtype=jnp.float32).at[:3, :3].set(rotation)[None]
    config = RenderConfig(method="2dgs", depth="expected", normals=True, distortion=True)
    return gaussians, cameras.replace(viewmats=viewmats), config, rotation


def test_2dgs_camera_space_normals_and_raw_depth():
    """The training step gets camera-space normals and the accumulated depth."""
    gaussians, cameras, config, rotation = _rotated_view()
    ref = render(gaussians, cameras, config)
    ref_depth_normals = ops.depth_to_normals(ref.depth, cameras)
    options = StepOptions(camera_space_normals=True, depth_normals=True)
    cam = render_2d(gaussians, cameras, config, options=options)
    raw = render_2d(
        gaussians, cameras, config, options=StepOptions(camera_space_normals=True, raw_depth=True)
    )
    to_cam = lambda n: jnp.einsum(  # noqa: E731
        "ij,...j->...i", rotation, n, precision=jax.lax.Precision.HIGHEST
    )
    assert float(jnp.max(jnp.abs(ref.normals))) > 0.1
    np.testing.assert_allclose(cam.normals, to_cam(ref.normals), atol=2e-6)
    np.testing.assert_allclose(cam.depth_normals, to_cam(ref_depth_normals), atol=2e-4)
    np.testing.assert_allclose(cam.image[..., :3], ref.rgb, atol=1e-6)
    np.testing.assert_allclose(cam.image[..., 3:], ref.depth, rtol=2e-5)
    assert raw.depth_normals is None
    np.testing.assert_array_equal(raw.image[..., :3], cam.image[..., :3])
    np.testing.assert_allclose(raw.image[..., 3:], ref.depth * ref.alpha, rtol=2e-5, atol=1e-6)


def test_2dgs_normal_loss_same_in_camera_and_world_space():
    """The training step compares normals in camera space. The loss equals that in world space."""
    gaussians, cameras, config, _ = _rotated_view()

    def loss(means, camera_space):
        moved = gaussians.replace(means=means)
        if camera_space:
            options = StepOptions(camera_space_normals=True, depth_normals=True)
            out = render_2d(moved, cameras, config, options=options)
            depth_normals = out.depth_normals
        else:
            out = render(moved, cameras, config)
            depth_normals = ops.depth_to_normals(out.depth, cameras)
        alpha = jax.lax.stop_gradient(out.alpha)
        return jnp.mean(1.0 - jnp.sum(out.normals * depth_normals * alpha, axis=-1))

    l_cam, g_cam = jax.value_and_grad(loss)(gaussians.means, True)
    l_world, g_world = jax.value_and_grad(loss)(gaussians.means, False)
    np.testing.assert_allclose(l_cam, l_world, rtol=1e-5)
    np.testing.assert_allclose(g_cam, g_world, atol=2e-4 * float(jnp.abs(g_world).max()))


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cute", marks=pytest.mark.cute),
        pytest.param("pallas", marks=pytest.mark.pallas),
    ],
)
@pytest.mark.parametrize("expected", [True, False])
@pytest.mark.parametrize("size", [(37, 53), (40, 96), (8, 32), (3, 3), (2, 65)])
def test_fused_geometry_loss_matches_autodiff(backend, expected, size):
    """The kernels give the loss and every gradient of the formula they replace."""
    height, width = size
    rng = np.random.default_rng(height * width)
    alphas = rng.uniform(0.1, 1.0, (1, height, width, 1))
    alphas[:, : height // 3, : width // 3] = 0.0  # nothing was hit here
    raw = np.concatenate(
        [rng.uniform(size=(1, height, width, 3)), alphas * rng.uniform(2.0, 2.2, alphas.shape)], -1
    )
    args = tuple(
        jnp.asarray(x, dtype=jnp.float32)
        for x in (
            raw,
            alphas,
            rng.normal(size=(1, height, width, 3)),
            rng.uniform(size=alphas.shape),
        )
    )
    Ks = jnp.array([[[60.0, 0, width / 2 + 1], [0, 55.0, height / 2 - 1], [0, 0, 1]]], jnp.float32)

    def reference(raw, alphas, normals, distort, w_n, w_d):
        depth = raw[..., 3:] / jnp.maximum(alphas, 1e-10) if expected else raw[..., 3:]
        n_depth = depth_to_normal_cam(depth, Ks) * jax.lax.stop_gradient(alphas)
        return w_n * jnp.mean(1.0 - jnp.sum(normals * n_depth, -1)) + w_d * jnp.mean(distort)

    def fused(raw, alphas, normals, distort, w_n, w_d):
        return fused_geometry_loss(
            raw, alphas, normals, distort, Ks, jnp.stack([w_n, w_d]), expected, backend
        )

    covered = alphas > 0
    for weights in ((0.05, 0.01), (0.05, 0.0), (0.0, 0.01)):
        w = tuple(map(jnp.float32, weights))
        l_ref, g_ref = jax.value_and_grad(reference, argnums=(0, 1, 2, 3))(*args, *w)
        l_fused, g_fused = jax.jit(jax.value_and_grad(fused, argnums=(0, 1, 2, 3)))(*args, *w)
        np.testing.assert_allclose(l_fused, l_ref, rtol=2e-6)
        for ref, got in zip(g_ref, g_fused, strict=True):
            # No surfel receives the gradient of a pixel that nothing covers.
            ref, got = np.where(covered, ref, 0.0), np.where(covered, got, 0.0)
            np.testing.assert_allclose(got, ref, atol=2e-5 * np.abs(ref).max())


def test_2dgs_distortion_gradient_matches_finite_differences():
    gaussians, colors, cameras = _make_scene(N=6, C=1, size=(16, 16))
    config = RenderConfig(method="2dgs", distortion=True)

    def loss(opacities):
        changed = gaussians.replace(opacities=opacities)
        return jnp.sum(render(changed, cameras, config, colors=colors).distortion)

    got, eps = jax.grad(loss)(gaussians.opacities), 1e-3
    steps = eps * jnp.eye(6)
    want = [(loss(gaussians.opacities + d) - loss(gaussians.opacities - d)) / 2 for d in steps]
    assert jnp.any(got)
    np.testing.assert_allclose(got, jnp.stack(want) / eps, atol=2e-2, rtol=5e-2)


@pytest.mark.parametrize(
    "backend",
    [
        "jax",
        pytest.param("cute", marks=[pytest.mark.gpu, pytest.mark.cute]),
        pytest.param("pallas", marks=[pytest.mark.gpu, pytest.mark.pallas]),
    ],
)
def test_2dgs_median_depth_gradient_goes_to_the_median_surfel(backend):
    gaussians, colors, cameras = _make_scene(N=24, C=2, size=(64, 48))
    means = gaussians.means.at[0].set(jnp.array([0.0, 0.0, -2.0]))  # behind the cameras
    weights = np.random.default_rng(0).normal(size=(2, 48, 64, 1)).astype(np.float32)
    config = RenderConfig(method="2dgs", median_depth=True)

    def median(means, viewmats):
        moved = gaussians.replace(means=means)
        views = cameras.replace(viewmats=viewmats)
        return render(moved, views, config, colors=colors).median_depth

    with _backend_env(backend):
        depth = np.asarray(median(means, cameras.viewmats))
        g_means, g_views = jax.grad(lambda *a: jnp.sum(weights * median(*a)), argnums=(0, 1))(
            means, cameras.viewmats
        )
    # The cameras look along +z from z = 0, so the depth of a surfel is its z.
    hit = depth == np.asarray(means[:, 2])
    assert 0.2 < hit.any(-1).mean() < 0.9 and np.sum(hit.any((0, 1, 2))) > 10
    np.testing.assert_allclose(g_means[:, 2], (weights * hit).sum((0, 1, 2)), atol=1e-3)
    np.testing.assert_allclose(g_means[:, :2], 0.0, atol=1e-3)
    want = (weights[..., 0] * hit.any(-1)).sum((1, 2))
    np.testing.assert_allclose(g_views[:, 2, 3], want, atol=1e-3)


def test_2dgs_normals_from_median_depth_match_finite_differences():
    with jax.enable_x64(True):
        to_double = lambda x: jnp.asarray(np.asarray(x), jnp.float64)  # noqa: E731
        gaussians, _, cameras = jax.tree.map(to_double, _make_scene(C=1))
        rng = np.random.default_rng(0)
        weights, step = rng.normal(size=(32, 32, 3)), 1e-7 * rng.normal(size=(16, 3))
        config = RenderConfig(method="2dgs", median_depth=True)

        def loss(means):
            out = render(gaussians.replace(means=means), cameras, config)
            return jnp.sum(weights * ops.depth_to_normals(out.median_depth, cameras))

        means = gaussians.means
        got = jnp.sum(jax.grad(loss)(means) * step)
        want = (loss(means + step) - loss(means - step)) / 2
        assert abs(want) > 1e-7
        np.testing.assert_allclose(got, want, rtol=1e-4)


def test_2dgs_contributions_composite_to_the_image():
    gaussians, colors, cameras = _make_scene(N=10, C=2, size=(24, 40))
    p = ops.project_2dgs(gaussians.means, gaussians.quats, gaussians.scales, cameras)
    assert p.ray_transforms.shape == (2, 10, 3, 3) and p.normals.shape == (2, 10, 3)
    colors, opacities = (jnp.stack([x] * 2) for x in (colors, gaussians.opacities))
    tiles = ops.intersect_tiles(p.means2d, p.radii, p.depths, 24, 40)
    want = ops.rasterize_2dgs(p.means2d, p.ray_transforms, colors, opacities, p.normals, tiles)

    surfels = p.means2d, p.ray_transforms, opacities
    ids = ops.contributions_2dgs(*surfels, tiles, jnp.ones((2, 40, 24)))
    got = ops.composite_2dgs(*surfels[:2], colors, opacities, p.normals, *ids, 24, 40)
    for image, name in zip(got, ("colors", "alpha", "normals"), strict=True):
        assert jnp.max(jnp.abs(image)) > 0.1
        np.testing.assert_allclose(image, getattr(want, name), atol=1e-3)


@pytest.mark.gpu
def test_2dgs_sparse_fwd_split_planner_and_parity():
    """Sparse Split-K 2DGS forward splits outlier depth tiles within the transmittance bound."""
    from splatax._src.backend import use_pallas
    from splatax._src.pallas._rasterize_2dgs_aux import _plan_fwd_split_2dgs
    from splatax._src.pallas._worklist import mgpu_build_tile_order_lpt

    if not use_pallas(jnp.float32):
        pytest.skip("Pallas Mosaic GPU backend unavailable")

    lens = np.full((256,), 100, dtype=np.int32)
    lens[17], lens[99], lens[203] = 3200, 2500, 1900
    offs = jnp.asarray(np.concatenate(([0], np.cumsum(lens[:-1], dtype=np.int32))), jnp.int32)
    tot = int(lens.sum())
    pc = jnp.asarray([tot], jnp.int32)
    to = mgpu_build_tile_order_lpt(
        offs, pc, n_imgs=1, th=16, tw=16, n_isects=tot, has_pair_count=True
    )
    meta, _, _, flag, _ = _plan_fwd_split_2dgs(
        offs, pc, to, total_tiles=256, n_isects=tot, has_pair_count=True, fwd_seg=512
    )
    assert tuple(map(int, np.asarray(meta))) == (3, 16)
    assert set(np.nonzero(np.asarray(flag))[0].tolist()) == {17, 99, 203}

    meta_cap, _, _, flag_cap, _ = _plan_fwd_split_2dgs(
        offs, pc, to, total_tiles=256, n_isects=tot, has_pair_count=True, fwd_seg=512, max_tasks=10
    )
    assert tuple(map(int, np.asarray(meta_cap))) == (1, 7)
    assert int(np.sum(flag_cap)) == 1

    rng = np.random.default_rng(7)
    m_c = np.stack(
        [rng.normal(0.0, 0.04, 3600), rng.normal(0.0, 0.04, 3600), rng.uniform(2.0, 5.0, 3600)],
        axis=-1,
    ).astype(np.float32)
    m_b = np.stack(
        [rng.uniform(-1.5, 1.5, 2000), rng.uniform(-1.5, 1.5, 2000), rng.uniform(2.0, 5.0, 2000)],
        axis=-1,
    ).astype(np.float32)
    means = jnp.asarray(np.concatenate([m_c, m_b], axis=0))
    quats = jnp.asarray(rng.normal(0.0, 1.0, (5600, 4)).astype(np.float32))
    scales = jnp.asarray(rng.uniform(0.05, 0.12, (5600, 3)).astype(np.float32))
    opas = jnp.asarray(rng.uniform(0.0045, 0.015, (5600,)).astype(np.float32))
    cols = jnp.asarray(rng.uniform(0.05, 0.95, (5600, 3)).astype(np.float32))
    gaussians = ActivatedGaussians(means, quats, scales, opas)
    K = jnp.array([[[260.0, 0.0, 130.0], [0.0, 260.0, 125.0], [0.0, 0.0, 1.0]]], jnp.float32)
    cameras = Cameras(jnp.eye(4, dtype=jnp.float32)[None], K, 260, 250)
    bg = jnp.array([[0.2, 0.4, 0.7]], jnp.float32)

    def outputs(gaussians, colors, config):
        return render(gaussians, cameras, config, colors=colors, background=bg)

    def loss(gaussians, colors, config):
        out = outputs(gaussians, colors, config)
        value = jnp.sum(out.rgb**2) + 0.1 * jnp.sum(out.alpha)
        if config.distortion:
            value += jnp.sum(out.depth**2) + 0.25 * jnp.sum(out.normals**2)
            value += 1.5 * jnp.sum(out.distortion)
        return value, out

    grad = jax.jit(jax.grad(loss, argnums=(0, 1), has_aux=True), static_argnums=2)
    plain = RenderConfig(method="2dgs")
    normals = RenderConfig(method="2dgs", normals=True)
    regularized = RenderConfig(method="2dgs", normals=True, depth="expected", distortion=True)
    # Without normals, and without the median depth, the kernel may split the longest tiles.
    for few, many in (
        (plain, normals),
        (regularized, dataclasses.replace(regularized, median_depth=True)),
    ):
        g_ref, ref = grad(gaussians, cols, many)
        g_got, got = grad(gaussians, cols, few)
        assert jnp.max(jnp.abs(ref.rgb - got.rgb)) < 2e-4
        assert jnp.max(jnp.abs(ref.alpha - got.alpha)) < 2e-4
        if few.distortion:
            assert jnp.max(jnp.abs(ref.depth - got.depth)) < 5e-4
            assert _rel_l2(got.normals, ref.normals) < 2e-4
            assert _rel_l2(got.distortion, ref.distortion) < 6e-4
        for a, b in zip(jax.tree.leaves(g_got), jax.tree.leaves(g_ref), strict=True):
            assert _rel_l2(a, b) < 5e-4

    # Without a gradient, the forward pass keeps no state for the backward pass.
    ref, got = (jax.jit(outputs, static_argnums=2)(gaussians, cols, c) for c in (normals, plain))
    assert jnp.max(jnp.abs(ref.rgb - got.rgb)) < 2e-4
    assert jnp.max(jnp.abs(ref.alpha - got.alpha)) < 2e-4
