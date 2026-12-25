# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for 2DGS projection, rasterization, normals, distloss finite-diff gradients, and accumulate_2dgs."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _pallas_helpers import _backend_env
from splatax._src.ops.depth import depth_to_normal_cam
from splatax._src.ops.intersection import encode_tile_offsets, intersect_tiles
from splatax._src.ops.projection import project_2dgs
from splatax._src.ops.queries import indices_in_range_2dgs
from splatax._src.pure_jax.rasterize_2dgs import accumulate_2dgs
from splatax._src.rendering.gaussians_2d import rasterization_2dgs, rasterization_2dgs_inria_wrapper
from splatax.train._loss import fused_geometry_loss


def _make_2dgs_scene(N: int = 16, C: int = 2):
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(20), 5)
    means = jax.random.uniform(k1, (N, 3), minval=-0.8, maxval=0.8, dtype=jnp.float32)
    means = means.at[:, 2].add(3.5)
    quats = jax.random.normal(k2, (N, 4), dtype=jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jax.random.uniform(k3, (N, 3), minval=0.1, maxval=0.35, dtype=jnp.float32)
    opacities = jax.random.uniform(k4, (N,), minval=0.3, maxval=0.85, dtype=jnp.float32)
    colors = jax.random.uniform(k5, (N, 4, 3), minval=0.1, maxval=0.9, dtype=jnp.float32)
    viewmats = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32), (C, 4, 4)).copy()
    if C > 1:
        viewmats = viewmats.at[1, 0, 3].set(0.2)
    Ks = jnp.broadcast_to(
        jnp.array([[36.0, 0.0, 16.0], [0.0, 36.0, 16.0], [0.0, 0.0, 1.0]], dtype=jnp.float32),
        (C, 3, 3),
    )
    return means, quats, scales, opacities, colors, viewmats, Ks


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("render_mode", ["RGB", "RGB+D", "RGB+ED"])
def test_2dgs_forward_and_backward(packed, render_mode):
    means, quats, scales, opacities, colors, viewmats, Ks = _make_2dgs_scene(N=16, C=2)
    width, height = 32, 32
    use_dist = render_mode != "RGB"

    def loss_fn(m, q, s, o, c, g2d_car):
        (
            renders,
            alphas,
            normals,
            normals_from_depth,
            render_distort,
            render_median,
            meta,
        ) = rasterization_2dgs(
            means=m,
            quats=q,
            scales=s,
            opacities=o,
            colors=c,
            viewmats=viewmats,
            Ks=Ks,
            width=width,
            height=height,
            sh_degree=1,
            packed=packed,
            distloss=use_dist,
            depth_mode="expected",
            render_mode=render_mode,
            gradient_2dgs_carrier=g2d_car,
        )
        loss = jnp.sum(renders**2) + jnp.sum(alphas**2) + jnp.sum(normals**2)
        if render_distort is not None:
            loss = loss + jnp.sum(render_distort)
        return loss, (
            renders,
            alphas,
            normals,
            normals_from_depth,
            render_distort,
            render_median,
            meta,
        )

    g2d_car = jnp.zeros((2, 16, 2), dtype=jnp.float32) if not packed else None
    (loss, outs), grads = jax.value_and_grad(
        loss_fn, argnums=(0, 1, 2, 3, 4, 5), has_aux=True, allow_int=True
    )(means, quats, scales, opacities, colors, g2d_car)

    _renders, alphas, normals, normals_from_depth, render_distort, render_median, _ = outs
    assert jnp.isfinite(loss)
    assert alphas.shape == (2, height, width, 1)
    assert normals.shape == (2, height, width, 3)
    assert render_median.shape == (2, height, width, 1)
    if use_dist:
        assert render_distort.shape == (2, height, width, 1)
        assert normals_from_depth.shape == (2, height, width, 3)
    for g in grads[:5]:
        assert jnp.all(jnp.isfinite(g))
    if not packed:
        assert grads[5].shape == (2, 16, 2)
        assert jnp.all(jnp.isfinite(grads[5]))


def _rotated_view_2dgs():
    """One scene and a world-to-camera rotation about all three axes (scene still in view)."""
    means, quats, scales, opacities, colors, _, Ks = _make_2dgs_scene(N=16, C=1)
    a, b = 0.6, 0.15
    rz = jnp.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    rx = jnp.array([[1.0, 0.0, 0.0], [0.0, np.cos(b), -np.sin(b)], [0.0, np.sin(b), np.cos(b)]])
    viewmats = jnp.eye(4, dtype=jnp.float32).at[:3, :3].set((rz @ rx).astype(jnp.float32))[None]
    kw = dict(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=32,
        height=32,
        sh_degree=1,
        distloss=True,
        render_mode="RGB+ED",
    )
    return kw, viewmats[0, :3, :3]


def test_2dgs_camera_space_normals_and_raw_depth():
    """The Trainer's flags give camera-space normals and the raw (alpha-weighted) depth."""
    kw, rot = _rotated_view_2dgs()
    ref = rasterization_2dgs(**kw)
    cam = rasterization_2dgs(**kw, _camera_space_normals=True)
    raw = rasterization_2dgs(**kw, _camera_space_normals=True, _skip_depth_normal=True)
    to_cam = lambda n: jnp.einsum(  # noqa: E731
        "ij,...j->...i", rot, n, precision=jax.lax.Precision.HIGHEST
    )
    assert float(jnp.max(jnp.abs(ref[2]))) > 0.1
    np.testing.assert_allclose(cam[2], to_cam(ref[2]), atol=2e-6)
    np.testing.assert_allclose(cam[3], to_cam(ref[3]), atol=1e-4)
    np.testing.assert_array_equal(cam[0], ref[0])
    assert raw[3] is None
    np.testing.assert_array_equal(raw[0][..., :3], ref[0][..., :3])
    np.testing.assert_allclose(raw[0][..., 3:], ref[0][..., 3:] * ref[1], rtol=1e-6, atol=1e-6)


def test_2dgs_normal_loss_same_in_camera_and_world_space():
    """The Trainer renders camera-space normals. The loss equals the one in world space."""
    kw, _ = _rotated_view_2dgs()

    def loss(means, camera_space):
        out = rasterization_2dgs(**kw | {"means": means}, _camera_space_normals=camera_space)
        alpha = jax.lax.stop_gradient(out[1].reshape(*out[3].shape[:-1], 1))
        return jnp.mean(1.0 - jnp.sum(out[2] * out[3] * alpha, axis=-1))

    l_cam, g_cam = jax.value_and_grad(loss)(kw["means"], True)
    l_world, g_world = jax.value_and_grad(loss)(kw["means"], False)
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


def test_2dgs_distloss_finite_difference_grad():
    means, quats, scales, opacities, colors, viewmats, Ks = _make_2dgs_scene(N=6, C=1)
    width, height = 16, 16
    rgb = colors[:, 0, :]

    def dist_only(o):
        _, _, _, _, dist, _, _ = rasterization_2dgs(
            means=means,
            quats=quats,
            scales=scales,
            opacities=o,
            colors=rgb,
            viewmats=viewmats,
            Ks=Ks,
            width=width,
            height=height,
            sh_degree=None,
            render_mode="RGB+ED",
            distloss=True,
        )
        return jnp.sum(dist)

    g_ad = jax.grad(dist_only)(opacities)
    eps = 1e-3
    g_fd = []
    for i in range(opacities.shape[0]):
        e = jnp.zeros_like(opacities).at[i].set(eps)
        g_fd.append((dist_only(opacities + e) - dist_only(opacities - e)) / (2 * eps))
    g_fd = jnp.stack(g_fd)
    assert jnp.allclose(g_ad, g_fd, atol=2e-2, rtol=5e-2)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "backend",
    [
        "jax",
        pytest.param("cute", marks=[pytest.mark.gpu, pytest.mark.cute]),
        pytest.param("pallas", marks=[pytest.mark.gpu, pytest.mark.pallas]),
    ],
)
def test_2dgs_median_depth_gradient_goes_to_the_median_surfel(backend, packed):
    means, quats, scales, opacities, colors, viewmats, Ks = _make_2dgs_scene(N=24, C=2)
    means = means.at[0].set(jnp.array([0.0, 0.0, -2.0]))  # behind the cameras
    weights = np.random.default_rng(0).normal(size=(2, 48, 64, 1)).astype(np.float32)

    def median(means, viewmats):
        return rasterization_2dgs(
            means,
            quats,
            scales,
            opacities,
            colors[:, 0],
            viewmats,
            Ks,
            64,
            48,
            render_mode="RGB+ED",
            packed=packed,
        )[5]

    with _backend_env(backend):
        depth = np.asarray(median(means, viewmats))
        g_means, g_views = jax.grad(lambda *a: jnp.sum(weights * median(*a)), argnums=(0, 1))(
            means, viewmats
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
        scene = [jnp.asarray(np.asarray(x), jnp.float64) for x in _make_2dgs_scene(N=16, C=1)]
        rng = np.random.default_rng(0)
        weights, step = rng.normal(size=(32, 32, 3)), 1e-7 * rng.normal(size=(16, 3))

        def loss(means):
            _, quats, scales, opacities, colors, viewmats, Ks = scene
            normals = rasterization_2dgs(
                means,
                quats,
                scales,
                opacities,
                colors[:, 0],
                viewmats,
                Ks,
                32,
                32,
                render_mode="RGB+ED",
                depth_mode="median",
            )[3]
            return jnp.sum(weights * normals)

        got = jnp.sum(jax.grad(loss)(scene[0]) * step)
        want = (loss(scene[0] + step) - loss(scene[0] - step)) / 2
        assert abs(want) > 1e-7
        np.testing.assert_allclose(got, want, rtol=1e-4)


def test_2dgs_accumulate_and_inria_wrapper():
    means, quats, scales, opacities, colors, viewmats, Ks = _make_2dgs_scene(N=10, C=1)
    width, height = 24, 24
    radii, means2d, depths, ray_transforms, normals = project_2dgs(
        means, quats, scales, viewmats, Ks, width, height
    )
    assert ray_transforms.shape == (1, 10, 3, 3)
    assert normals.shape == (1, 10, 3)

    t_w, t_h = (width + 15) // 16, (height + 15) // 16
    _, isect_ids, flatten_ids = intersect_tiles(means2d, radii, depths, 16, t_w, t_h)
    offsets = encode_tile_offsets(isect_ids, 1, t_w, t_h)
    g_ids, px_ids, im_ids = indices_in_range_2dgs(
        0,
        5,
        jnp.ones((1, height, width), dtype=jnp.float32),
        means2d,
        ray_transforms,
        opacities[None],
        width,
        height,
        16,
        offsets,
        flatten_ids,
    )
    acc_c, acc_a, acc_n = accumulate_2dgs(
        means2d,
        ray_transforms,
        opacities[None],
        colors[:, 0, :][None],
        normals,
        g_ids,
        px_ids,
        im_ids,
        width,
        height,
    )
    assert acc_c.shape == (1, height, width, 3)
    assert acc_a.shape == (1, height, width, 1)
    assert acc_n.shape == (1, height, width, 3)

    outs = rasterization_2dgs_inria_wrapper(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        sh_degree=1,
    )
    assert len(outs) == 7
    assert outs[0].shape == (1, height, width, 3)


@pytest.mark.gpu
def test_2dgs_sparse_fwd_split_planner_and_parity():
    """Sparse Split-K 2DGS forward splits outlier depth tiles within the transmittance bound."""
    import numpy as np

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
    meta, _, _, flag = _plan_fwd_split_2dgs(
        offs, pc, to, total_tiles=256, n_isects=tot, has_pair_count=True, fwd_seg=512
    )
    assert tuple(map(int, np.asarray(meta))) == (3, 16)
    assert set(np.nonzero(np.asarray(flag))[0].tolist()) == {17, 99, 203}

    meta_cap, _, _, flag_cap = _plan_fwd_split_2dgs(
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
    vm = jnp.eye(4, dtype=jnp.float32)[None]
    K = jnp.array([[[260.0, 0.0, 130.0], [0.0, 260.0, 125.0], [0.0, 0.0, 1.0]]], jnp.float32)
    bg = jnp.array([[0.2, 0.4, 0.7]], jnp.float32)

    def _loss(m, q, s, o, c, skip):
        rc, ra, *_ = rasterization_2dgs(
            m,
            q,
            s,
            o,
            c,
            vm,
            K,
            260,
            250,
            backgrounds=bg,
            render_mode="RGB",
            _skip_aux_outputs=skip,
        )
        return jnp.sum(rc * rc) + 0.1 * jnp.sum(ra), (rc, ra)

    (_, (rc_ref, ra_ref)), g_ref = jax.jit(
        jax.value_and_grad(lambda *a: _loss(*a, False), argnums=(0, 1, 2, 3, 4), has_aux=True)
    )(means, quats, scales, opas, cols)
    (_, (rc_sp, ra_sp)), g_sp = jax.jit(
        jax.value_and_grad(lambda *a: _loss(*a, True), argnums=(0, 1, 2, 3, 4), has_aux=True)
    )(means, quats, scales, opas, cols)
    assert float(jnp.max(jnp.abs(rc_ref - rc_sp))) < 2e-4
    assert float(jnp.max(jnp.abs(ra_ref - ra_sp))) < 2e-4
    for a, b in zip(g_ref, g_sp, strict=True):
        assert float(jnp.linalg.norm(a - b) / jnp.maximum(jnp.linalg.norm(a), 1e-8)) < 5e-4

    # Aux + distortion loss forward/backward parity with _skip_median=True
    def _loss_aux(m, q, s, o, c, skip_med):
        rc, ra, rn, _, rdist, _, _ = rasterization_2dgs(
            m,
            q,
            s,
            o,
            c,
            vm,
            K,
            260,
            250,
            backgrounds=bg,
            render_mode="RGB+ED",
            distloss=True,
            _skip_median=skip_med,
        )
        loss = jnp.sum(rc * rc) + 0.1 * jnp.sum(ra) + 0.25 * jnp.sum(rn * rn) + 1.5 * jnp.sum(rdist)
        return loss, (rc, ra, rn, rdist)

    (_, aux_ref), ga_ref = jax.jit(
        jax.value_and_grad(lambda *a: _loss_aux(*a, False), argnums=(0, 1, 2, 3, 4), has_aux=True)
    )(means, quats, scales, opas, cols)
    (_, aux_sp), ga_sp = jax.jit(
        jax.value_and_grad(lambda *a: _loss_aux(*a, True), argnums=(0, 1, 2, 3, 4), has_aux=True)
    )(means, quats, scales, opas, cols)
    assert float(jnp.max(jnp.abs(aux_ref[0] - aux_sp[0]))) < 5e-4
    assert float(jnp.max(jnp.abs(aux_ref[1] - aux_sp[1]))) < 2e-4
    assert (
        float(
            jnp.linalg.norm(aux_ref[2] - aux_sp[2]) / jnp.maximum(jnp.linalg.norm(aux_ref[2]), 1e-8)
        )
        < 2e-4
    )
    assert (
        float(
            jnp.linalg.norm(aux_ref[3] - aux_sp[3]) / jnp.maximum(jnp.linalg.norm(aux_ref[3]), 1e-8)
        )
        < 6e-4
    )
    for a, b in zip(ga_ref, ga_sp, strict=True):
        assert float(jnp.linalg.norm(a - b) / jnp.maximum(jnp.linalg.norm(a), 1e-8)) < 5e-4

    # Inference (save_bwd_state=False) parity and exact median-depth gate
    ev_ref = jax.jit(
        lambda: rasterization_2dgs(
            means, quats, scales, opas, cols, vm, K, 260, 250, backgrounds=bg, render_mode="RGB"
        )[:2]
    )()
    ev_sp = jax.jit(
        lambda: rasterization_2dgs(
            means,
            quats,
            scales,
            opas,
            cols,
            vm,
            K,
            260,
            250,
            backgrounds=bg,
            render_mode="RGB",
            _skip_aux_outputs=True,
        )[:2]
    )()
    assert float(jnp.max(jnp.abs(ev_ref[0] - ev_sp[0]))) < 2e-4
    assert float(jnp.max(jnp.abs(ev_ref[1] - ev_sp[1]))) < 2e-4
    med_ref = jax.jit(
        lambda: rasterization_2dgs(
            means,
            quats,
            scales,
            opas,
            cols,
            vm,
            K,
            260,
            250,
            render_mode="RGB+D",
            depth_mode="median",
            _skip_median=False,
        )[5]
    )()
    med_chk = jax.jit(
        lambda: rasterization_2dgs(
            means,
            quats,
            scales,
            opas,
            cols,
            vm,
            K,
            260,
            250,
            render_mode="RGB+D",
            depth_mode="median",
            _skip_median=True,
        )[5]
    )()
    np.testing.assert_array_equal(np.asarray(med_ref), np.asarray(med_chk))
