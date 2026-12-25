# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for 3DGS rendering: CuTe vs JAX parity, all RenderModes, absgrad, JIT."""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from splatax import ActivatedGaussians, Cameras, RenderConfig, ops, render
from splatax._src.ops import encode_tile_offsets, intersect_tiles, project_3dgs, rasterize_3dgs


def _make_scene(N: int = 48, C: int = 2, sh_degree: int = 3, seed: int = 0, size=(64, 48)):
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(seed), 5)
    means = jax.random.uniform(k1, (N, 3), minval=-1.2, maxval=1.2, dtype=jnp.float32)
    means = means.at[:, 2].add(4.0)
    quats = jax.random.normal(k2, (N, 4), dtype=jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jax.random.uniform(k3, (N, 3), minval=0.05, maxval=0.25, dtype=jnp.float32)
    opacities = jax.random.uniform(k4, (N,), minval=0.2, maxval=0.9, dtype=jnp.float32)
    K_sh = (sh_degree + 1) ** 2
    colors = jax.random.normal(k5, (N, K_sh, 3), dtype=jnp.float32) * 0.25
    colors = colors.at[:, 0, :].add(0.5)

    viewmats = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32), (C, 4, 4)).copy()
    if C > 1:
        viewmats = viewmats.at[1, 0, 3].set(0.35)
    Ks = jnp.broadcast_to(
        jnp.array([[48.0, 0.0, 32.0], [0.0, 48.0, 24.0], [0.0, 0.0, 1.0]], dtype=jnp.float32),
        (C, 3, 3),
    )
    gaussians = ActivatedGaussians(means, quats, scales, opacities, colors[:, :1], colors[:, 1:])
    return gaussians, Cameras(viewmats, Ks, *size)


@pytest.mark.parametrize("color", [True, False])
@pytest.mark.parametrize("depth", [None, "accumulated", "expected"])
@pytest.mark.parametrize("antialiased", [False, True])
def test_render_modes_and_grads(color, depth, antialiased):
    gaussians, cameras = _make_scene(N=32, C=2, sh_degree=2)
    config = RenderConfig(sh_degree=2, color=color, depth=depth, antialiased=antialiased)
    if not color and depth is None:
        with pytest.raises(ValueError, match="Nothing to render"):
            render(gaussians, cameras, config)
        return

    def loss_fn(gaussians):
        out = render(gaussians, cameras, config)
        images = [image for image in (out.rgb, out.depth, out.alpha) if image is not None]
        return sum(jnp.sum(image**2) for image in images), out

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        (loss, out), grads = jax.value_and_grad(loss_fn, has_aux=True)(gaussians)

    assert out.rgb.shape == (2, 48, 64, 3) if color else out.rgb is None
    assert out.depth is None if depth is None else out.depth.shape == (2, 48, 64, 1)
    assert out.alpha.shape == (2, 48, 64, 1) and not out.overflow
    assert jnp.isfinite(loss)
    assert all(jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grads))


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.parametrize("absgrad", [False, True])
def test_cute_vs_jax_3dgs_parity(absgrad, monkeypatch):
    gaussians, cameras = _make_scene(N=40, C=2, sh_degree=2)
    bg = jnp.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=jnp.float32)
    config = RenderConfig(absgrad=absgrad)

    def run_backend(backend_name: str):
        monkeypatch.setenv("SPLATAX_BACKEND", backend_name)

        def loss_fn(gaussians, perturbation):
            out = render(
                gaussians, cameras, config, background=bg, means2d_perturbation=perturbation
            )
            return jnp.sum(out.rgb**2) + 0.5 * jnp.sum(out.alpha**2), (out.rgb, out.alpha)

        return jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(
            gaussians, jnp.zeros((2, 40, 2), dtype=jnp.float32)
        )

    (_, images_jax), grads_jax = run_backend("jax")
    (_, images_cute), grads_cute = run_backend("cute")
    for a, b in zip(images_cute, images_jax, strict=True):
        assert jnp.allclose(a, b, atol=2e-4, rtol=1e-3)
    for a, b in zip(jax.tree.leaves(grads_cute), jax.tree.leaves(grads_jax), strict=True):
        assert jnp.allclose(a, b, atol=2e-3, rtol=2e-2)
    if absgrad:
        assert jnp.all(grads_cute[1] >= -1e-6)


def test_sh_degrees_0_to_4():
    k1, k2 = jax.random.split(jax.random.key(7))
    means = jax.random.normal(k1, (32, 3), dtype=jnp.float32)
    cameras = Cameras(jnp.eye(4)[None], jnp.eye(3)[None], 1, 1)
    coeffs = jax.random.normal(k2, (32, 25, 3), dtype=jnp.float32)
    assert jnp.allclose(
        ops.spherical_harmonics(coeffs[:, :1], means, cameras), 0.2820948 * coeffs[None, :, 0]
    )
    for degree in range(5):
        used = coeffs[:, : (degree + 1) ** 2]
        values = ops.spherical_harmonics(used, means, cameras)
        assert values.shape == (1, 32, 3) and jnp.all(jnp.isfinite(values))
        # Higher coefficients can be given but not used, and degree 0 can be separate.
        split = coeffs[:, :1], coeffs[:, 1:]
        for given in (coeffs, split):
            limited = ops.spherical_harmonics(given, means, cameras, sh_degree=degree)
            assert jnp.allclose(limited, values, atol=1e-5)
        assert jnp.allclose(
            ops.spherical_harmonics(used, means, cameras, rgb=True),
            jnp.maximum(values + 0.5, 0.0),
            atol=1e-6,
        )


@pytest.mark.parametrize(
    "backend",
    [
        "jax",
        pytest.param("pallas", marks=[pytest.mark.gpu, pytest.mark.pallas]),
        pytest.param("cute", marks=[pytest.mark.gpu, pytest.mark.cute]),
    ],
)
@pytest.mark.parametrize("split", [False, True])
def test_sh_coefficients_of_all_shapes_are_broadcast(backend, split, monkeypatch):
    """The kernels index the coefficients themselves, so that a wrong mode reads past their end."""
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    k1, k2, k3, k4 = jax.random.split(jax.random.key(8), 4)
    batch, C, N, K = (2, 3), 2, 5, 9
    means = jax.random.normal(k1, (*batch, N, 3))
    viewmats = jnp.broadcast_to(jnp.eye(4), (*batch, C, 4, 4))
    viewmats = viewmats.at[..., :3, 3].set(jax.random.normal(k2, (*batch, C, 3)))
    cameras = Cameras(viewmats, jnp.broadcast_to(jnp.eye(3), (*batch, C, 3, 3)), 1, 1)
    weights = jax.random.normal(k3, (*batch, C, N, 3))

    def grads_and_values(coeffs):
        def loss(coeffs):
            given = (coeffs[..., :1, :], coeffs[..., 1:, :]) if split else coeffs
            values = ops.spherical_harmonics(given, means, cameras)
            return jnp.sum(values * weights), values

        return jax.grad(loss, has_aux=True)(coeffs)

    for lead in [(), (1, 1), (2, 3), (2, 1), (2, 3, 1), (2, 3, 2), (2, 1, 1), (1, 3, 2)]:
        per_camera = len(lead) == 3

        def expand(coeffs, per_camera=per_camera):
            coeffs = coeffs if per_camera else coeffs[..., None, :, :, :]
            return jnp.broadcast_to(coeffs, (*batch, C, N, K, 3))

        coeffs = jax.random.normal(k4, (*lead, N, K, 3))
        full, vjp = jax.vjp(expand, coeffs)
        want_grads, want = grads_and_values(full)
        grads, values = grads_and_values(coeffs)
        np.testing.assert_allclose(values, want, atol=1e-5, err_msg=str(lead))
        np.testing.assert_allclose(grads, vjp(want_grads)[0], atol=1e-4, err_msg=str(lead))


def test_extras_and_tile_masks():
    gaussians, cameras = _make_scene(N=24, C=1, sh_degree=1, size=(32, 32))
    extras = jax.random.uniform(jax.random.key(9), (24, 4), dtype=jnp.float32)
    out = render(gaussians, cameras, extras=extras)
    assert out.rgb.shape == (1, 32, 32, 3) and out.extras.shape == (1, 32, 32, 4)
    alone = render(gaussians, cameras, colors=extras)
    assert jnp.allclose(out.extras, alone.rgb, atol=1e-6)

    p = ops.project_3dgs(gaussians.means, gaussians.quats, gaussians.scales, cameras)
    tiles = ops.intersect_tiles(p.means2d, p.radii, p.depths, 32, 32)
    mask = jnp.ones((1, 2, 2), dtype=jnp.bool_).at[0, 0, 0].set(False)
    colors = jnp.ones((1, 24, 3), dtype=jnp.float32)
    args = p.means2d, p.conics, colors, gaussians.opacities[None], tiles
    image, _ = ops.rasterize_3dgs(*args)
    masked, _ = ops.rasterize_3dgs(*args, tile_mask=mask)
    assert jnp.any(image[0, :16, :16] > 0.0) and jnp.all(masked[0, :16, :16] == 0.0)
    assert jnp.allclose(masked[0, 16:], image[0, 16:])


def test_primitives_composite_and_jit():
    gaussians, cameras = _make_scene(N=20, C=1, sh_degree=0, size=(32, 32))
    means, quats = gaussians.means, gaussians.quats
    scales, opacities = gaussians.scales, gaussians.opacities
    covariances = ops.covariances(quats, scales)
    precisions = ops.covariances(quats, scales, inverse=True)
    assert jnp.allclose(covariances @ precisions, jnp.eye(3), atol=1e-4)
    triangles = ops.covariances(quats, scales, upper_triangle=True)
    assert jnp.allclose(triangles[:, 1], covariances[:, 0, 1])
    in_camera = ops.world_to_camera(means, covariances, cameras)
    assert [x.shape for x in in_camera] == [(1, 20, 3), (1, 20, 3, 3)]
    xy, covariances2d = ops.project_covariances(*in_camera, cameras)

    # The steps one by one give the image of the rasterizer.
    p = ops.project_3dgs(means, quats, scales, cameras)
    visible = jnp.all(p.radii > 0, axis=-1)
    assert jnp.sum(visible) > 10
    assert jnp.allclose(p.means2d[visible], xy[visible], atol=1e-3)
    conics = p.conics[visible][:, jnp.array([[0, 1], [1, 2]])]
    expected = covariances2d[visible] + 0.3 * jnp.eye(2)
    assert jnp.allclose(jnp.linalg.inv(conics), expected, rtol=1e-3, atol=1e-3)
    tiles = ops.intersect_tiles(p.means2d, p.radii, p.depths, 32, 32)
    colors = ops.spherical_harmonics(gaussians.sh0, means, cameras)
    ids = ops.contributions_3dgs(p.means2d, p.conics, opacities[None], tiles, jnp.ones((1, 32, 32)))
    rgb, alpha = ops.composite_3dgs(p.means2d, p.conics, colors, opacities[None], *ids, 32, 32)
    expected = ops.rasterize_3dgs(p.means2d, p.conics, colors, opacities[None], tiles)
    assert jnp.allclose(rgb, expected[0], atol=1e-5) and jnp.allclose(alpha, expected[1], atol=1e-5)

    # Static max_intersections under @jax.jit
    @jax.jit
    def jit_render(m, q, s, o, c):
        p = ops.project_3dgs(m, q, s, cameras)
        tiles = ops.intersect_tiles(p.means2d, p.radii, p.depths, 32, 32, max_intersections=4096)
        return ops.rasterize_3dgs(p.means2d, p.conics, c, o[None], tiles), tiles.overflow

    (rgb, alpha), overflow = jit_render(means, quats, scales, opacities, colors)
    assert not overflow
    assert jnp.allclose(rgb, expected[0], atol=1e-5) and jnp.allclose(alpha, expected[1], atol=1e-5)


@pytest.mark.parametrize("kind", ["3dgs", "2dgs"])
def test_composite_long_lists(kind):
    """Two scenes with two images each, every pixel covered by the same eight Gaussians.

    One float32 sum over all two million intersections used to get the last pixels wrong, and
    only one image per scene was returned.
    """
    B, C, N, S = 2, 2, 8, 256
    rng = np.random.default_rng(0)
    opacities = rng.uniform(0.2, 0.7, (B, C, N)).astype(np.float32)
    colors = rng.uniform(size=(B, C, N, 3)).astype(np.float32)
    image_ids, pixel_ids, local_ids = np.meshgrid(
        np.arange(B * C), np.arange(S * S), np.arange(N), indexing="ij"
    )
    lists = [
        jnp.asarray(ids.reshape(-1), dtype=jnp.int32)
        for ids in (image_ids * N + local_ids, pixel_ids, image_ids)
    ]
    if kind == "3dgs":  # a zero conic: the whole image lies at the center of the Gaussian
        geometry = (np.zeros((B, C, N, 2)), np.zeros((B, C, N, 3)))
        out = ops.composite_3dgs(*map(jnp.float32, geometry), colors, opacities, *lists, S, S)
    else:
        ray_transforms = np.broadcast_to(np.diag([1e6, 1e6, 1.0]), (B, C, N, 3, 3))
        geometry = (np.zeros((B, C, N, 2)), ray_transforms)
        normals = jnp.asarray(colors)
        out = ops.composite_2dgs(
            *map(jnp.float32, geometry), colors, opacities, normals, *lists, S, S
        )
        np.testing.assert_allclose(out[2], out[0], atol=1e-6)
    before = np.cumprod(np.concatenate([np.ones((B, C, 1)), 1 - opacities[..., :-1]], -1), -1)
    weights = opacities * before
    rgb = np.sum(weights[..., None] * colors, axis=-2)
    assert out[0].shape == (B, C, S, S, 3) and out[1].shape == (B, C, S, S, 1)
    np.testing.assert_allclose(
        out[0], np.broadcast_to(rgb[:, :, None, None], out[0].shape), atol=1e-6
    )
    np.testing.assert_allclose(
        out[1], np.broadcast_to(weights.sum(-1)[:, :, None, None, None], out[1].shape), atol=1e-6
    )


@pytest.mark.gpu
@pytest.mark.cute
def test_cute_3dgs_edge_case_parity(monkeypatch):
    import numpy as np

    from splatax._src.pure_jax.rasterize import _rasterize_to_pixels as _rasterize_to_pixels_jax

    monkeypatch.setenv("SPLATAX_BACKEND", "cute")

    def _rel_l2(a, b):
        a64 = np.asarray(a, dtype=np.float64).ravel()
        b64 = np.asarray(b, dtype=np.float64).ravel()
        denom = max(float(np.linalg.norm(b64)), 1e-8)
        return float(np.linalg.norm(a64 - b64) / denom)

    cases = [
        # (C, W, H, tile_size, cdim, absgrad, has_bg, has_mask, empty)
        (1, 64, 48, 16, 1, False, True, False, False),
        (1, 64, 48, 16, 2, True, False, True, False),
        (2, 70, 50, 16, 3, True, True, True, False),
        (1, 64, 48, 16, 4, True, True, True, False),
        (1, 64, 48, 16, 7, True, True, False, False),
        (1, 64, 48, 8, 3, True, True, True, False),
        (1, 64, 48, 4, 3, False, False, False, False),
        (1, 64, 48, 32, 3, True, True, True, False),
        (1, 64, 48, 16, 3, True, True, False, True),
    ]

    for idx, (C, width, height, ts, cdim, absgrad, has_bg, has_mask, empty) in enumerate(cases):
        gaussians, cameras = _make_scene(N=64, C=C, sh_degree=0, seed=idx)
        opacities = gaussians.opacities
        rad, means2d, depths, conics, _ = project_3dgs(
            gaussians.means,
            None,
            gaussians.quats,
            gaussians.scales,
            cameras.viewmats,
            cameras.Ks,
            width,
            height,
            opacities=opacities,
        )
        col = jax.random.uniform(
            jax.random.key(100 + idx), (C, 64, cdim), minval=0.05, maxval=0.95, dtype=jnp.float32
        )
        opa_b = jnp.broadcast_to(opacities[None], (C, 64))
        tw = (width + ts - 1) // ts
        th = (height + ts - 1) // ts
        if empty:
            offsets = jnp.zeros((C, th, tw), dtype=jnp.int32)
            flatten_ids = jnp.zeros((0,), dtype=jnp.int32)
        else:
            _, isect_ids, flatten_ids = intersect_tiles(means2d, rad, depths, ts, tw, th)
            offsets = encode_tile_offsets(isect_ids, C, tw, th)

        bg = (
            jax.random.uniform(jax.random.key(200 + idx), (C, cdim), dtype=jnp.float32)
            if has_bg
            else None
        )
        masks = (
            jax.random.uniform(jax.random.key(300 + idx), (C, th, tw), dtype=jnp.float32) > 0.25
            if has_mask
            else None
        )
        carrier = jnp.zeros_like(means2d) if absgrad else None

        def run_eval(fn):
            def loss_fn(m2d, con, c, opa, bg_in, car):
                r, a = fn(
                    m2d,
                    con,
                    c,
                    opa,
                    width,
                    height,
                    ts,
                    offsets,
                    flatten_ids,
                    backgrounds=bg_in,
                    masks=masks,
                    absgrad=absgrad,
                    absgrad_carrier=car,
                )
                return jnp.sum(r) + 0.5 * jnp.sum(a)

            argnums = (0, 1, 2, 3) + ((4,) if has_bg else ()) + ((5,) if absgrad else ())
            r, a = fn(
                means2d,
                conics,
                col,
                opa_b,
                width,
                height,
                ts,
                offsets,
                flatten_ids,
                backgrounds=bg,
                masks=masks,
                absgrad=absgrad,
                absgrad_carrier=carrier,
            )
            grads = jax.grad(loss_fn, argnums=argnums)(means2d, conics, col, opa_b, bg, carrier)
            return r, a, grads

        rc, ac, gc = jax.jit(lambda: run_eval(rasterize_3dgs))()
        rj, aj, gj = jax.jit(lambda: run_eval(_rasterize_to_pixels_jax))()
        assert _rel_l2(rc, rj) < 5e-5, f"case {idx} rgb rel_l2={_rel_l2(rc, rj)}"
        assert _rel_l2(ac, aj) < 5e-5, f"case {idx} alpha rel_l2={_rel_l2(ac, aj)}"
        for g_idx, (g_cute, g_jax) in enumerate(zip(gc, gj, strict=True)):
            err = _rel_l2(g_cute, g_jax)
            assert err < 5e-5, f"case {idx} grad[{g_idx}] rel_l2={err}"
