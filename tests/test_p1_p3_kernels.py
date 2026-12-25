# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe kernels against pure JAX: projections, harmonics, selected pixels, queries, inference."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _pallas_helpers import _backend_env as use_backend
from splatax import ActivatedGaussians, Cameras, RenderConfig, inference, ops, render
from splatax._src.backend import cute_available

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.cute,
    pytest.mark.skipif(not cute_available(), reason="CuTe GPU backend required"),
]


def _make_scene(seed: int = 10, B: int = 2, C: int = 2, N: int = 32, W: int = 64, H: int = 48):
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    means = jax.random.uniform(k1, (B, N, 3), minval=-1.0, maxval=1.0, dtype=jnp.float32)
    means = means.at[..., 2].set(
        jax.random.uniform(k2, (B, N), minval=-0.4, maxval=4.5, dtype=jnp.float32)
    )
    quats = jax.random.normal(k3, (B, N, 4), dtype=jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jax.random.uniform(k4, (B, N, 3), minval=0.06, maxval=0.2, dtype=jnp.float32)
    opas = jax.random.uniform(k5, (B, N), minval=0.05, maxval=0.85, dtype=jnp.float32)
    vm = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32), (B, C, 4, 4)).copy()
    vm = vm.at[..., 0, 3].set(jnp.linspace(-0.2, 0.2, C, dtype=jnp.float32)[None, :])
    Ks = jnp.broadcast_to(
        jnp.array([[W * 0.8, 0.0, W * 0.5], [0.0, H * 0.8, H * 0.5], [0.0, 0.0, 1.0]], jnp.float32),
        (B, C, 3, 3),
    ).copy()
    return means, quats, scales, opas, vm, Ks


def _on_both(fn, *args):
    """Results of ``fn`` with pure JAX and with CuTe."""
    results = []
    for backend in ("jax", "cute"):
        with use_backend(backend):
            results.append(fn(*args))
    return results


def _assert_close(got, want, atol: float, rtol: float = 0.0):
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        assert a.dtype == b.dtype
        a, b = np.asarray(a), np.asarray(b)
        if np.issubdtype(b.dtype, np.integer):
            np.testing.assert_array_equal(a, b)
        else:
            a, b = a.astype(np.float32), b.astype(np.float32)
            np.testing.assert_allclose(a, b, atol=atol, rtol=rtol)


@pytest.mark.parametrize("B,C", [(1, 1), (2, 3)])
@pytest.mark.parametrize("camera_model", ["pinhole", "ortho"])
@pytest.mark.parametrize("use_covars", [False, True])
def test_projection_3dgs_cute_parity(B: int, C: int, camera_model: str, use_covars: bool):
    W, H = 64, 48
    means, quats, scales, opas, vm, Ks = _make_scene(seed=101 + B + C, B=B, C=C, N=36, W=W, H=H)
    shapes = quats, scales
    if use_covars:
        # Build valid SPD [B, N, 3, 3] covariances
        a = jax.random.normal(jax.random.PRNGKey(5), (B, 36, 3, 3), dtype=jnp.float32) * 0.08
        shapes = (jnp.einsum("...ij,...kj->...ik", a, a) + 0.01 * jnp.eye(3, dtype=jnp.float32),)

    def loss(means, shapes, viewmats):
        quats, scales = (None, None) if use_covars else shapes
        p = ops.project_3dgs(
            means,
            quats,
            scales,
            Cameras(viewmats, Ks, W, H, model=camera_model),
            covariances=shapes[0] if use_covars else None,
            opacities=opas,
            antialiased=True,
        )
        val = (
            jnp.sum(p.means2d**2) * 1e-3
            + jnp.sum(p.depths**2)
            + jnp.sum(p.conics**2) * 1e-2
            + jnp.sum(p.compensations**2)
        )
        return val, p

    grad = jax.grad(loss, argnums=(0, 1, 2), has_aux=True)
    (want_grads, want), (got_grads, got) = _on_both(grad, means, shapes, vm)
    visible = jnp.all(want.radii > 0, axis=-1)
    assert want.means2d.shape == (B, C, 36, 2) and 0 < int(visible.sum()) < visible.size
    _assert_close(got, want, atol=2e-3, rtol=2e-3)
    _assert_close(got_grads, want_grads, atol=5e-3, rtol=5e-3)


@pytest.mark.parametrize("B,C", [(1, 1), (2, 2)])
def test_projection_2dgs_and_rendering_cute_parity(B: int, C: int):
    W, H = 48, 40
    means, quats, scales, opas, vm, Ks = _make_scene(seed=202 + C, B=B, C=C, N=30, W=W, H=H)
    sh = jax.random.uniform(jax.random.PRNGKey(203), (B, 30, 4, 3), dtype=jnp.float32)

    def projection_loss(means, quats, scales, viewmats):
        p = ops.project_2dgs(means, quats, scales, Cameras(viewmats, Ks, W, H))
        val = (
            jnp.sum(p.means2d**2) * 1e-3
            + jnp.sum(p.depths**2)
            + jnp.sum(p.ray_transforms**2) * 1e-3
            + jnp.sum(p.normals**2)
        )
        return val, p

    grad = jax.grad(projection_loss, argnums=(0, 1, 2, 3), has_aux=True)
    (want_grads, want), (got_grads, got) = _on_both(grad, means, quats, scales, vm)
    assert want.means2d.shape == (B, C, 30, 2) and jnp.any(want.radii > 0)
    _assert_close(got, want, atol=2e-3, rtol=2e-3)
    _assert_close(got_grads, want_grads, atol=5e-3, rtol=5e-3)

    for method in ("3dgs", "2dgs"):

        def loss(gaussians, viewmats):
            config = RenderConfig(method=method, sh_degree=1)
            out = render(gaussians, Cameras(viewmats, Ks, W, H), config)
            return jnp.sum(out.rgb**2) + 0.5 * jnp.sum(out.alpha)

        gaussians = ActivatedGaussians(means, quats, scales, opas, sh[:, :, :1], sh[:, :, 1:])
        grad = jax.value_and_grad(loss, argnums=(0, 1))
        (want, want_grads), (got, got_grads) = _on_both(grad, gaussians, vm)
        assert float(want) > 1.0
        np.testing.assert_allclose(float(got), float(want), atol=1e-2, rtol=1e-2)
        _assert_close(got_grads, want_grads, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("c_dtype", [jnp.float16, jnp.bfloat16])
@pytest.mark.parametrize("deg", [0, 2, 3, 4])
@pytest.mark.parametrize("split", [False, True])
def test_sh_fp16_bf16_cute_parity(c_dtype, deg: int, split: bool):
    means = jax.random.normal(jax.random.PRNGKey(301), (96, 3), dtype=jnp.float32)
    vm = jnp.eye(4, dtype=jnp.float32)[None]
    Ks = jnp.eye(3, dtype=jnp.float32)[None]
    coeffs = jax.random.normal(jax.random.PRNGKey(302), (96, 25, 3), dtype=jnp.float32)
    coeffs = coeffs.astype(c_dtype)
    if split:
        coeffs = coeffs[:, :1], coeffs[:, 1:]

    def loss(coeffs, means, viewmats):
        cameras = Cameras(viewmats, Ks, 64, 48)
        out = ops.spherical_harmonics(coeffs, means, cameras, sh_degree=deg, rgb=split)
        return jnp.sum(out * out), out

    grad = jax.grad(loss, argnums=(0, 1, 2), has_aux=True)
    (want_grads, want), (got_grads, got) = _on_both(grad, coeffs, means, vm)
    assert got.shape == (1, 96, 3) and got.dtype == jnp.float32
    assert all(g.dtype == c_dtype for g in jax.tree.leaves(got_grads[0]))
    _assert_close(got, want, atol=2e-2, rtol=2e-2)
    _assert_close(got_grads, want_grads, atol=5e-2, rtol=2e-2)


def test_sparse_and_contributing_ids_and_indices_cute_vs_jax_parity():
    """The CuTe kernels for selected pixels, contributing Gaussians and contributions."""
    W, H = 48, 36
    means, quats, scales, opas, vm, Ks = _make_scene(seed=401, B=1, C=2, N=40, W=W, H=H)
    means, quats, scales = means[0], quats[0], scales[0]
    opas = jnp.broadcast_to(opas, (2, 40))
    cameras = Cameras(vm[0], Ks[0], W, H)
    colors = jax.random.uniform(jax.random.PRNGKey(402), (2, 40, 3), dtype=jnp.float32)
    bg = jnp.array([[0.1, 0.2, 0.3], [0.4, 0.1, 0.2]], dtype=jnp.float32)
    mask = jnp.ones((2, 3, 3), dtype=jnp.bool_).at[1, 0, 0].set(False)

    with use_backend("cute"):
        p = ops.project_3dgs(means, quats, scales, cameras)
        dense = ops.intersect_tiles(p.means2d, p.radii, p.depths, W, H)
    pixels = jnp.array([[2, 3], [10, 12], [18, 22], [30, 40], [5, 7], [25, 35]], dtype=jnp.int32)
    img_ids = jnp.array([0, 0, 0, 1, 1, 1], dtype=jnp.int32)
    subset = ops.PixelSubset.create(pixels, img_ids, 2, W, H)

    # 1. intersect_tiles_sparse
    want, sparse = _on_both(ops.intersect_tiles_sparse, p.means2d, p.radii, p.depths, subset)
    assert sparse.gaussian_ids.size > 0
    _assert_close(sparse, want, atol=0.0)

    # 2. rasterize_3dgs of selected pixels, with a background and a tile mask
    def loss(means2d, conics, colors, opacities, background):
        rgb, alpha = ops.rasterize_3dgs(
            means2d, conics, colors, opacities, sparse, background=background, tile_mask=mask
        )
        return jnp.sum(rgb * rgb) + 0.5 * jnp.sum(alpha), (rgb, alpha)

    grad = jax.grad(loss, argnums=(0, 1, 2, 3, 4), has_aux=True)
    (want_grads, want), (got_grads, got) = _on_both(grad, p.means2d, p.conics, colors, opas, bg)
    np.testing.assert_allclose(want[0][4], bg[1], atol=1e-6)  # pixel (5, 7) is in the masked tile
    _assert_close(got, want, atol=2e-4, rtol=2e-4)
    _assert_close(got_grads, want_grads, atol=2e-3, rtol=2e-3)

    # 3. Contributing Gaussians: numbers, all, and the top 4
    for tiles in (dense, sparse):
        args = p.means2d, p.conics, opas, tiles
        for query, *k in (
            (ops.count_contributing,),
            (ops.contributing_gaussians,),
            (ops.top_contributing_gaussians, 4),
        ):
            want, got = _on_both(query, *args, *k)
            assert jnp.any(want[0] > 0)
            _assert_close(got, want, atol=2e-4)

    # 4. Contributions of 3D and of flat Gaussians
    ones = jnp.ones((2, H, W), dtype=jnp.float32)
    want, got = _on_both(ops.contributions_3dgs, p.means2d, p.conics, opas, dense, ones, 0, 1)
    assert want[0].size > 0
    _assert_close(got, want, atol=0.0)
    flat = ops.project_2dgs(means, quats, scales, cameras)
    tiles = ops.intersect_tiles(flat.means2d, flat.radii, flat.depths, W, H)
    args = flat.means2d, flat.ray_transforms, opas, tiles, ones, 0, 1
    want, got = _on_both(ops.contributions_2dgs, *args)
    assert want[0].size > 0
    _assert_close(got, want, atol=0.0)


@pytest.mark.parametrize("sh_comp", ["none", "32b", "16b"])
@pytest.mark.parametrize("with_bg", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.float32])
def test_inference_of_images_that_do_not_fill_the_tiles(sh_comp: str, with_bg: bool, dtype):
    """The kernel shades each tile of 16 pixels as four of 8; here, the image ends inside them."""
    W, H = 53, 37
    means, quats, scales, opas, vm, Ks = _make_scene(seed=501, B=1, C=1, N=48, W=W, H=H)
    sh = jax.random.normal(jax.random.PRNGKey(502), (48, 16, 3), dtype=jnp.float32) * 0.4
    background = jnp.array([0.2, 0.3, 0.4], dtype=jnp.float32) if with_bg else None
    packed = inference.pack(
        ActivatedGaussians(means[0], quats[0], scales[0], opas[0], sh[:, :1], sh[:, 1:]),
        sh_compression=sh_comp,
    )

    def draw():
        cameras = Cameras(vm[0], Ks[0], W, H)
        return inference.render(packed, cameras, background=background, dtype=dtype).rgbt

    want, got = _on_both(draw)
    assert want.shape == (1, H, W, 4) and float(want[..., :3].max()) > 0.3
    tol = 1e-2 if dtype == jnp.float16 else 5e-3
    _assert_close(got, want, atol=tol, rtol=tol)
    with use_backend("cute"):
        np.testing.assert_array_equal(draw(), got)
