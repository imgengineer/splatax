# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for 2DGS projection, rasterization, normals, distloss finite-diff gradients, and accumulate_2dgs."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from splatax import (
    accumulate_2dgs,
    fully_fused_projection_2dgs,
    isect_offset_encode,
    isect_tiles,
    rasterization_2dgs,
    rasterization_2dgs_inria_wrapper,
    rasterize_to_indices_in_range_2dgs,
)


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

    renders, alphas, normals, normals_from_depth, render_distort, render_median, _ = outs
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


def test_2dgs_accumulate_and_inria_wrapper():
    means, quats, scales, opacities, colors, viewmats, Ks = _make_2dgs_scene(N=10, C=1)
    width, height = 24, 24
    radii, means2d, depths, ray_transforms, normals = fully_fused_projection_2dgs(
        means, quats, scales, viewmats, Ks, width, height
    )
    assert ray_transforms.shape == (1, 10, 3, 3)
    assert normals.shape == (1, 10, 3)

    t_w, t_h = (width + 15) // 16, (height + 15) // 16
    _, isect_ids, flatten_ids = isect_tiles(means2d, radii, depths, 16, t_w, t_h)
    offsets = isect_offset_encode(isect_ids, 1, t_w, t_h)
    g_ids, px_ids, im_ids = rasterize_to_indices_in_range_2dgs(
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
