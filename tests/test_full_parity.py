# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive parity tests for API exports, SH3 32B/16B codec, distributed
rasterization, full @jax.jit compilation, CuTe GPU kernels, and JAX/NNX examples.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from splatax import ActivatedGaussians, Cameras, Gaussians, RenderConfig, inference, ops, render
from splatax._src.ops.intersection import encode_tile_offsets, intersect_tiles
from splatax.cameras import SpinningDirection, SpinningLidar
from splatax.data import ColmapCamera
from splatax.inference._sh_codec import compress_sh3, decompress_sh3

REPO_ROOT = Path(__file__).resolve().parent.parent


def _has_cute_gpu() -> bool:
    if jax.default_backend() != "gpu":
        return False
    try:
        import cutlass.jax  # noqa: F401
    except ImportError:
        return False
    return True


def _sample_scene(n: int = 48, width: int = 64, height: int = 64, seed: int = 0):
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    means = jax.random.uniform(k1, (n, 3), minval=-0.6, maxval=0.6)
    quats = jax.random.normal(k2, (n, 4))
    quats = quats / jnp.maximum(jnp.linalg.norm(quats, axis=-1, keepdims=True), 1e-12)
    scales = jax.random.uniform(k3, (n, 3), minval=0.03, maxval=0.09)
    opas = jax.random.uniform(k4, (n,), minval=0.35, maxval=0.95)
    colors = jax.random.uniform(k5, (n, 3), minval=0.1, maxval=0.95)
    vm = jnp.eye(4, dtype=jnp.float32).at[2, 3].set(3.2)[None]
    K = jnp.array(
        [[64.0, 0.0, width * 0.5], [0.0, 64.0, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=jnp.float32,
    )[None]
    return means, quats, scales, opas, colors, vm, K


# ---------------------------------------------------------------------------
# 2. Compressed spherical harmonics of degree 3
# ---------------------------------------------------------------------------


def test_sh3_codec_and_inference():
    n = 128
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(123), 5)
    opacities = jax.random.uniform(k4, (n,), minval=0.3, maxval=0.95)
    gaussians = Gaussians(
        means=jax.random.uniform(k1, (n, 3), minval=-0.8, maxval=0.8),
        quats=jax.random.normal(k2, (n, 4)),
        log_scales=jnp.log(jax.random.uniform(k3, (n, 3), minval=0.04, maxval=0.09)),
        logit_opacities=jax.scipy.special.logit(opacities),
        sh0=jax.random.normal(k5, (n, 1, 3)) * 0.4,
        shN=jax.random.normal(jax.random.PRNGKey(99), (n, 15, 3)) * 0.08,
    )
    sh_full = jnp.concatenate([gaussians.sh0, gaussians.shN], axis=1)
    for mode, bytes_per_gaussian, max_dc_err in (("32b", 32, 0.01), ("16b", 16, 0.03)):
        packed, scales_ycocg = compress_sh3(sh_full, opacities, mode)
        assert packed.dtype == jnp.uint32
        assert packed.nbytes == n * bytes_per_gaussian
        recon = decompress_sh3(packed, scales_ycocg, mode)
        assert recon.shape == (n, 16, 3)
        assert jnp.max(jnp.abs(recon[:, 0] - sh_full[:, 0])) < max_dc_err

    K = jnp.array([[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)
    camera = Cameras(jnp.eye(4).at[2, 3].set(3.2)[None], K[None], 64, 64)
    images = {}
    for mode in ("none", "32b", "16b"):
        packed = inference.pack(gaussians, sh_compression=mode)
        images[mode] = np.asarray(inference.render(packed, camera).rgbt[..., :3], np.float32)
    for mode, min_psnr in (("32b", 40.0), ("16b", 25.0)):
        mse = np.mean((images["none"] - images[mode]) ** 2)
        assert -10.0 * np.log10(max(mse, 1e-10)) > min_psnr, mode


# ---------------------------------------------------------------------------
# 3. Rendering on several devices: images and gradients
# ---------------------------------------------------------------------------


def test_distributed_multidevice_forward_and_backward():
    script = """
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P
from splatax import ActivatedGaussians, Cameras, RenderConfig, render

assert len(jax.devices()) == 2
N, C, W, H = 64, 4, 48, 48
k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(0), 5)
gaussians = ActivatedGaussians(
    means=jax.random.uniform(k1, (N, 3), minval=-0.6, maxval=0.6),
    quats=jax.random.normal(k2, (N, 4)),
    scales=jax.random.uniform(k3, (N, 3), minval=0.04, maxval=0.10),
    opacities=jax.random.uniform(k4, (N,), minval=0.35, maxval=0.95),
)
colors = jax.random.uniform(k5, (N, 3), minval=0.1, maxval=0.95)
viewmats = jnp.stack([jnp.eye(4).at[0, 3].set(0.15 * (i - 1.5)).at[2, 3].set(3.2) for i in range(C)])
K = jnp.array([[48.0, 0.0, 24.0], [0.0, 48.0, 24.0], [0.0, 0.0, 1.0]])
cameras = Cameras(viewmats, jnp.broadcast_to(K, (C, 3, 3)), W, H)
weights = jax.random.normal(k1, (C, H, W, 3)), jax.random.normal(k2, (C, H, W, 1))

def step(gaussians, colors, cameras, weights, axis=None):
    def loss(gaussians, colors):
        out = render(gaussians, cameras, RenderConfig(axis_name=axis), colors=colors)
        total = jnp.sum(out.rgb * weights[0]) + jnp.sum(out.alpha * weights[1])
        return total, (out.rgb, out.alpha)
    return jax.grad(loss, argnums=(0, 1), has_aux=True)(gaussians, colors)

args = gaussians, colors, cameras, weights
want = step(*args)
got = jax.jit(jax.shard_map(
    lambda *a: step(*a, "dp"), mesh=Mesh(jax.devices(), ("dp",)), in_specs=P("dp"), out_specs=P("dp")
))(*args)
assert jnp.max(want[1][1]) > 0.5
for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
    difference = float(jnp.max(jnp.abs(a - b)) / jnp.maximum(jnp.max(jnp.abs(b)), 1.0))
    assert difference < 1e-4, difference
print("DIST_OK")
"""
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Distributed subprocess failed:\n{proc.stderr}\n{proc.stdout}"
    assert "DIST_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 4. Everything runs inside jax.jit
# ---------------------------------------------------------------------------


def test_full_jit_all_pipelines():
    means, quats, scales, opas, colors, vm, K = _sample_scene(32, 48, 48)
    gaussians, cameras = ActivatedGaussians(means, quats, scales, opas), Cameras(vm, K, 48, 48)

    def loss(gaussians, colors, config):
        out = render(gaussians, cameras, config, colors=colors)
        images = out.rgb, out.alpha, out.depth, out.normals, out.distortion, out.median_depth
        return sum(jnp.mean(image) for image in images if image is not None)

    for config in (
        RenderConfig(),
        RenderConfig(
            method="2dgs", depth="expected", normals=True, distortion=True, median_depth=True
        ),
        RenderConfig(method="3dgut", depth="expected", normals=True),
    ):
        value, grads = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)), static_argnums=2)(
            gaussians, colors, config
        )
        assert jnp.isfinite(value) and value != 0
        assert all(jnp.all(jnp.isfinite(g)) and jnp.any(g) for g in jax.tree.leaves(grads))

    pixels = jnp.array([[10, 12], [20, 25], [30, 31], [40, 42]], dtype=jnp.int32)

    @jax.jit
    def queries(means, quats, scales, opacities, colors):
        p = ops.project_3dgs(means, quats, scales, cameras)
        subset = ops.PixelSubset.create(pixels, jnp.zeros(4, jnp.int32), 1, 48, 48)
        out = []
        for tiles in (
            ops.intersect_tiles(p.means2d, p.radii, p.depths, 48, 48),
            ops.intersect_tiles_sparse(p.means2d, p.radii, p.depths, subset),
        ):
            args = p.means2d, p.conics, opacities[None], tiles
            out.append(ops.rasterize_3dgs(*args[:2], colors[None], *args[2:]))
            out.append(ops.count_contributing(*args))
            out.append(ops.contributing_gaussians(*args, max_per_pixel=8))
            out.append(ops.top_contributing_gaussians(*args, 4))
        return out

    dense, selected = jnp.split(jnp.arange(8), 2)
    out = queries(means, quats, scales, opas, colors)
    for i, j in zip(dense, selected, strict=True):
        for a, b in zip(out[i], out[j], strict=True):
            np.testing.assert_allclose(a[0, pixels[:, 0], pixels[:, 1]], b, atol=1e-5)

    lidar = SpinningLidar.create(
        row_elevations_rad=jnp.linspace(0.3, -0.3, 8, dtype=jnp.float32),
        column_azimuths_rad=jnp.linspace(0.4, -0.4, 16, dtype=jnp.float32),
        row_azimuth_offsets_rad=jnp.zeros((8,), dtype=jnp.float32),
        spinning_direction=SpinningDirection.CLOCKWISE,
    )
    tiles = jax.jit(lambda *a: ops.intersect_tiles(*a[:3], 16, 8, lidar=a[3]))(
        jnp.zeros((1, 8, 2)),
        jnp.full((1, 8, 2), 50, jnp.int32),
        jnp.linspace(1.0, 5.0, 8)[None],
        lidar,
    )
    assert tiles.counts.shape == (1, 8) and jnp.all(tiles.counts > 0)


# ---------------------------------------------------------------------------
# 5. CuTe GPU kernel parity tests (2DGS, Eval3D, Projection, SH)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.cute
def test_cute_2dgs_parity_fwd_bwd():
    if not _has_cute_gpu():
        pytest.skip("CUDA + CUTLASS CuTe DSL required")
    from splatax._src.cute.rasterize_2dgs import rasterize_2dgs_cute
    from splatax._src.pure_jax.rasterize_2dgs import (
        _fully_fused_projection_2dgs,
        _rasterize_to_pixels_2dgs,
    )

    means, quats, scales, opas, colors, vm, K = _sample_scene(48, 64, 64, seed=11)
    radii, m2d, depths, rt, normals = _fully_fused_projection_2dgs(
        means, quats, scales, vm, K, 64, 64
    )
    _, isect_ids, fids = intersect_tiles(m2d, radii, depths, 16, 4, 4)
    offsets = encode_tile_offsets(isect_ids, 1, 4, 4)
    bg = jnp.array([[0.1, 0.2, 0.3]], dtype=jnp.float32)
    den = jnp.zeros_like(m2d)
    key = jax.random.PRNGKey(5)
    w_rgb = jax.random.normal(key, (1, 64, 64, 3))
    w_alp = jax.random.normal(jax.random.PRNGKey(6), (1, 64, 64, 1))
    w_nor = jax.random.normal(jax.random.PRNGKey(7), (1, 64, 64, 3))
    w_dst = jax.random.normal(jax.random.PRNGKey(8), (1, 64, 64, 1))

    oj = _rasterize_to_pixels_2dgs(
        m2d,
        rt,
        colors[None],
        opas[None],
        normals,
        den,
        64,
        64,
        16,
        offsets,
        fids,
        backgrounds=bg,
        distloss=True,
        absgrad=True,
    )
    oc = rasterize_2dgs_cute(
        m2d,
        rt,
        colors[None],
        opas[None],
        normals,
        den,
        64,
        64,
        16,
        offsets,
        fids,
        backgrounds=bg,
        distloss=True,
        absgrad=True,
    )
    for a, b in zip(oj, oc, strict=True):
        assert float(jnp.max(jnp.abs(a - b))) < 1e-4

    def _make_loss(fn):
        def _l(m_, rt_, c_, o_, n_, d_, b_):
            r, al, nr, ds, _ = fn(
                m_,
                rt_,
                c_,
                o_,
                n_,
                d_,
                64,
                64,
                16,
                offsets,
                fids,
                backgrounds=b_,
                distloss=True,
                absgrad=True,
            )
            return (
                jnp.sum(r * w_rgb) + jnp.sum(al * w_alp) + jnp.sum(nr * w_nor) + jnp.sum(ds * w_dst)
            )

        return _l

    gj = jax.grad(_make_loss(_rasterize_to_pixels_2dgs), argnums=(0, 1, 2, 3, 4, 5, 6))(
        m2d, rt, colors[None], opas[None], normals, den, bg
    )
    gc = jax.grad(_make_loss(rasterize_2dgs_cute), argnums=(0, 1, 2, 3, 4, 5, 6))(
        m2d, rt, colors[None], opas[None], normals, den, bg
    )
    for a, b in zip(gj, gc, strict=True):
        rel = float(jnp.max(jnp.abs(a - b)) / jnp.maximum(jnp.max(jnp.abs(a)), 1.0))
        assert rel < 2e-3


@pytest.mark.gpu
@pytest.mark.cute
def test_cute_eval3d_parity_fwd_bwd():
    if not _has_cute_gpu():
        pytest.skip("CUDA + CUTLASS CuTe DSL required")
    from splatax._src.cute.rasterize_eval3d import rasterize_eval3d_cute
    from splatax._src.pure_jax.rasterize_eval3d import (
        _eval3d_rays,
        _rasterize_to_pixels_eval3d_extra,
    )

    means, quats, scales, opas, colors, vm, K = _sample_scene(48, 64, 64, seed=19)
    cameras = Cameras(vm, K, 64, 64)
    p = ops.project_3dgut(means, quats, scales, cameras, opacities=opas)
    _, isect_ids, fids = intersect_tiles(p.means2d, p.radii, p.depths, 16, 4, 4)
    offsets = encode_tile_offsets(isect_ids, 1, 4, 4)
    bg = jnp.array([[0.15, 0.25, 0.35]], dtype=jnp.float32)
    ray_o, ray_d, ray_valid = _eval3d_rays(cameras)

    oj = _rasterize_to_pixels_eval3d_extra(
        means,
        quats,
        scales,
        colors[None],
        opas[None],
        cameras,
        16,
        offsets,
        fids,
        backgrounds=bg,
        use_hit_distance=True,
        return_normals=True,
    )
    oc = rasterize_eval3d_cute(
        means,
        quats,
        scales,
        colors[None],
        opas[None],
        ray_o,
        ray_d,
        ray_valid,
        64,
        64,
        16,
        offsets,
        fids,
        backgrounds=bg,
        use_hit_distance=True,
        return_normals=True,
    )
    assert float(jnp.max(jnp.abs(oj[0] - oc[0]))) < 1e-4
    assert float(jnp.max(jnp.abs(oj[1] - oc[1]))) < 1e-4
    assert float(jnp.max(jnp.abs(oj[4] - oc[4]))) < 1e-4

    w_rgb = jax.random.normal(jax.random.PRNGKey(21), (1, 64, 64, 3))
    w_alp = jax.random.normal(jax.random.PRNGKey(22), (1, 64, 64, 1))
    w_nor = jax.random.normal(jax.random.PRNGKey(23), (1, 64, 64, 3))

    def _loss_jax(m_, q_, s_, c_, o_, b_):
        r, al, _, _, nr = _rasterize_to_pixels_eval3d_extra(
            m_,
            q_,
            s_,
            c_,
            o_,
            cameras,
            16,
            offsets,
            fids,
            backgrounds=b_,
            use_hit_distance=True,
            return_normals=True,
        )
        return jnp.sum(r * w_rgb) + jnp.sum(al * w_alp) + jnp.sum(nr * w_nor)

    def _loss_cute(m_, q_, s_, c_, o_, b_):
        r, al, _, _, nr = rasterize_eval3d_cute(
            m_,
            q_,
            s_,
            c_,
            o_,
            ray_o,
            ray_d,
            ray_valid,
            64,
            64,
            16,
            offsets,
            fids,
            backgrounds=b_,
            use_hit_distance=True,
            return_normals=True,
        )
        return jnp.sum(r * w_rgb) + jnp.sum(al * w_alp) + jnp.sum(nr * w_nor)

    gj = jax.grad(_loss_jax, argnums=(0, 1, 2, 3, 4, 5))(
        means, quats, scales, colors[None], opas[None], bg
    )
    gc = jax.grad(_loss_cute, argnums=(0, 1, 2, 3, 4, 5))(
        means, quats, scales, colors[None], opas[None], bg
    )
    for a, b in zip(gj, gc, strict=True):
        rel = float(jnp.max(jnp.abs(a - b)) / jnp.maximum(jnp.max(jnp.abs(a)), 1.0))
        assert rel < 2e-3


@pytest.mark.gpu
@pytest.mark.cute
def test_cute_projection_and_sh_parity_fwd_bwd():
    if not _has_cute_gpu():
        pytest.skip("CUDA + CUTLASS CuTe DSL required")
    from splatax._src.cute.projection import fully_fused_projection_cute
    from splatax._src.cute.sh import spherical_harmonics_cute
    from splatax._src.numerics import _quat_scale_to_covar_preci
    from splatax._src.pure_jax.projection import _fully_fused_projection
    from splatax._src.pure_jax.sh import _spherical_harmonics

    key = jax.random.PRNGKey(33)
    B, C, N, W, H = 2, 3, 40, 96, 64
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    means = jax.random.normal(k1, (B, N, 3)) * 0.6
    quats = jax.random.normal(k2, (B, N, 4))
    scales = jnp.exp(jax.random.normal(k3, (B, N, 3)) * 0.3 - 2.0)
    opas = jax.nn.sigmoid(jax.random.normal(k4, (B, N)))
    Q, _ = jnp.linalg.qr(jax.random.normal(k5, (B, C, 3, 3)))
    vm = jnp.broadcast_to(jnp.eye(4), (B, C, 4, 4)).at[..., :3, :3].set(Q)
    vm = vm.at[..., :3, 3].set(jnp.array([0.0, 0.0, 3.8]))
    Ks = jnp.broadcast_to(
        jnp.array([[80.0, 0.0, W * 0.5], [0.0, 80.0, H * 0.5], [0.0, 0.0, 1.0]]), (B, C, 3, 3)
    )

    with jax.default_matmul_precision("highest"):
        # Projection: pinhole & ortho, quats+scales & covars(3x3)
        for cm in ("pinhole", "ortho"):
            for use_cov in (False, True):
                cov = (
                    _quat_scale_to_covar_preci(quats, scales, True, False, False)[0]
                    if use_cov
                    else None
                )
                q_a, s_a = (None, None) if use_cov else (quats, scales)
                oj = _fully_fused_projection(
                    means,
                    cov,
                    q_a,
                    s_a,
                    vm,
                    Ks,
                    W,
                    H,
                    calc_compensations=True,
                    camera_model=cm,
                    opacities=opas,
                )
                oc = fully_fused_projection_cute(
                    means,
                    cov,
                    q_a,
                    s_a,
                    vm,
                    Ks,
                    W,
                    H,
                    calc_compensations=True,
                    camera_model=cm,
                    opacities=opas,
                )
                assert int(jnp.max(jnp.abs(oj[0] - oc[0]))) == 0
                for a, b in zip(oj[1:], oc[1:], strict=True):
                    assert float(jnp.max(jnp.abs(a - b))) < 1e-4

                wm2 = jax.random.normal(k1, oj[1].shape)
                wd = jax.random.normal(k2, oj[2].shape)
                wcon = jax.random.normal(k3, oj[3].shape)
                wcp = jax.random.normal(k4, oj[4].shape)
                if use_cov:

                    def _l_cov(fn):
                        def _f(m_, c_, v_):
                            _, m2, d, cn, cp = fn(
                                m_,
                                c_,
                                None,
                                None,
                                v_,
                                Ks,
                                W,
                                H,
                                calc_compensations=True,
                                camera_model=cm,
                                opacities=opas,
                            )
                            return (
                                jnp.sum(m2 * wm2)
                                + jnp.sum(d * wd)
                                + jnp.sum(cn * wcon)
                                + jnp.sum(cp * wcp)
                            )

                        return _f

                    gj = jax.grad(_l_cov(_fully_fused_projection), (0, 1, 2))(means, cov, vm)
                    gc = jax.grad(_l_cov(fully_fused_projection_cute), (0, 1, 2))(means, cov, vm)
                else:

                    def _l_qs(fn):
                        def _f(m_, q_, s_, v_):
                            _, m2, d, cn, cp = fn(
                                m_,
                                None,
                                q_,
                                s_,
                                v_,
                                Ks,
                                W,
                                H,
                                calc_compensations=True,
                                camera_model=cm,
                                opacities=opas,
                            )
                            return (
                                jnp.sum(m2 * wm2)
                                + jnp.sum(d * wd)
                                + jnp.sum(cn * wcon)
                                + jnp.sum(cp * wcp)
                            )

                        return _f

                    gj = jax.grad(_l_qs(_fully_fused_projection), (0, 1, 2, 3))(
                        means, quats, scales, vm
                    )
                    gc = jax.grad(_l_qs(fully_fused_projection_cute), (0, 1, 2, 3))(
                        means, quats, scales, vm
                    )
                for a, b in zip(gj, gc, strict=True):
                    rel = float(jnp.max(jnp.abs(a - b)) / jnp.maximum(jnp.max(jnp.abs(a)), 1.0))
                    assert rel < 1e-3

        # Spherical Harmonics: degrees 0..4 + masks
        coeffs = jax.random.normal(k3, (B, N, 25, 3))
        masks = jax.random.bernoulli(k4, 0.75, (B, C, N))
        w_out = jax.random.normal(k5, (B, C, N, 3))
        for deg in range(5):
            oj = _spherical_harmonics(deg, means, vm, coeffs, masks=masks)
            oc = spherical_harmonics_cute(deg, means, vm, coeffs, masks=masks)
            assert float(jnp.max(jnp.abs(oj - oc))) < 1e-5
            gj = jax.grad(
                lambda m, v, c: jnp.sum(_spherical_harmonics(deg, m, v, c, masks=masks) * w_out),
                (0, 1, 2),
            )(means, vm, coeffs)
            gc = jax.grad(
                lambda m, v, c: jnp.sum(
                    spherical_harmonics_cute(deg, m, v, c, masks=masks) * w_out
                ),
                (0, 1, 2),
            )(means, vm, coeffs)
            for a, b in zip(gj, gc, strict=True):
                assert float(jnp.max(jnp.abs(a - b))) < 1e-4


# ---------------------------------------------------------------------------
# 6. Examples smoke test (portable CPU/GPU)
# ---------------------------------------------------------------------------


def test_examples_smoke(tmp_path: Path):
    ex_dir = str(REPO_ROOT / "examples")
    if ex_dir not in sys.path:
        sys.path.insert(0, ex_dir)

    from dynamic_surgical_trainer import Config as DynConfig, run_dynamic_training
    from image_fitting import SimpleTrainer, make_default_target
    from lib_bilagrid import BilateralGrid, BilateralGridCP4D, slice as bg_slice, slice4d
    from sample_inference import run_inference_demo
    from simple_trainer import Config as Train3DConfig, run_training
    from simple_trainer_2dgs import Config2DGS, run_training_2dgs
    from simple_viewer import UnifiedViewerRenderer, _synthetic_gaussians

    bg = BilateralGrid(num=2, grid_X=4, grid_Y=4, grid_W=4)
    out = bg_slice(bg, jnp.ones((8, 8, 2)) * 0.5, jnp.ones((8, 8, 3)) * 0.3, jnp.array([0]))
    assert jnp.allclose(out["rgb"], 0.3, atol=1e-5)
    bg4 = BilateralGridCP4D(grid_X=4, grid_Y=4, grid_Z=4, grid_W=4, rank=2)
    assert slice4d(bg4, jnp.zeros((4, 3)), jnp.ones((4, 3)) * 0.5)["rgb"].shape == (4, 3)

    _, loss_img = SimpleTrainer(make_default_target(32, 32), num_points=64).train(
        iterations=2, log_every=2
    )
    assert np.isfinite(loss_img)

    m_inf = run_inference_demo(
        output_dir=tmp_path / "inf", width=48, height=48, num_views=1, sh_compression="32b"
    )
    assert m_inf["sh_bytes_per_gaussian"] <= 32.1

    gaussians = _synthetic_gaussians(num_points=64)
    cam = ColmapCamera(
        world_to_camera=np.eye(4, dtype=np.float32)
        + np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 3.2], [0, 0, 0, 0]], dtype=np.float32),
        fx=48.0,
        fy=48.0,
        cx=24.0,
        cy=24.0,
        width=48,
        height=48,
    )
    assert UnifiedViewerRenderer(gaussians, mode="3dgs").render(cam).shape == (48, 48, 3)

    r3 = run_training(Train3DConfig(max_steps=2, use_bilateral_grid=True, log_every=2))
    r2 = run_training_2dgs(
        Config2DGS(max_steps=2, normal_start_iter=0, dist_start_iter=0, log_every=2)
    )
    rd = run_dynamic_training(
        DynConfig(
            coarse_steps=1,
            fine_steps=2,
            num_frames=3,
            width=32,
            height=32,
            init_max_points=64,
            log_every=3,
        )
    )
    assert np.isfinite(r3["loss"]) and np.isfinite(r2["loss"]) and np.isfinite(rd["loss"])
