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
from flax import nnx

import splatax
import splatax.cuda as splatax_cuda
import splatax.cuda._lidar as splatax_cuda_lidar
import splatax.cuda._math as splatax_cuda_math
import splatax.cuda._wrapper as splatax_cuda_wrapper
import splatax.experimental as experimental
import splatax.experimental.render.functional as exp_func
import splatax.sensors.models.cameras as cam_models
from splatax import (
    RowOffsetStructuredSpinningLidarModelParameters,
    RowOffsetStructuredSpinningLidarModelParametersExt,
    SpinningDirection,
    build_sparse_tile_layout,
    compute_lidar_angles_to_columns_map,
    compute_lidar_tiling,
    isect_offset_encode,
    isect_tiles,
    isect_tiles_lidar,
    isect_tiles_sparse,
    rasterization,
    rasterization_2dgs,
    rasterization_2dgs_inria_wrapper,
    rasterize_contributing_gaussian_ids,
    rasterize_contributing_gaussian_ids_sparse,
    rasterize_num_contributing_gaussians,
    rasterize_num_contributing_gaussians_sparse,
    rasterize_to_pixels_eval3d,
    rasterize_to_pixels_sparse,
    rasterize_top_contributing_gaussian_ids,
    rasterize_top_contributing_gaussian_ids_sparse,
)
from splatax.experimental.render._sh_codec import compress_sh3, decompress_sh3
from splatax.scene import GaussianInferenceScene, GaussianScene, SHCompressionMode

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
# 1. API exports, cuda compat shim, signature parity, filename rule
# ---------------------------------------------------------------------------


def test_subpackage_and_cuda_shim_api_parity():
    for name in (
        "GaussianInferenceRenderer",
        "GaussianInferenceScene",
        "RenderReturn",
        "rasterize_gaussian_inference_scene",
        "render_scene",
    ):
        assert hasattr(experimental, name), f"Missing splatax.experimental.{name}"
    assert hasattr(exp_func, "RenderReturn")

    for name in (
        "ImagePointsReturn",
        "PixelsReturn",
        "WorldPointsToImagePointsReturn",
        "WorldPointsToPixelsReturn",
        "WorldRaysReturn",
    ):
        assert hasattr(cam_models, name), f"Missing splatax.sensors.models.cameras.{name}"

    assert hasattr(splatax_cuda, "_wrapper")
    assert splatax_cuda_wrapper.fully_fused_projection is splatax.fully_fused_projection
    assert splatax_cuda_wrapper.rasterize_to_pixels is splatax.rasterize_to_pixels
    assert splatax_cuda_wrapper.spherical_harmonics is splatax.spherical_harmonics

    # depth_ratio on rasterization_2dgs_inria_wrapper & return_normals on rasterize_to_pixels_eval3d
    means, quats, scales, opas, colors, vm, K = _sample_scene(24, 32, 32)
    rgb0, alpha0, nor0, snor0, dist0, med0, _ = rasterization_2dgs_inria_wrapper(
        means, quats, scales, opas, colors, vm, K, 32, 32, render_mode="RGB+ED", depth_ratio=0
    )
    rgb1, alpha1, nor1, snor1, dist1, med1, _ = rasterization_2dgs_inria_wrapper(
        means, quats, scales, opas, colors, vm, K, 32, 32, render_mode="RGB+ED", depth_ratio=1
    )
    assert rgb0.shape == rgb1.shape == (1, 32, 32, 4)
    assert alpha0.shape == alpha1.shape == (1, 32, 32, 1)
    assert nor0.shape == (1, 32, 32, 3)
    assert snor0.shape == (32, 32, 3)
    assert med0.shape == med1.shape == (1, 32, 32, 1)
    del nor1, snor1, dist0, dist1

    radii, m2d, depths, _conics, _ = splatax.fully_fused_projection(
        means, None, quats, scales, vm, K, 32, 32
    )
    t_w, t_h = 2, 2
    n_t, isect_ids, fids = isect_tiles(m2d, radii, depths, 16, t_w, t_h)
    offsets = isect_offset_encode(isect_ids, 1, t_w, t_h)
    del n_t
    rgb_e, alpha_e = rasterize_to_pixels_eval3d(
        means,
        quats,
        scales,
        colors[None],
        opas[None],
        vm,
        K,
        32,
        32,
        16,
        offsets,
        fids,
        return_normals=True,
    )
    assert rgb_e.shape == (1, 32, 32, 3)
    assert alpha_e.shape == (1, 32, 32, 1)


def test_no_gsplat_filename_prefix():
    for folder in ("src", "tests", "examples"):
        for path in (REPO_ROOT / folder).rglob("*"):
            if path.is_file():
                assert not path.name.startswith("gsplat_"), (
                    f"Unexpected gsplat_-prefixed file: {path}"
                )


def test_cuda_math_shim_has_the_quaternion_helpers_of_gsplat():
    m = splatax_cuda_math
    one, i, j, k = jnp.eye(4)  # wxyz
    np.testing.assert_array_equal(m._quat_multiply(i, j), k)
    np.testing.assert_array_equal(m._quat_multiply(j, i), -k)
    np.testing.assert_array_equal(m._quat_multiply(i, i), -one)

    quats = m._quat_normalize_rotation(jax.random.normal(jax.random.PRNGKey(0), (5, 4)))
    scales = jax.random.uniform(jax.random.PRNGKey(1), (5, 3), minval=0.5, maxval=2.0)
    v = jax.random.normal(jax.random.PRNGKey(2), (5, 3))
    pure = jnp.concatenate([jnp.zeros((5, 1)), v], axis=-1)
    rotated = m._quat_multiply(m._quat_multiply(quats, pure), m._quat_inverse(quats))
    np.testing.assert_allclose(rotated[:, 1:], m._quat_rotate(quats, v), atol=1e-6)

    covars, precis = m._quat_scale_to_covar_preci(quats, scales)
    for half, full in (
        (m._quat_scale_to_matrix(quats, scales), covars),
        (m._quat_scale_to_preci_half(quats, scales), precis),
    ):
        half = np.asarray(half)
        np.testing.assert_allclose(half @ half.swapaxes(-1, -2), full, atol=2e-6)


def test_cuda_lidar_shim_takes_the_arguments_of_gsplat():
    m = splatax_cuda_lidar
    cw, ccw = SpinningDirection.CLOCKWISE, SpinningDirection.COUNTER_CLOCKWISE
    two_pi = 2.0 * np.pi

    # The reference comes first, and the rotation is not wrapped.
    assert m.relative_clock_rotation(1.0, 3.0, ccw) == 2.0
    assert m.relative_clock_rotation(1.0, 3.0, cw) == -2.0
    for actual, expected in (
        (m.relative_angle(1.0, jnp.array([3.0, 0.5]), cw), [two_pi - 2.0, 0.5]),
        (m.relative_angle(10.0, 30.0, cw, scale=10), 10.0 * two_pi - 20.0),
        (m.normalize_angle(4.0, start=-np.pi), 4.0 - two_pi),
        (m.normalize_azimuth(-1.0), two_pi - 1.0),
        (m.normalize_elevation(jnp.array([2.0, -0.5])), [np.pi / 2, -0.5]),
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-6)
    assert not m.angle_range_wrap_around(0.0, 6.0)
    assert m.angle_range_wrap_around(0.0, -6.5)

    lidar = m.RowOffsetStructuredSpinningLidarModelParameters(
        row_elevations_rad=jnp.array([0.2, 0.0, -0.3]),
        column_azimuths_rad=jnp.array([0.5, 0.0, -0.5]),
        row_azimuth_offsets_rad=jnp.zeros(3),
        spinning_frequency_hz=10.0,
        spinning_direction=cw,
    )
    # First and last ray, then one ray outside of the view on each side of both intervals.
    angles = jnp.array([[0.5, 0.2], [-0.5, -0.3], [0.6, 0.0], [-0.6, 0.0], [0.0, 0.3], [0.0, -0.4]])
    np.testing.assert_allclose(
        m.relative_sensor_angles(lidar, angles),
        [[0, 0], [1, 0.5], [two_pi - 0.1, 0.2], [1.1, 0.2], [0.5, -0.1], [0.5, 0.6]],
        atol=1e-6,
    )
    inside = [True, True, False, False, True, False]  # gsplat accepts rays above the first row
    assert m.valid_sensor_angles(lidar, angles).tolist() == inside
    assert m.valid_sensor_angles(lidar, 1024 * angles, scale=1024).tolist() == inside
    out = m.sensor_angles_to_rays(lidar, angles)
    assert out.valid_flag.tolist() == inside
    np.testing.assert_allclose(
        out.sensor_rays[0],
        [np.cos(0.5) * np.cos(0.2), np.sin(0.5) * np.cos(0.2), np.sin(0.2)],
        atol=1e-6,
    )


# ---------------------------------------------------------------------------
# 2. Bit-exact SH3 PACKED_32B / PACKED_16B codec & InferenceRenderer
# ---------------------------------------------------------------------------


def test_sh3_packed_32b_and_16b_codec_and_renderer():
    n = 128
    key = jax.random.PRNGKey(123)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    means = jax.random.uniform(k1, (n, 3), minval=-0.8, maxval=0.8)
    quats = jax.random.normal(k2, (n, 4))
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jnp.log(jax.random.uniform(k3, (n, 3), minval=0.04, maxval=0.09))
    opas_prob = jax.random.uniform(k4, (n,), minval=0.3, maxval=0.95)
    opas_logit = jax.scipy.special.logit(opas_prob)
    sh0 = jax.random.normal(k5, (n, 1, 3)) * 0.4
    shN = jax.random.normal(jax.random.PRNGKey(99), (n, 15, 3)) * 0.08
    sh_full = jnp.concatenate([sh0, shN], axis=1)

    for mode, expected_bpg, max_dc_err in [
        (SHCompressionMode.PACKED_32B, 32, 0.01),
        (SHCompressionMode.PACKED_16B, 16, 0.03),
    ]:
        packed, scales_ycocg = compress_sh3(sh_full, opas_prob, mode)
        assert packed.dtype == jnp.uint32
        assert packed.nbytes == n * expected_bpg
        recon = decompress_sh3(packed, scales_ycocg, mode)
        assert recon.shape == (n, 16, 3)
        dc_err = float(jnp.max(jnp.abs(recon[:, 0, :] - sh_full[:, 0, :])))
        assert dc_err < max_dc_err

    scene = GaussianScene.from_splats(
        {
            "means": nnx.Param(means),
            "quats": nnx.Param(quats),
            "scales": nnx.Param(scales),
            "opacities": nnx.Param(opas_logit),
            "sh0": nnx.Param(sh0),
            "shN": nnx.Param(shN),
        },
        id="sh3_test",
    )
    vm = jnp.eye(4, dtype=jnp.float32).at[2, 3].set(3.2)
    K = jnp.array([[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)

    ref_inf = GaussianInferenceScene.from_gaussian_scene(scene, id="ref", sh_compression="none")
    ref_rend = experimental.GaussianInferenceRenderer(ref_inf)
    ref_rgb = ref_rend.render(viewmat=vm, K=K, width=64, height=64, sh_degree=3).frame[0, ..., :3]
    ref_rend.release()

    for mode_str, min_psnr in (("32b", 40.0), ("16b", 25.0)):
        inf = GaussianInferenceScene.from_gaussian_scene(
            scene, id=mode_str, sh_compression=mode_str
        )
        rend = experimental.GaussianInferenceRenderer(inf)
        assert rend._sh_compressed is not None
        rgb = rend.render(viewmat=vm, K=K, width=64, height=64, sh_degree=3).frame[0, ..., :3]
        mse = float(jnp.mean((ref_rgb.astype(jnp.float32) - rgb.astype(jnp.float32)) ** 2))
        psnr = -10.0 * np.log10(max(mse, 1e-10))
        assert psnr > min_psnr, f"SH3 {mode_str} PSNR too low: {psnr:.2f} dB"
        rend.release()
        assert rend._sh_compressed is None


# ---------------------------------------------------------------------------
# 3. Multi-device distributed=True forward & backward parity
# ---------------------------------------------------------------------------


def test_distributed_multidevice_forward_and_backward():
    script = """
import jax
import jax.numpy as jnp
from splatax import rasterization

assert len(jax.devices()) == 2
key = jax.random.PRNGKey(0)
N, C, W, H = 64, 4, 48, 48
k1, k2, k3, k4, k5 = jax.random.split(key, 5)
means = jax.random.uniform(k1, (N, 3), minval=-0.6, maxval=0.6)
quats = jax.random.normal(k2, (N, 4))
quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
scales = jax.random.uniform(k3, (N, 3), minval=0.04, maxval=0.10)
opas = jax.random.uniform(k4, (N,), minval=0.35, maxval=0.95)
colors = jax.random.uniform(k5, (N, 3), minval=0.1, maxval=0.95)
vms = jnp.stack([jnp.eye(4, dtype=jnp.float32).at[0, 3].set(0.15 * (i - 1.5)).at[2, 3].set(3.2) for i in range(C)])
Ks = jnp.broadcast_to(jnp.array([[48.0, 0.0, 24.0], [0.0, 48.0, 24.0], [0.0, 0.0, 1.0]], dtype=jnp.float32), (C, 3, 3))
w_rgb = jax.random.normal(k1, (C, H, W, 3))
w_alp = jax.random.normal(k2, (C, H, W, 1))

def ref_fn(m, q, s, o, c):
    rgb, alp, _ = rasterization(m, q, s, o, c, vms, Ks, W, H, packed=False, distributed=False)
    return jnp.sum(rgb * w_rgb) + jnp.sum(alp * w_alp), (rgb, alp)

(ref_loss, (ref_rgb, ref_alp)), ref_grads = jax.value_and_grad(
    ref_fn, argnums=(0, 1, 2, 3, 4), has_aux=True
)(means, quats, scales, opas, colors)

def dist_step(m, q, s, o, c, vm, K, wr, wa):
    def _loss(m_, q_, s_, o_, c_):
        rgb, alp, _ = rasterization(
            m_, q_, s_, o_, c_, vm, K, W, H,
            packed=False, distributed=True, distributed_axis_name="dp",
        )
        return jnp.sum(rgb * wr) + jnp.sum(alp * wa), (rgb, alp)
    (l, (rgb, alp)), grads = jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4), has_aux=True)(m, q, s, o, c)
    return rgb, alp, grads

m_sh = means.reshape(2, N // 2, 3)
q_sh = quats.reshape(2, N // 2, 4)
s_sh = scales.reshape(2, N // 2, 3)
o_sh = opas.reshape(2, N // 2)
c_sh = colors.reshape(2, N // 2, 3)
vm_sh = vms.reshape(2, C // 2, 4, 4)
K_sh = Ks.reshape(2, C // 2, 3, 3)
wr_sh = w_rgb.reshape(2, C // 2, H, W, 3)
wa_sh = w_alp.reshape(2, C // 2, H, W, 1)

d_rgb, d_alp, d_grads = jax.pmap(dist_step, axis_name="dp")(
    m_sh, q_sh, s_sh, o_sh, c_sh, vm_sh, K_sh, wr_sh, wa_sh
)
d_rgb = d_rgb.reshape(C, H, W, 3)
d_alp = d_alp.reshape(C, H, W, 1)
assert float(jnp.max(jnp.abs(d_rgb - ref_rgb))) < 1e-5
assert float(jnp.max(jnp.abs(d_alp - ref_alp))) < 1e-5
for dg, rg in zip(d_grads, ref_grads):
    dg_flat = dg.reshape(rg.shape)
    rel = float(jnp.max(jnp.abs(dg_flat - rg)) / jnp.maximum(jnp.max(jnp.abs(rg)), 1.0))
    assert rel < 1e-4, f"rel diff {rel}"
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
# 4. Full @jax.jit compilation across ALL pipelines (zero host NumPy)
# ---------------------------------------------------------------------------


def test_full_jit_all_pipelines():
    means, quats, scales, opas, colors, vm, K = _sample_scene(32, 48, 48)

    @jax.jit
    def jit_3dgs(m, q, s, o, c):
        rgb, alp, _ = rasterization(m, q, s, o, c, vm, K, 48, 48, packed=False)
        return jnp.mean(rgb) + jnp.mean(alp)

    @jax.jit
    def jit_2dgs(m, q, s, o, c):
        rgb, alp, nor, _snor, dist, med, _ = rasterization_2dgs(
            m, q, s, o, c, vm, K, 48, 48, packed=False, distloss=True, render_mode="RGB+ED"
        )
        return jnp.mean(rgb) + jnp.mean(alp) + jnp.mean(nor) + jnp.mean(dist) + jnp.mean(med)

    @jax.jit
    def jit_eval3d(m, q, s, o, c):
        rgb, alp, _ = rasterization(
            m, q, s, o, c, vm, K, 48, 48, packed=False, with_ut=True, with_eval3d=True
        )
        return jnp.mean(rgb) + jnp.mean(alp)

    for fn in (jit_3dgs, jit_2dgs, jit_eval3d):
        val, grads = jax.jit(jax.value_and_grad(fn, argnums=(0, 1, 2, 3, 4)))(
            means, quats, scales, opas, colors
        )
        assert jnp.isfinite(val)
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads)

    # Sparse rendering & dense/sparse contributing queries under @jax.jit
    pix_coords = jnp.array([[10, 12], [20, 25], [30, 31], [40, 42]], dtype=jnp.int32)
    img_ids = jnp.zeros((4,), dtype=jnp.int32)

    @jax.jit
    def jit_sparse_and_queries(m, q, s, o, c):
        radii, m2d, depths, conics, _ = splatax.fully_fused_projection(m, None, q, s, vm, K, 48, 48)
        n_t, isect_ids, fids = isect_tiles(m2d, radii, depths, 16, 3, 3)
        offsets = isect_offset_encode(isect_ids, 1, 3, 3)
        del n_t
        num_d, _ = rasterize_num_contributing_gaussians(
            m2d, conics, o[None], 48, 48, 16, offsets, fids
        )
        ids_d, w_d = rasterize_contributing_gaussian_ids(
            m2d, conics, o[None], 48, 48, 16, offsets, fids, num_d
        )
        top_d, topw_d = rasterize_top_contributing_gaussian_ids(
            m2d, conics, o[None], 48, 48, 16, offsets, fids, 4
        )

        active, tile_mask, tile_pix_mask, tile_pix_cs, pix_map = build_sparse_tile_layout(
            pix_coords, img_ids, 1, 16, 3, 3
        )
        s_off, s_fids = isect_tiles_sparse(m2d, radii, depths, tile_mask, active, 1, 16, 3, 3)
        s_rgb, s_alp = rasterize_to_pixels_sparse(
            m2d,
            conics,
            c[None],
            o[None],
            img_ids,
            active,
            s_off,
            s_fids,
            tile_pix_mask,
            tile_pix_cs,
            pix_map,
            48,
            48,
            16,
            3,
            3,
        )
        num_s, _ = rasterize_num_contributing_gaussians_sparse(
            m2d,
            conics,
            o[None],
            active,
            s_off,
            s_fids,
            tile_pix_mask,
            tile_pix_cs,
            pix_map,
            48,
            48,
            16,
            3,
            3,
        )
        ids_s, _ = rasterize_contributing_gaussian_ids_sparse(
            m2d,
            conics,
            o[None],
            active,
            s_off,
            s_fids,
            tile_pix_mask,
            tile_pix_cs,
            pix_map,
            num_s,
            48,
            48,
            16,
            3,
            3,
        )
        top_s, _ = rasterize_top_contributing_gaussian_ids_sparse(
            m2d,
            conics,
            o[None],
            active,
            s_off,
            s_fids,
            tile_pix_mask,
            tile_pix_cs,
            pix_map,
            4,
            48,
            48,
            16,
            3,
            3,
        )
        return s_rgb, s_alp, num_d, ids_d, w_d, top_d, topw_d, num_s, ids_s, top_s

    outs = jit_sparse_and_queries(means, quats, scales, opas, colors)
    assert outs[0].shape == (4, 3)
    assert outs[7].shape == (4,)

    # LiDAR isect_tiles_lidar under @jax.jit
    n_rows, n_cols = 8, 16
    lidar_base = RowOffsetStructuredSpinningLidarModelParameters(
        row_elevations_rad=jnp.linspace(0.3, -0.3, n_rows, dtype=jnp.float32),
        column_azimuths_rad=jnp.linspace(0.4, -0.4, n_cols, dtype=jnp.float32),
        row_azimuth_offsets_rad=jnp.zeros((n_rows,), dtype=jnp.float32),
        spinning_direction=SpinningDirection.CLOCKWISE,
        spinning_frequency_hz=10.0,
    )
    a2c = compute_lidar_angles_to_columns_map(lidar_base)
    tiling = compute_lidar_tiling(lidar_base)
    lidar_ext = RowOffsetStructuredSpinningLidarModelParametersExt(
        params=lidar_base, angles_to_columns_map=a2c, tiling=tiling
    )

    @jax.jit
    def jit_lidar_isect(m2d_l, rad_l, dep_l):
        return isect_tiles_lidar(lidar_ext, m2d_l, rad_l, dep_l, sort=True)

    m2d_l = jnp.zeros((1, 8, 2), dtype=jnp.float32)
    rad_l = jnp.full((1, 8, 2), 0.05, dtype=jnp.float32)
    dep_l = jnp.linspace(1.0, 5.0, 8, dtype=jnp.float32)[None]
    nt_l, ids_l, fids_l = jit_lidar_isect(m2d_l, rad_l, dep_l)
    assert nt_l.shape == (1, 8)
    assert ids_l.shape == fids_l.shape


# ---------------------------------------------------------------------------
# 5. CuTe GPU kernel parity tests (2DGS, Eval3D, Projection, SH)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.cute
def test_cute_2dgs_parity_fwd_bwd():
    if not _has_cute_gpu():
        pytest.skip("CUDA + CUTLASS CuTe DSL required")
    from splatax._impl.rasterize_2dgs import _fully_fused_projection_2dgs, _rasterize_to_pixels_2dgs
    from splatax.kernels.rasterize_2dgs import rasterize_2dgs_cute

    means, quats, scales, opas, colors, vm, K = _sample_scene(48, 64, 64, seed=11)
    radii, m2d, depths, rt, normals = _fully_fused_projection_2dgs(
        means, quats, scales, vm, K, 64, 64
    )
    _, isect_ids, fids = isect_tiles(m2d, radii, depths, 16, 4, 4)
    offsets = isect_offset_encode(isect_ids, 1, 4, 4)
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
    from splatax._impl.rasterize_eval3d import _eval3d_rays, _rasterize_to_pixels_eval3d_extra
    from splatax.kernels.rasterize_eval3d import rasterize_eval3d_cute

    means, quats, scales, opas, colors, vm, K = _sample_scene(48, 64, 64, seed=19)
    radii, m2d, depths, _, _ = splatax.fully_fused_projection_with_ut(
        means, quats, scales, opas, vm, K, 64, 64
    )
    _, isect_ids, fids = isect_tiles(m2d, radii, depths, 16, 4, 4)
    offsets = isect_offset_encode(isect_ids, 1, 4, 4)
    bg = jnp.array([[0.15, 0.25, 0.35]], dtype=jnp.float32)
    ray_o, ray_d, ray_valid = _eval3d_rays(
        vm,
        K,
        64,
        64,
        "pinhole",
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        splatax.RollingShutterType.GLOBAL,
        None,
    )

    oj = _rasterize_to_pixels_eval3d_extra(
        means,
        quats,
        scales,
        colors[None],
        opas[None],
        vm,
        K,
        64,
        64,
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
            vm,
            K,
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
    from splatax._impl.projection import _fully_fused_projection
    from splatax._impl.sh import _spherical_harmonics
    from splatax._math import _quat_scale_to_covar_preci
    from splatax.kernels.projection import fully_fused_projection_cute
    from splatax.kernels.sh import spherical_harmonics_cute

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
    from simple_viewer import UnifiedViewerRenderer, _synthetic_splats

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

    spl = _synthetic_splats(num_points=64)
    cam = splatax.data.ColmapCamera(
        world_to_camera=np.eye(4, dtype=np.float32)
        + np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 3.2], [0, 0, 0, 0]], dtype=np.float32),
        fx=48.0,
        fy=48.0,
        cx=24.0,
        cy=24.0,
        width=48,
        height=48,
    )
    assert UnifiedViewerRenderer(spl, mode="3dgs").render(cam).shape == (48, 48, 3)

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
