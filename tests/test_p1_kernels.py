# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""P1.1 GPU kernel parity and gradient tests (3DGUT UT projection, Spinning LiDAR, Eval3D)."""

from __future__ import annotations

import contextlib
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from splatax._src.backend import cute_available
from splatax._src.cameras import (
    BivariateWindshieldModelParameters,
    ExternalDistortionReferencePolynomial,
    FThetaCameraDistortionParameters,
    FThetaPolynomialType,
    RollingShutterType,
    UnscentedTransformParameters,
    make_identity_horizontal_poly,
    make_identity_vertical_poly,
)
from splatax._src.lidar import (
    RowOffsetStructuredSpinningLidarModelParameters,
    RowOffsetStructuredSpinningLidarModelParametersExt,
    SpinningDirection,
    compute_angles_to_columns_map as compute_lidar_angles_to_columns_map,
    compute_tiling as compute_lidar_tiling,
)
from splatax._src.numerics import _quat_to_rotmat
from splatax._src.ops.intersection import (
    encode_tile_offsets,
    intersect_tiles,
    intersect_tiles_lidar,
)
from splatax._src.ops.projection import project_3dgut
from splatax._src.ops.rasterization import rasterize_3dgut_extra
from splatax._src.rendering.gaussians_3d import rasterization

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.cute,
    pytest.mark.skipif(not cute_available(), reason="CuTe GPU backend required"),
]


@contextlib.contextmanager
def use_backend(name: str):
    prev = os.environ.get("SPLATAX_BACKEND")
    os.environ["SPLATAX_BACKEND"] = name
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("SPLATAX_BACKEND", None)
        else:
            os.environ["SPLATAX_BACKEND"] = prev


def _make_scene(seed: int = 0, B: int = 1, C: int = 2, N: int = 24, W: int = 32, H: int = 24):
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    means = jax.random.uniform(k1, (B, N, 3), minval=-0.7, maxval=0.7, dtype=jnp.float32)
    means = means.at[..., 2].set(
        jax.random.uniform(k2, (B, N), minval=2.5, maxval=5.0, dtype=jnp.float32)
    )
    quats = jax.random.normal(k3, (B, N, 4), dtype=jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jax.random.uniform(k4, (B, N, 3), minval=0.06, maxval=0.18, dtype=jnp.float32)
    opacities = jax.random.uniform(k5, (B, N), minval=0.3, maxval=0.85, dtype=jnp.float32)
    colors = jax.random.uniform(
        jax.random.PRNGKey(seed + 100), (B, C, N, 3), minval=0.1, maxval=0.9, dtype=jnp.float32
    )

    viewmats = []
    for b in range(B):
        v_b = []
        for c in range(C):
            ang = 0.08 * (c - 0.5 * (C - 1)) + 0.03 * b
            ca, sa = float(np.cos(ang)), float(np.sin(ang))
            vm = np.eye(4, dtype=np.float32)
            vm[0, 0], vm[0, 2], vm[2, 0], vm[2, 2] = ca, sa, -sa, ca
            vm[0, 3] = 0.15 * c - 0.05 * b
            vm[1, 3] = -0.04 * c
            vm[2, 3] = 0.2
            v_b.append(vm)
        viewmats.append(v_b)
    viewmats = jnp.asarray(viewmats, dtype=jnp.float32)

    fx = float(W) * 0.9
    fy = float(H) * 0.95
    K = np.array([[fx, 0.0, W * 0.5], [0.0, fy, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    Ks = jnp.broadcast_to(jnp.asarray(K), (B, C, 3, 3)).copy()
    return means, quats, scales, opacities, colors, viewmats, Ks


def _make_se3_viewmat(rotvec: jax.Array, trans: jax.Array) -> jax.Array:
    """Build differentiable rigid W2C [4, 4] matrix from axis-angle rotvec [3] and trans [3]."""
    theta = jnp.sqrt(jnp.sum(rotvec * rotvec) + 1e-12)
    half = 0.5 * theta
    s = jnp.sin(half) / theta
    q = jnp.concatenate([jnp.cos(half)[None], rotvec * s], axis=0)
    R = _quat_to_rotmat(q)
    top = jnp.concatenate([R, trans[:, None]], axis=1)
    bot = jnp.array([[0.0, 0.0, 0.0, 1.0]], dtype=rotvec.dtype)
    return jnp.concatenate([top, bot], axis=0)


def _make_lidar_model() -> RowOffsetStructuredSpinningLidarModelParametersExt:
    row_elevations = np.linspace(np.deg2rad(15.0), np.deg2rad(-15.0), 12, dtype=np.float32)
    col_azimuths = np.linspace(np.pi - 0.1, -np.pi + 0.1, 32, dtype=np.float32)
    row_az_offsets = np.linspace(-0.015, 0.015, 12, dtype=np.float32)
    params = RowOffsetStructuredSpinningLidarModelParameters(
        row_elevations_rad=jnp.asarray(row_elevations),
        column_azimuths_rad=jnp.asarray(col_azimuths),
        row_azimuth_offsets_rad=jnp.asarray(row_az_offsets),
        spinning_direction=SpinningDirection.CLOCKWISE,
        spinning_frequency_hz=10.0,
    )
    return RowOffsetStructuredSpinningLidarModelParametersExt(
        params=params,
        angles_to_columns_map=compute_lidar_angles_to_columns_map(params),
        tiling=compute_lidar_tiling(params),
    )


def _assert_ut_proj_parity(kwargs: dict, *, atol_xy: float = 2e-3, atol_z: float = 2e-3):
    with use_backend("jax"):
        ref = project_3dgut(**kwargs)
    with use_backend("cute"):
        got = project_3dgut(**kwargs)
    ref_rad, ref_xy, ref_dep, ref_con, ref_comp = ref
    got_rad, got_xy, got_dep, got_con, got_comp = got

    ref_vis = np.asarray((ref_rad[..., 0] > 0) & (ref_rad[..., 1] > 0))
    got_vis = np.asarray((got_rad[..., 0] > 0) & (got_rad[..., 1] > 0))
    assert np.array_equal(got_vis, ref_vis), f"Visibility mismatch: {got_vis ^ ref_vis}"
    assert np.any(ref_vis), "Expected at least one visible Gaussian in parity test"

    np.testing.assert_allclose(
        np.asarray(got_rad)[ref_vis], np.asarray(ref_rad)[ref_vis], atol=1, rtol=0
    )
    np.testing.assert_allclose(
        np.asarray(got_xy)[ref_vis], np.asarray(ref_xy)[ref_vis], atol=atol_xy, rtol=1e-3
    )
    np.testing.assert_allclose(
        np.asarray(got_dep)[ref_vis], np.asarray(ref_dep)[ref_vis], atol=atol_z, rtol=1e-3
    )
    np.testing.assert_allclose(
        np.asarray(got_con)[ref_vis], np.asarray(ref_con)[ref_vis], atol=5e-3, rtol=5e-3
    )
    if ref_comp is not None:
        np.testing.assert_allclose(
            np.asarray(got_comp)[ref_vis], np.asarray(ref_comp)[ref_vis], atol=1e-4, rtol=1e-3
        )


@pytest.mark.parametrize(
    "camera_model", ["pinhole", "pinhole_distorted", "ortho", "fisheye", "ftheta_p2a", "ftheta_a2p"]
)
@pytest.mark.parametrize("global_z_order", [True, False])
def test_ut_projection_cute_parity_all_cameras(camera_model: str, global_z_order: bool):
    W, H = 64, 48
    means, quats, scales, opacities, _, viewmats, Ks = _make_scene(seed=7, B=2, C=2, N=32, W=W, H=H)
    kwargs = dict(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        viewmats=viewmats,
        Ks=Ks,
        width=W,
        height=H,
        global_z_order=global_z_order,
        ut_params=UnscentedTransformParameters(),
    )
    if camera_model == "pinhole":
        kwargs["camera_model"] = "pinhole"
    elif camera_model == "pinhole_distorted":
        kwargs["camera_model"] = "pinhole"
        kwargs["radial_coeffs"] = jnp.broadcast_to(
            jnp.array([-0.08, 0.02, -0.005, 0.01, -0.003, 0.001], dtype=jnp.float32), (2, 2, 6)
        )
        kwargs["tangential_coeffs"] = jnp.broadcast_to(
            jnp.array([0.003, -0.002], dtype=jnp.float32), (2, 2, 2)
        )
        kwargs["thin_prism_coeffs"] = jnp.broadcast_to(
            jnp.array([0.001, -0.001, 0.0005, -0.0005], dtype=jnp.float32), (2, 2, 4)
        )
    elif camera_model == "ortho":
        kwargs["camera_model"] = "ortho"
        # Ortho projection does not divide by z; scale focal length to map [-0.7, 0.7] into viewport
        K_ortho = np.array(
            [[W * 0.32, 0.0, W * 0.5], [0.0, H * 0.32, H * 0.5], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        kwargs["Ks"] = jnp.broadcast_to(jnp.asarray(K_ortho), (2, 2, 3, 3)).copy()
    elif camera_model == "fisheye":
        kwargs["camera_model"] = "fisheye"
        kwargs["radial_coeffs"] = jnp.broadcast_to(
            jnp.array([0.05, -0.02, 0.004, -0.001], dtype=jnp.float32), (2, 2, 4)
        )
    elif camera_model == "ftheta_p2a":
        kwargs["camera_model"] = "ftheta"
        kwargs["ftheta_coeffs"] = FThetaCameraDistortionParameters(
            reference_poly=FThetaPolynomialType.PIXELDIST_TO_ANGLE,
            pixeldist_to_angle_poly=[0.0, 1.0 / 50.0, 0.0, 1e-6, 0.0, 0.0],
            angle_to_pixeldist_poly=[0.0, 50.0, 0.0, -50.0 * 1e-6 * 2500.0, 0.0, 0.0],
            max_angle=1.3,
            linear_cde=[1.02, 0.01, -0.01],
        )
    elif camera_model == "ftheta_a2p":
        kwargs["camera_model"] = "ftheta"
        kwargs["ftheta_coeffs"] = FThetaCameraDistortionParameters(
            reference_poly=FThetaPolynomialType.ANGLE_TO_PIXELDIST,
            pixeldist_to_angle_poly=[0.0, 1.0 / 50.0, 0.0, 0.0, 0.0, 0.0],
            angle_to_pixeldist_poly=[0.0, 50.0, 0.0, -3.5, 0.0, 0.2],
            max_angle=1.3,
            linear_cde=[0.98, -0.01, 0.02],
        )

    _assert_ut_proj_parity(kwargs)


def test_ut_projection_fisheye_jit_no_host_sync():
    """Verify fisheye max_angle solver & CuTe UT projection trace cleanly under @jax.jit."""
    W, H = 48, 36
    means, quats, scales, opacities, _, viewmats, Ks = _make_scene(seed=9, B=1, C=1, N=16, W=W, H=H)
    rad = jnp.array([[[-0.08, 0.01, -0.002, 0.0005]]], dtype=jnp.float32)

    @jax.jit
    def _proj(m, q, s, o, vm, k, r):
        return project_3dgut(m, q, s, o, vm, k, W, H, camera_model="fisheye", radial_coeffs=r)

    with use_backend("jax"):
        ref = _proj(means, quats, scales, opacities, viewmats, Ks, rad)
    with use_backend("cute"):
        got = _proj(means, quats, scales, opacities, viewmats, Ks, rad)
    np.testing.assert_allclose(np.asarray(got[1]), np.asarray(ref[1]), atol=2e-3, rtol=1e-3)
    np.testing.assert_allclose(np.asarray(got[2]), np.asarray(ref[2]), atol=2e-3, rtol=1e-3)


@pytest.mark.parametrize(
    "rs",
    [
        RollingShutterType.ROLLING_TOP_TO_BOTTOM,
        RollingShutterType.ROLLING_LEFT_TO_RIGHT,
        RollingShutterType.ROLLING_BOTTOM_TO_TOP,
        RollingShutterType.ROLLING_RIGHT_TO_LEFT,
    ],
)
@pytest.mark.parametrize(
    "ext_ref",
    [
        ExternalDistortionReferencePolynomial.FORWARD,
        ExternalDistortionReferencePolynomial.BACKWARD,
    ],
)
def test_ut_projection_rolling_shutter_and_windshield_cute_parity(
    rs: RollingShutterType, ext_ref: ExternalDistortionReferencePolynomial
):
    W, H = 64, 48
    means, quats, scales, opacities, _, viewmats, Ks = _make_scene(
        seed=11, B=1, C=2, N=28, W=W, H=H
    )
    # Build second pose slightly rotated + translated for rolling shutter
    ang = 0.04
    R_delta = jnp.array(
        [[np.cos(ang), 0.0, np.sin(ang)], [0.0, 1.0, 0.0], [-np.sin(ang), 0.0, np.cos(ang)]],
        dtype=jnp.float32,
    )
    viewmats_rs = viewmats.at[..., :3, :3].set(
        jnp.einsum("ij,...jk->...ik", R_delta, viewmats[..., :3, :3])
    )
    viewmats_rs = viewmats_rs.at[..., 0, 3].add(0.08)

    h_poly = make_identity_horizontal_poly(2).at[2].set(0.03)
    v_poly = make_identity_vertical_poly(2).at[4].set(-0.02)
    h_inv = make_identity_horizontal_poly(2).at[2].set(-0.03)
    v_inv = make_identity_vertical_poly(2).at[4].set(0.02)
    ext = BivariateWindshieldModelParameters(
        horizontal_poly=h_poly,
        vertical_poly=v_poly,
        horizontal_poly_inverse=h_inv,
        vertical_poly_inverse=v_inv,
        reference_poly=ext_ref,
    )
    kwargs = dict(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        viewmats=viewmats,
        Ks=Ks,
        width=W,
        height=H,
        camera_model="pinhole",
        rolling_shutter=rs,
        viewmats_rs=viewmats_rs,
        external_distortion_coeffs=ext,
    )
    _assert_ut_proj_parity(kwargs, atol_xy=3e-3, atol_z=3e-3)


def test_lidar_ut_isect_and_eval3d_cute_vs_jax_parity_and_grads():
    """Verify LiDAR UT projection, angular tiling isect, and Eval3D fwd+bwd CuTe vs Pure JAX."""
    lidar = _make_lidar_model()
    W, H = lidar.n_columns, lidar.n_rows
    key = jax.random.PRNGKey(21)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    N = 40
    # Place Gaussians all around the LiDAR, including across the +/-pi azimuth wrap seam!
    az = jax.random.uniform(k1, (N,), minval=-jnp.pi, maxval=jnp.pi, dtype=jnp.float32)
    az = az.at[:6].set(jnp.array([-3.12, -3.10, 3.12, 3.10, -3.13, 3.13], dtype=jnp.float32))
    el = jax.random.uniform(k2, (N,), minval=-0.22, maxval=0.22, dtype=jnp.float32)
    rng = jax.random.uniform(k3, (N,), minval=3.0, maxval=12.0, dtype=jnp.float32)
    means = jnp.stack(
        [rng * jnp.cos(el) * jnp.cos(az), rng * jnp.cos(el) * jnp.sin(az), rng * jnp.sin(el)],
        axis=-1,
    )
    quats = jax.random.normal(k4, (N, 4), dtype=jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jax.random.uniform(k5, (N, 3), minval=0.35, maxval=0.85, dtype=jnp.float32)
    opacities = jnp.full((N,), 0.65, dtype=jnp.float32)
    colors = jax.random.uniform(jax.random.PRNGKey(22), (1, N, 4), minval=0.1, maxval=0.9)
    bg = jnp.array([[0.1, 0.2, 0.3, 0.4]], dtype=jnp.float32)

    rotvec = jnp.array([0.05, -0.03, 0.08], dtype=jnp.float32)
    trans = jnp.array([0.1, -0.15, 0.05], dtype=jnp.float32)
    viewmats = _make_se3_viewmat(rotvec, trans)[None]
    Ks = jnp.eye(3, dtype=jnp.float32)[None]

    # 1. UT projection parity for lidar
    _assert_ut_proj_parity(
        dict(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            viewmats=viewmats,
            Ks=Ks,
            width=W,
            height=H,
            camera_model="lidar",
            lidar_coeffs=lidar,
        ),
        atol_xy=5e-3,
        atol_z=5e-3,
    )

    # 2. Angular tiling intersection parity (including fixed max_isects under jit)
    with use_backend("jax"):
        rad_ref, xy_ref, dep_ref, _, _ = project_3dgut(
            means,
            quats,
            scales,
            opacities,
            viewmats,
            Ks,
            W,
            H,
            camera_model="lidar",
            lidar_coeffs=lidar,
        )
        tpg_ref, isect_ids_ref, fids_ref = intersect_tiles_lidar(lidar, xy_ref, rad_ref, dep_ref)
        off_ref = encode_tile_offsets(
            isect_ids_ref, 1, lidar.tiling.n_bins_azimuth, lidar.tiling.n_bins_elevation
        )

    with use_backend("cute"):
        tpg_cute, isect_ids_cute, fids_cute = intersect_tiles_lidar(lidar, xy_ref, rad_ref, dep_ref)
        off_cute = encode_tile_offsets(
            isect_ids_cute, 1, lidar.tiling.n_bins_azimuth, lidar.tiling.n_bins_elevation
        )

    np.testing.assert_array_equal(np.asarray(tpg_cute), np.asarray(tpg_ref))
    np.testing.assert_array_equal(np.asarray(off_cute), np.asarray(off_ref))
    np.testing.assert_array_equal(np.asarray(fids_cute), np.asarray(fids_ref))

    # Fixed max_isects under @jax.jit
    @jax.jit
    def _jit_isect(xy, rad, dep):
        return intersect_tiles_lidar(lidar, xy, rad, dep, max_isects=2048)

    with use_backend("cute"):
        tpg_jit, _ids_jit, fids_jit = _jit_isect(xy_ref, rad_ref, dep_ref)
    n_real = int(fids_ref.shape[0])
    np.testing.assert_array_equal(np.asarray(tpg_jit), np.asarray(tpg_ref))
    np.testing.assert_array_equal(np.asarray(fids_jit)[:n_real], np.asarray(fids_ref))
    assert np.all(np.asarray(fids_jit)[n_real:] == -1)

    # 3. Eval3D LiDAR forward + backward (including SE(3) camera pose grads!)
    def _lidar_loss(m, q, s, col, op, b, rv, tr):
        vm = _make_se3_viewmat(rv, tr)[None]
        rgb, alpha, last_id, cnt, norm = rasterize_3dgut_extra(
            m,
            q,
            s,
            col,
            op[None],
            vm,
            Ks,
            W,
            H,
            16,
            off_ref,
            fids_ref,
            backgrounds=b,
            camera_model="lidar",
            lidar_coeffs=lidar,
            use_hit_distance=True,
            return_normals=True,
            return_sample_counts=True,
            return_last_ids=True,
        )
        loss = (
            jnp.sum(rgb * jnp.linspace(0.5, 1.5, rgb.size, dtype=jnp.float32).reshape(rgb.shape))
            + 0.3 * jnp.sum(alpha)
            + 0.2 * jnp.sum(norm * norm)
        )
        return loss, (rgb, alpha, norm, last_id, cnt)

    args = (means, quats, scales, colors, opacities, bg, rotvec, trans)
    with use_backend("jax"):
        (loss_ref, aux_ref), grads_ref = jax.value_and_grad(
            _lidar_loss, argnums=tuple(range(8)), has_aux=True
        )(*args)
    with use_backend("cute"):
        (loss_cute, aux_cute), grads_cute = jax.value_and_grad(
            _lidar_loss, argnums=tuple(range(8)), has_aux=True
        )(*args)

    rgb_ref, a_ref, n_ref, last_ref, cnt_ref = aux_ref
    rgb_cute, a_cute, n_cute, last_cute, cnt_cute = aux_cute
    assert float(jnp.sum(a_ref)) > 1.0, "Expected non-trivial LiDAR coverage"
    np.testing.assert_allclose(np.asarray(rgb_cute), np.asarray(rgb_ref), atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(np.asarray(a_cute), np.asarray(a_ref), atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(np.asarray(n_cute), np.asarray(n_ref), atol=3e-4, rtol=3e-4)
    np.testing.assert_array_equal(np.asarray(last_cute), np.asarray(last_ref))
    np.testing.assert_array_equal(np.asarray(cnt_cute), np.asarray(cnt_ref))
    np.testing.assert_allclose(float(loss_cute), float(loss_ref), atol=1e-3, rtol=1e-4)

    names = ("means", "quats", "scales", "colors", "opacities", "bg", "rotvec", "trans")
    for name, g_c, g_r in zip(names, grads_cute, grads_ref, strict=True):
        np.testing.assert_allclose(
            np.asarray(g_c),
            np.asarray(g_r),
            atol=3e-3,
            rtol=3e-3,
            err_msg=f"LiDAR Eval3D grad mismatch for {name}",
        )
        assert float(jnp.linalg.norm(g_c)) > 1e-4, f"Expected non-zero LiDAR grad for {name}"


@pytest.mark.parametrize("tile_size,cdim", [(8, 3), (16, 3), (8, 4), (16, 5)])
@pytest.mark.parametrize("mode", ["pinhole", "custom_rays", "fisheye"])
def test_eval3d_tile8_aos_and_camera_ray_grads_parity(tile_size: int, cdim: int, mode: str):
    """Verify Eval3D tile_size=8 AoS 1-warp, tile_size=16 AoS 4-warp, generic cdim=5, and cam/ray grads."""
    W, H = 24, 20
    means, quats, scales, opacities, _colors_3, _viewmats, Ks = _make_scene(
        seed=33 + tile_size + cdim, B=1, C=2, N=20, W=W, H=H
    )
    colors = jax.random.uniform(
        jax.random.PRNGKey(99 + cdim), (1, 2, 20, cdim), minval=0.1, maxval=0.9, dtype=jnp.float32
    )
    bg = jnp.full((1, 2, cdim), 0.15, dtype=jnp.float32)
    tw = (W + tile_size - 1) // tile_size
    th = (H + tile_size - 1) // tile_size
    masks = jnp.ones((1, 2, th, tw), dtype=jnp.bool_).at[0, 1, 0, 0].set(False)
    use_hd = cdim == 4

    rotvecs = jnp.array([[0.04, -0.05, 0.02], [-0.03, 0.06, -0.01]], dtype=jnp.float32)
    transs = jnp.array([[0.05, -0.02, 0.15], [-0.08, 0.04, 0.25]], dtype=jnp.float32)
    vm0 = jnp.stack([_make_se3_viewmat(rotvecs[c], transs[c]) for c in range(2)], axis=0)[None]
    rad_fish = jnp.broadcast_to(jnp.array([0.04, -0.01, 0.0, 0.0], dtype=jnp.float32), (1, 2, 4))

    cam_model = "fisheye" if mode == "fisheye" else "pinhole"
    with use_backend("cute"):
        rad, xy, dep, _, _ = project_3dgut(
            means,
            quats,
            scales,
            opacities,
            vm0,
            Ks,
            W,
            H,
            camera_model=cam_model,
            radial_coeffs=rad_fish if mode == "fisheye" else None,
        )
        _, isect_ids, fids = intersect_tiles(xy, rad, dep, tile_size, tw, th)
        offsets = encode_tile_offsets(isect_ids, 2, tw, th)

    # Custom rays for custom_rays mode
    yy, xx = jnp.meshgrid(
        (jnp.arange(H, dtype=jnp.float32) + 0.5 - H * 0.5) / (H * 0.9),
        (jnp.arange(W, dtype=jnp.float32) + 0.5 - W * 0.5) / (W * 0.9),
        indexing="ij",
    )
    d_base = jnp.stack([xx, yy, jnp.ones_like(xx)], axis=-1)
    d_base = d_base / jnp.linalg.norm(d_base, axis=-1, keepdims=True)
    o_base = jnp.zeros_like(d_base).at[..., 2].set(-0.2)
    custom_rays = jnp.broadcast_to(
        jnp.concatenate([o_base, d_base], axis=-1)[None, None], (1, 2, H, W, 6)
    ).copy()

    w_rgb = jax.random.normal(jax.random.PRNGKey(123), (1, 2, H, W, cdim), dtype=jnp.float32)
    w_a = jax.random.normal(jax.random.PRNGKey(124), (1, 2, H, W, 1), dtype=jnp.float32)
    w_n = jax.random.normal(jax.random.PRNGKey(125), (1, 2, H, W, 3), dtype=jnp.float32)

    def _loss(m, q, s, col, op, b, rvs, trs, k_mat, r_custom):
        vm = jnp.stack([_make_se3_viewmat(rvs[c], trs[c]) for c in range(2)], axis=0)[None]
        rgb, alpha, last_id, cnt, norm = rasterize_3dgut_extra(
            m,
            q,
            s,
            col,
            op[:, None, :].repeat(2, axis=1),
            vm,
            k_mat,
            W,
            H,
            tile_size,
            offsets,
            fids,
            backgrounds=b,
            masks=masks,
            camera_model=cam_model,
            rays=r_custom if mode == "custom_rays" else None,
            radial_coeffs=rad_fish if mode == "fisheye" else None,
            use_hit_distance=use_hd,
            return_normals=True,
            return_sample_counts=True,
            return_last_ids=True,
        )
        val = jnp.sum(rgb * w_rgb) + jnp.sum(alpha * w_a) + jnp.sum(norm * w_n)
        return val, (rgb, alpha, norm, last_id, cnt)

    args = (means, quats, scales, colors, opacities, bg, rotvecs, transs, Ks, custom_rays)
    with use_backend("jax"):
        (_v_ref, aux_ref), g_ref = jax.value_and_grad(
            _loss, argnums=tuple(range(10)), has_aux=True
        )(*args)
    with use_backend("cute"):
        (_v_cute, aux_cute), g_cute = jax.value_and_grad(
            _loss, argnums=tuple(range(10)), has_aux=True
        )(*args)

    for idx, label in enumerate(("rgb", "alpha", "norm")):
        np.testing.assert_allclose(
            np.asarray(aux_cute[idx]),
            np.asarray(aux_ref[idx]),
            atol=3e-4,
            rtol=3e-4,
            err_msg=f"Eval3D fwd mismatch ({label}) tile={tile_size} cdim={cdim} mode={mode}",
        )
    np.testing.assert_array_equal(np.asarray(aux_cute[3]), np.asarray(aux_ref[3]))
    np.testing.assert_array_equal(np.asarray(aux_cute[4]), np.asarray(aux_ref[4]))

    names = (
        "means",
        "quats",
        "scales",
        "colors",
        "opacities",
        "bg",
        "rotvecs",
        "transs",
        "Ks",
        "rays",
    )
    for name, gc, gr in zip(names, g_cute, g_ref, strict=True):
        np.testing.assert_allclose(
            np.asarray(gc),
            np.asarray(gr),
            atol=4e-3,
            rtol=4e-3,
            err_msg=f"Eval3D grad mismatch ({name}) tile={tile_size} cdim={cdim} mode={mode}",
        )
    if mode == "custom_rays":
        assert float(jnp.linalg.norm(g_cute[9])) > 1e-3
    else:
        assert float(jnp.linalg.norm(g_cute[6])) > 1e-3  # rotvecs
        assert float(jnp.linalg.norm(g_cute[7])) > 1e-3  # transs
        assert float(jnp.linalg.norm(g_cute[8])) > 1e-4  # Ks


def test_eval3d_camera_grads_finite_diff():
    """Verify CuTe Eval3D camera pose (rotvec, trans) and K gradients against finite differences."""
    W, H = 16, 16
    means, quats, scales, opacities, colors, _, Ks = _make_scene(seed=77, B=1, C=1, N=8, W=W, H=H)
    rotvec = jnp.array([0.05, -0.04, 0.02], dtype=jnp.float32)
    trans = jnp.array([0.03, -0.02, 0.1], dtype=jnp.float32)
    vm0 = _make_se3_viewmat(rotvec, trans)[None, None]

    with use_backend("cute"):
        rad, xy, dep, _, _ = project_3dgut(means, quats, scales, opacities, vm0, Ks, W, H)
        _, isect_ids, fids = intersect_tiles(xy, rad, dep, 8, 2, 2)
        offsets = encode_tile_offsets(isect_ids, 1, 2, 2)

    w = jax.random.normal(jax.random.PRNGKey(78), (1, 1, H, W, 3), dtype=jnp.float32)

    def _f(rv, tr, fx_fy_cx_cy):
        vm = _make_se3_viewmat(rv, tr)[None, None]
        K_mat = jnp.array(
            [
                [fx_fy_cx_cy[0], 0.0, fx_fy_cx_cy[2]],
                [0.0, fx_fy_cx_cy[1], fx_fy_cx_cy[3]],
                [0.0, 0.0, 1.0],
            ],
            dtype=jnp.float32,
        )[None, None]
        rgb, _, _, _, _ = rasterize_3dgut_extra(
            means,
            quats,
            scales,
            colors,
            opacities[:, None, :],
            vm,
            K_mat,
            W,
            H,
            8,
            offsets,
            fids,
        )
        return jnp.sum(rgb * w)

    intr = jnp.array([Ks[0, 0, 0, 0], Ks[0, 0, 1, 1], Ks[0, 0, 0, 2], Ks[0, 0, 1, 2]])
    with use_backend("jax"):
        g_rv_ref, g_tr_ref, g_intr_ref = jax.grad(_f, argnums=(0, 1, 2))(rotvec, trans, intr)
    with use_backend("cute"):
        g_rv, g_tr, g_intr = jax.grad(_f, argnums=(0, 1, 2))(rotvec, trans, intr)
        np.testing.assert_allclose(np.asarray(g_rv), np.asarray(g_rv_ref), atol=2e-3, rtol=2e-3)
        np.testing.assert_allclose(np.asarray(g_tr), np.asarray(g_tr_ref), atol=2e-3, rtol=2e-3)
        np.testing.assert_allclose(np.asarray(g_intr), np.asarray(g_intr_ref), atol=2e-3, rtol=2e-3)

        for idx, (val, grad, name, eps) in enumerate(
            [
                (rotvec, g_rv, "rotvec", 2e-4),
                (trans, g_tr, "trans", 5e-4),
                (intr, g_intr, "intrinsics", 1e-3),
            ]
        ):
            fd = np.zeros_like(np.asarray(val))
            for i in range(val.size):
                e = jnp.zeros_like(val).at[i].set(eps)
                args_p = [rotvec, trans, intr]
                args_m = [rotvec, trans, intr]
                args_p[idx] = val + e
                args_m[idx] = val - e
                fd[i] = float(_f(*args_p) - _f(*args_m)) / (2.0 * eps)
            np.testing.assert_allclose(
                np.asarray(grad),
                fd,
                atol=5e-2,
                rtol=5e-2,
                err_msg=f"Finite-diff mismatch for {name}",
            )


def test_rasterization_3dgut_camera_grad_end_to_end():
    """High-level rasterization(..., with_eval3d=True) produces exact camera gradients."""
    W, H = 24, 24
    means, quats, scales, opacities, colors, _, Ks = _make_scene(seed=88, B=1, C=1, N=12, W=W, H=H)
    rotvec = jnp.array([0.02, -0.03, 0.01], dtype=jnp.float32)
    trans = jnp.array([0.0, 0.0, 0.1], dtype=jnp.float32)

    def _run(rv, tr, k_mat):
        vm = _make_se3_viewmat(rv, tr)[None]
        rgb, alpha, _ = rasterization(
            means[0],
            quats[0],
            scales[0],
            opacities[0],
            colors[0, 0],
            vm,
            k_mat,
            W,
            H,
            tile_size=8,
            packed=False,
            with_ut=True,
            with_eval3d=True,
        )
        return jnp.sum(rgb * rgb) + 0.5 * jnp.sum(alpha)

    with use_backend("jax"):
        g_ref = jax.grad(_run, argnums=(0, 1, 2))(rotvec, trans, Ks[0])
    with use_backend("cute"):
        g_cute = jax.grad(_run, argnums=(0, 1, 2))(rotvec, trans, Ks[0])

    for name, gc, gr in zip(("rotvec", "trans", "Ks"), g_cute, g_ref, strict=True):
        np.testing.assert_allclose(
            np.asarray(gc), np.asarray(gr), atol=5e-3, rtol=5e-3, err_msg=name
        )
        assert float(jnp.linalg.norm(gc)) > 1e-4
