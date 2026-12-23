# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for splatax.geometry (xyzw quaternions and SE(3) poses/trajectories) and _math."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from splatax._math import SafeNormalize, compute_inverse_polynomial, safe_normalize
from splatax.geometry.functional import pose as geom_pose, quaternion as geom_quat


def _rand_quat_xyzw(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    q = jax.random.normal(key, (*shape, 4), dtype=jnp.float32)
    return geom_quat.quat_normalize_safe(q)


def test_pose_interpolation_preserves_time_differences():
    t = jnp.zeros((1, 3))
    q = jnp.array([[0.0, 0.0, 0.0, 1.0]])
    with jax.enable_x64(True):
        start = jnp.array([1_700_000_000_000_000])
        out = geom_pose.trajectory_transform_point_2poses(
            t, q, start, t + 1, q, start + 10000, t, start + 5000
        )
        np.testing.assert_allclose(out["point"], 0.5)
    mid, _ = geom_pose.se3_interpolate_tracks(
        jnp.concatenate([t, t + 1]),
        jnp.concatenate([q, q]),
        jnp.array([0, 1]),
        jnp.array([0]),
        jnp.array([2]),
        0.5,
    )
    np.testing.assert_allclose(mid, 0.5)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
@pytest.mark.parametrize("boundary", [2**31, 2**32])
def test_pose_interpolation_of_times_that_wrap_around(dtype, boundary):
    # Without x64, 64-bit microseconds wrap around to 32 bits every 72 minutes.
    times = np.array([boundary - 100_000, boundary + 100_000], dtype)
    query = np.array([boundary + d for d in (-150_000, -50_000, 50_000, 150_000)], dtype)
    fraction = np.array([-0.25, 0.25, 0.75, 1.25])
    q = jnp.tile(jnp.array([0.0, 0.0, 0.0, 1.0]), (4, 1))
    start = (jnp.zeros((4, 3)), q, np.repeat(times[:1], 4))
    end = (jnp.ones((4, 3)), q, np.repeat(times[1:], 4))
    for poses in ((*start, *end), (*end, *start)):
        out = geom_pose.trajectory_transform_point_2poses(*poses, jnp.zeros((4, 3)), query)
        np.testing.assert_allclose(out["point"][:, 0], fraction, atol=1e-6)
        assert out["out_of_bounds"].tolist() == [True, False, False, True]
    t, _ = geom_pose.se3_interpolate_tracks(
        jnp.array([[0.0] * 3, [1.0] * 3]), q[:2], times, [0] * 4, [2] * 4, query
    )
    np.testing.assert_allclose(t[:, 0], fraction.clip(0, 1), atol=1e-6)


def test_track_without_poses_is_the_identity():
    half_turn = jnp.tile(jnp.array([0.0, 0.0, 1.0, 0.0]), (3, 1))
    t, q = geom_pose.se3_interpolate_tracks(
        jnp.array([[1.0] * 3, [2.0] * 3, [30.0] * 3]),
        half_turn,
        jnp.array([0.0, 1.0, 0.0]),
        jnp.array([0, 2, 2, 3]),
        jnp.array([2, 0, 1, 0]),
        0.5,
    )
    np.testing.assert_allclose(t[:, 0], [1.5, 0.0, 30.0, 0.0])
    np.testing.assert_allclose(q[:, 3], [0.0, 1.0, 0.0, 1.0])
    np.testing.assert_allclose(q[:, 2], [1.0, 0.0, 1.0, 0.0])


def test_quaternion_all_ops_and_grads():
    k1, k2, k3 = jax.random.split(jax.random.key(0), 3)
    q1 = _rand_quat_xyzw(k1, (16,))
    q2 = _rand_quat_xyzw(k2, (16,))
    v = jax.random.normal(k3, (16, 3), dtype=jnp.float32)

    # Identity, inverse, multiply
    ident = geom_quat.quat_identity((16,), dtype=jnp.float32)
    assert jnp.allclose(ident[:, 3], 1.0)
    q1_inv = geom_quat.quat_inverse(q1)
    prod = geom_quat.quat_multiply(q1, q1_inv)
    assert jnp.allclose(jnp.abs(prod[:, 3]), 1.0, atol=1e-5)
    assert jnp.allclose(prod[:, :3], 0.0, atol=1e-5)

    # Rotate vector matches matrix multiply
    R1 = geom_quat.quat_to_matrix(q1)
    v_rot = geom_quat.quat_rotate_vector(q1, v)
    v_mat = jnp.einsum("nij,nj->ni", R1, v)
    assert jnp.allclose(v_rot, v_mat, atol=1e-5)

    # Axis-angle and angular distance
    axes = jax.random.normal(k3, (16, 3), dtype=jnp.float32)
    axes = axes / jnp.linalg.norm(axes, axis=-1, keepdims=True)
    angles = jax.random.uniform(k1, (16,), minval=0.1, maxval=1.5, dtype=jnp.float32)
    q_aa = geom_quat.quat_from_axis_angle(axes, angles)
    ang_dist = geom_quat.quat_angular_distance(ident, q_aa)
    assert jnp.allclose(ang_dist, angles, atol=1e-4)

    # SLERP, LERP, manifold interp
    t0 = jnp.zeros((16,), dtype=jnp.float32)
    t1 = jnp.ones((16,), dtype=jnp.float32)
    tm = jnp.full((16,), 0.5, dtype=jnp.float32)
    assert jnp.allclose(geom_quat.quat_to_matrix(geom_quat.quat_slerp(q1, q2, t0)), R1, atol=1e-5)
    assert jnp.allclose(
        geom_quat.quat_to_matrix(geom_quat.quat_slerp(q1, q2, t1)),
        geom_quat.quat_to_matrix(q2),
        atol=1e-5,
    )
    qm = geom_quat.quat_slerp(q1, q2, tm)
    ql = geom_quat.quat_lerp(q1, q2, 0.5)
    qman = geom_quat.quat_manifold_interp(q1, q2, tm)
    assert jnp.allclose(jnp.linalg.norm(qm, axis=-1), 1.0, atol=1e-5)
    assert jnp.allclose(jnp.linalg.norm(ql, axis=-1), 1.0, atol=1e-5)
    assert jnp.allclose(geom_quat.quat_to_matrix(qman), geom_quat.quat_to_matrix(qm), atol=1e-4)

    # Gradients through rotate + slerp
    def loss_fn(qa, qb, vec):
        q_mid = geom_quat.quat_slerp(qa, qb, tm)
        return jnp.sum(geom_quat.quat_rotate_vector(q_mid, vec) ** 2)

    g_qa, g_qb, g_v = jax.grad(loss_fn, argnums=(0, 1, 2))(q1, q2, v)
    assert jnp.all(jnp.isfinite(g_qa))
    assert jnp.all(jnp.isfinite(g_qb))
    assert jnp.all(jnp.isfinite(g_v))


def test_se3_pose_and_trajectory_ops():
    k1, k2, k3 = jax.random.split(jax.random.key(1), 3)
    t1 = jax.random.normal(k1, (8, 3), dtype=jnp.float32)
    q1 = _rand_quat_xyzw(k2, (8,))
    t2 = jax.random.normal(k3, (8, 3), dtype=jnp.float32)
    q2 = _rand_quat_xyzw(k1, (8,))

    # Matrix and inverse matrix (xyzw & wxyz)
    T1 = geom_pose.se3pose_to_matrix(t1, q1)
    T1_inv = geom_pose.se3pose_to_inverse_matrix(t1, q1, wxyz_format=False)
    eye = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32), (8, 4, 4))
    assert jnp.allclose(T1 @ T1_inv, eye, atol=1e-5)

    q1_wxyz = jnp.concatenate([q1[:, 3:4], q1[:, :3]], axis=-1)
    T1_inv_wxyz = geom_pose.se3pose_to_inverse_matrix(t1, q1_wxyz, wxyz_format=True)
    assert jnp.allclose(T1_inv, T1_inv_wxyz, atol=1e-5)

    # Compose & inverse via se3pose_from_matrix
    ti, qi = geom_pose.se3pose_from_matrix(T1_inv)
    tc, qc = geom_pose.se3pose_compose(t1, q1, ti, qi)
    assert jnp.allclose(tc, 0.0, atol=1e-5)
    assert jnp.allclose(geom_quat.quat_to_matrix(qc), eye[:, :3, :3], atol=1e-5)

    # Transform points
    pts = jax.random.normal(k2, (8, 3), dtype=jnp.float32)
    pts_tf = geom_pose.se3pose_transform_point(t1, q1, pts)
    pts_inv = geom_pose.se3pose_inverse_transform_point(t1, q1, pts_tf)
    assert jnp.allclose(pts_inv, pts, atol=1e-5)

    # 2-pose trajectory queries
    tm0 = jnp.zeros((8,), dtype=jnp.float32)
    tm1 = jnp.ones((8,), dtype=jnp.float32)
    qt = jnp.full((8,), 0.5, dtype=jnp.float32)
    res_pt = geom_pose.trajectory_transform_point_2poses(t1, q1, tm0, t2, q2, tm1, pts, qt)
    assert res_pt["point"].shape == (8, 3) and not bool(jnp.any(res_pt["out_of_bounds"]))
    res_rot = geom_pose.trajectory_get_rotation_2poses(t1, q1, tm0, t2, q2, tm1, qt)
    assert res_rot["quat"].shape == (8, 4)


def test_safe_normalize_and_inverse_poly():
    z = jnp.zeros((3,), dtype=jnp.float32)
    g = jax.grad(lambda x: jnp.sum(safe_normalize(x) * jnp.array([1.0, 2.0, 3.0])))(z)
    assert jnp.allclose(g, jnp.array([1.0, 2.0, 3.0]), atol=1e-6)
    assert jnp.allclose(SafeNormalize.apply(z), z)

    # Polynomial inversion test: f(x) = 2x + 0.1x^3
    fwd = np.array([0.0, 2.0, 0.0, 0.1, 0.0, 0.0], dtype=np.float64)
    inv = compute_inverse_polynomial(fwd, (0.0, 1.0))
    xs = np.linspace(0.0, 1.0, 20)
    ys = np.polyval(fwd[::-1], xs)
    xs_rt = np.polyval(inv[::-1], ys)
    assert np.max(np.abs(xs - xs_rt)) < 1e-4
