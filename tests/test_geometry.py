# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for splatax.geometry (quaternions, poses and their interpolation) and _src.numerics."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import splatax.geometry as G
from splatax._src.numerics import SafeNormalize, compute_inverse_polynomial, safe_normalize
from splatax.geometry import DynamicPose, Pose, interpolate_poses


def _rand_quat(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    return G.quat_normalize(jax.random.normal(key, (*shape, 4), dtype=jnp.float32))


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
@pytest.mark.parametrize("boundary", [2**31, 2**32])
def test_pose_interpolation_of_times_that_wrap_around(dtype, boundary):
    # Without x64, 64-bit microseconds wrap around to 32 bits every 72 minutes.
    times = np.array([boundary - 100_000, boundary + 100_000], dtype)
    query = np.array([boundary + d for d in (-150_000, -50_000, 50_000, 150_000)], dtype)
    keys = Pose(jnp.array([[0.0] * 3, [1.0] * 3]), jnp.array([[1.0, 0.0, 0.0, 0.0]] * 2))
    pose = interpolate_poses(query, times, keys)
    np.testing.assert_allclose(pose.translation[:, 0], [0.0, 0.25, 0.75, 1.0], atol=1e-6)


def test_pose_interpolation_keeps_microseconds():
    keys = Pose(jnp.array([[0.0] * 3, [1.0] * 3]), jnp.array([[1.0, 0.0, 0.0, 0.0]] * 2))
    with jax.enable_x64(True):
        start = 1_700_000_000_000_000
        pose = interpolate_poses(start + 5000, jnp.array([start, start + 10000]), keys)
        np.testing.assert_allclose(pose.translation, 0.5)


def test_pose_interpolation_of_tracks():
    # Tracks with 3, 1 and 2 keyframes, padded by the last one.
    key_times = jnp.array([[0.0, 1.0, 3.0], [1.0, 1.0, 1.0], [0.0, 2.0, 2.0]])
    x = jnp.array([[0.0, 1.0, 5.0], [7.0, 7.0, 7.0], [0.0, 8.0, 8.0]])
    half_turns = jnp.array([[0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.0, 0.5, 0.5]])
    keys = Pose(
        x[..., None] * jnp.ones(3),
        G.quat_from_axis_angle(jnp.array([0.0, 0.0, 1.0]), jnp.pi * half_turns),
    )
    interpolate = jax.vmap(interpolate_poses, in_axes=(None, 0, 0))
    for time, translations, turns in (
        (-1.0, [0.0, 7.0, 0.0], [0.0, 1.0, 0.0]),
        (0.5, [0.5, 7.0, 2.0], [0.5, 1.0, 0.125]),
        (2.0, [3.0, 7.0, 8.0], [1.0, 1.0, 0.5]),
        (9.0, [5.0, 7.0, 8.0], [1.0, 1.0, 0.5]),
    ):
        poses = interpolate(time, key_times, keys)
        np.testing.assert_allclose(poses.translation[:, 0], translations, atol=1e-6)
        angles = G.quat_angular_distance(poses.rotation, jnp.array([1.0, 0.0, 0.0, 0.0]))
        np.testing.assert_allclose(angles, np.pi * np.array(turns), atol=1e-5)


def test_quaternion_all_ops_and_grads():
    k1, k2, k3 = jax.random.split(jax.random.key(0), 3)
    q1 = _rand_quat(k1, (16,))
    q2 = _rand_quat(k2, (16,))
    v = jax.random.normal(k3, (16, 3), dtype=jnp.float32)
    identity = jnp.array([1.0, 0.0, 0.0, 0.0])

    assert jnp.array_equal(G.quat_normalize(jnp.zeros((2, 4))), jnp.stack([identity] * 2))
    assert jnp.allclose(G.quat_multiply(q1, G.quat_conjugate(q1)), identity, atol=1e-5)

    # Rotate vector matches matrix multiply
    R1 = G.quat_to_matrix(q1)
    assert jnp.allclose(G.quat_rotate(q1, v), jnp.einsum("nij,nj->ni", R1, v), atol=1e-5)
    assert jnp.allclose(
        G.quat_to_matrix(G.quat_multiply(q1, q2)), R1 @ G.quat_to_matrix(q2), atol=1e-5
    )
    assert jnp.allclose(G.quat_to_matrix(G.quat_from_matrix(R1)), R1, atol=1e-5)
    # Leading dimensions broadcast.
    assert jnp.allclose(G.quat_rotate(q1[:, None], v)[3, 5], G.quat_rotate(q1[3], v[5]), atol=1e-6)

    # Axis-angle and angular distance, also of angles whose cosine rounds to 1
    axes = v / jnp.linalg.norm(v, axis=-1, keepdims=True)
    angles = jnp.geomspace(1e-6, 3.0, 16, dtype=jnp.float32)
    q_aa = G.quat_from_axis_angle(axes, angles)
    assert jnp.allclose(G.quat_angular_distance(q1, G.quat_multiply(q1, q_aa)), angles, atol=1e-6)
    grads = jax.grad(lambda q: jnp.sum(G.quat_angular_distance(q, identity)))(jnp.stack([identity]))
    assert jnp.all(grads == 0.0)

    # SLERP, LERP
    assert jnp.allclose(G.quat_to_matrix(G.quat_slerp(q1, q2, 0.0)), R1, atol=1e-5)
    assert jnp.allclose(
        G.quat_to_matrix(G.quat_slerp(q1, q2, 1.0)), G.quat_to_matrix(q2), atol=1e-5
    )
    total = G.quat_angular_distance(q1, q2)
    for t in (0.25, 0.5):
        qm = G.quat_slerp(q1, q2, t)
        assert jnp.allclose(jnp.linalg.norm(qm, axis=-1), 1.0, atol=1e-5)
        assert jnp.allclose(G.quat_angular_distance(q1, qm), t * total, atol=1e-5)
    middle = G.quat_angular_distance(G.quat_lerp(q1, q2, 0.5), G.quat_slerp(q1, q2, 0.5))
    assert jnp.allclose(middle, 0.0, atol=1e-5)

    # Gradients through rotate + slerp
    def loss_fn(qa, qb, vec):
        return jnp.sum(G.quat_rotate(G.quat_slerp(qa, qb, 0.5), vec) ** 2)

    for grad in jax.grad(loss_fn, argnums=(0, 1, 2))(q1, q2, v):
        assert jnp.all(jnp.isfinite(grad))


def test_poses():
    k1, k2, k3, k4 = jax.random.split(jax.random.key(1), 4)
    a = Pose(jax.random.normal(k1, (8, 3)), _rand_quat(k2, (8,)))
    b = Pose(jax.random.normal(k3, (8, 3)), _rand_quat(k1, (8,)))
    points = jax.random.normal(k4, (8, 3))
    eye = jnp.broadcast_to(jnp.eye(4), (8, 4, 4))

    assert jnp.allclose(a.matrix() @ a.inverse().matrix(), eye, atol=1e-5)
    assert jnp.allclose((a @ a.inverse()).matrix(), eye, atol=1e-5)
    assert jnp.allclose((a @ b).matrix(), a.matrix() @ b.matrix(), atol=1e-5)
    assert jnp.allclose(Pose.from_matrix(a.matrix()).matrix(), a.matrix(), atol=1e-5)
    assert jnp.allclose((a @ Pose.identity()).matrix(), a.matrix(), atol=1e-6)

    moved = a.apply(points)
    homogeneous = jnp.concatenate([points, jnp.ones((8, 1))], axis=-1)
    assert jnp.allclose(moved, jnp.einsum("nij,nj->ni", a.matrix(), homogeneous)[:, :3], atol=1e-5)
    assert jnp.allclose(a.apply_inverse(moved), points, atol=1e-5)
    assert jnp.allclose(a.rotate(points), moved - a.translation, atol=1e-5)

    motion = DynamicPose(a, b)
    assert jnp.allclose(motion.at(0.0).matrix(), a.matrix(), atol=1e-5)
    assert jnp.allclose(motion.at(1.0).matrix(), b.matrix(), atol=1e-5)
    assert jnp.allclose(
        motion.at(1.5).translation, 1.5 * b.translation - 0.5 * a.translation, atol=1e-5
    )
    # A pytree, so transformations of JAX apply to it.
    one = DynamicPose(*jax.tree.map(lambda x: x[0], (a, b)))
    assert one.at(jnp.linspace(0.0, 1.0, 5)).matrix().shape == (5, 4, 4)
    grads = jax.grad(lambda m: jnp.sum(m.at(0.3).apply(points) ** 2))(motion)
    assert all(jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grads))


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
