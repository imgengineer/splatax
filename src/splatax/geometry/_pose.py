# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""SE(3) pose and trajectory operators matching gsplat.geometry.functional.pose."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from ._quaternion import (
    quat_conjugate,
    quat_multiply,
    quat_normalize_safe,
    quat_rotate_vector,
    quat_slerp,
    quat_to_matrix,
)


def _check_t_q(translation: Array, rotation: Array) -> tuple[Array, Array]:
    t = jnp.asarray(translation)
    q = jnp.asarray(rotation)
    if t.ndim != 2 or t.shape[-1] != 3:
        raise ValueError(f"translation must have shape (N, 3), got {t.shape}")
    if q.ndim != 2 or q.shape[-1] != 4:
        raise ValueError(f"rotation must have shape (N, 4), got {q.shape}")
    if t.shape[0] != q.shape[0]:
        raise ValueError(f"batch mismatch: translation {t.shape[0]} vs rotation {q.shape[0]}")
    return t, q


def se3pose_transform_point(translation: Array, rotation: Array, point: Array) -> Array:
    """Apply SE(3) pose (t, q_xyzw) to point: R(q) @ p + t."""
    t, q = _check_t_q(translation, rotation)
    p = jnp.asarray(point)
    if p.shape != t.shape:
        raise ValueError(f"point must have shape {t.shape}, got {p.shape}")
    return quat_rotate_vector(quat_normalize_safe(q), p) + t


def se3pose_transform_direction(translation: Array, rotation: Array, direction: Array) -> Array:
    """Apply SE(3) rotation R(q) @ d (translation unused)."""
    t, q = _check_t_q(translation, rotation)
    d = jnp.asarray(direction)
    if d.shape != t.shape:
        raise ValueError(f"direction must have shape {t.shape}, got {d.shape}")
    return quat_rotate_vector(quat_normalize_safe(q), d)


def se3pose_inverse_transform_point(translation: Array, rotation: Array, point: Array) -> Array:
    """Apply inverse SE(3) pose to point: R(q)^T @ (p - t)."""
    t, q = _check_t_q(translation, rotation)
    p = jnp.asarray(point)
    if p.shape != t.shape:
        raise ValueError(f"point must have shape {t.shape}, got {p.shape}")
    return quat_rotate_vector(quat_conjugate(quat_normalize_safe(q)), p - t)


def se3pose_inverse_transform_direction(
    translation: Array, rotation: Array, direction: Array
) -> Array:
    """Apply inverse SE(3) rotation R(q)^T @ d."""
    t, q = _check_t_q(translation, rotation)
    d = jnp.asarray(direction)
    if d.shape != t.shape:
        raise ValueError(f"direction must have shape {t.shape}, got {d.shape}")
    return quat_rotate_vector(quat_conjugate(quat_normalize_safe(q)), d)


def se3pose_compose(
    parent_translation: Array,
    parent_rotation: Array,
    child_translation: Array,
    child_rotation: Array,
) -> tuple[Array, Array]:
    """Compose two SE(3) poses: parent * child."""
    pt, pq = _check_t_q(parent_translation, parent_rotation)
    ct, cq = _check_t_q(child_translation, child_rotation)
    if pt.shape[0] != ct.shape[0]:
        raise ValueError(f"batch mismatch: parent {pt.shape[0]} vs child {ct.shape[0]}")
    pq_n = quat_normalize_safe(pq)
    out_t = quat_rotate_vector(pq_n, ct) + pt
    out_q = quat_multiply(pq_n, quat_normalize_safe(cq))
    return out_t, out_q


def se3pose_to_matrix(translation: Array, rotation: Array) -> Array:
    """Convert SE(3) pose (N, 3), (N, 4) xyzw to 4x4 row-major matrices (N, 4, 4)."""
    t, q = _check_t_q(translation, rotation)
    rot = quat_to_matrix(q)  # (N, 3, 3)
    n = t.shape[0]
    mat = jnp.broadcast_to(jnp.eye(4, dtype=t.dtype), (n, 4, 4)).copy()
    mat = mat.at[:, :3, :3].set(rot)
    mat = mat.at[:, :3, 3].set(t)
    return mat


def se3pose_to_inverse_matrix(
    translation: Array,
    rotation: Array,
    wxyz_format: bool = False,
) -> Array:
    """Convert SE(3) pose to inverse 4x4 matrix [R^T | -R^T t; 0 0 0 1].

    Reads rotation as (w, x, y, z) if wxyz_format=True, else (x, y, z, w).
    """
    t, q = _check_t_q(translation, rotation)
    if wxyz_format:
        q = jnp.concatenate([q[:, 1:4], q[:, 0:1]], axis=-1)
    rot = quat_to_matrix(q)
    rot_t = jnp.swapaxes(rot, -1, -2)
    inv_t = -jnp.einsum("nij,nj->ni", rot_t, t)
    n = t.shape[0]
    mat = jnp.broadcast_to(jnp.eye(4, dtype=t.dtype), (n, 4, 4)).copy()
    mat = mat.at[:, :3, :3].set(rot_t)
    mat = mat.at[:, :3, 3].set(inv_t)
    return mat


def se3pose_from_matrix(matrix: Array) -> tuple[Array, Array]:
    """Extract (translation (N, 3), rotation (N, 4) xyzw) from (N, 4, 4) or (N, 16) matrices."""
    m = jnp.asarray(matrix)
    if m.ndim == 2 and m.shape[-1] == 16:
        m = m.reshape(m.shape[0], 4, 4)
    elif m.ndim != 3 or m.shape[-2:] != (4, 4):
        raise ValueError(f"matrix must have shape (N, 4, 4) or (N, 16), got {m.shape}")
    if m.shape[0] == 0:
        return jnp.zeros((0, 3), dtype=m.dtype), jnp.zeros((0, 4), dtype=m.dtype)

    t = m[:, :3, 3]
    r00, r01, r02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    r10, r11, r12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    r20, r21, r22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]

    t0 = r00 + r11 + r22
    t1 = r00 - r11 - r22
    t2 = r11 - r00 - r22
    t3 = r22 - r00 - r11

    s0 = jnp.sqrt(jnp.maximum(t0 + 1.0, 1e-12)) * 0.5
    m0 = 0.25 / jnp.maximum(s0, 1e-12)
    q0 = jnp.stack([(r21 - r12) * m0, (r02 - r20) * m0, (r10 - r01) * m0, s0], axis=-1)

    s1 = jnp.sqrt(jnp.maximum(t1 + 1.0, 1e-12)) * 0.5
    m1 = 0.25 / jnp.maximum(s1, 1e-12)
    q1 = jnp.stack([s1, (r01 + r10) * m1, (r02 + r20) * m1, (r21 - r12) * m1], axis=-1)

    s2 = jnp.sqrt(jnp.maximum(t2 + 1.0, 1e-12)) * 0.5
    m2 = 0.25 / jnp.maximum(s2, 1e-12)
    q2 = jnp.stack([(r01 + r10) * m2, s2, (r12 + r21) * m2, (r02 - r20) * m2], axis=-1)

    s3 = jnp.sqrt(jnp.maximum(t3 + 1.0, 1e-12)) * 0.5
    m3 = 0.25 / jnp.maximum(s3, 1e-12)
    q3 = jnp.stack([(r02 + r20) * m3, (r12 + r21) * m3, s3, (r10 - r01) * m3], axis=-1)

    ts = jnp.stack([t0, t1, t2, t3], axis=-1)
    idx = jnp.argmax(ts, axis=-1)
    qs = jnp.stack([q0, q1, q2, q3], axis=-2)
    q = jnp.take_along_axis(qs, idx[:, None, None], axis=-2)[:, 0, :]
    return t, quat_normalize_safe(q)


def _signed_times(times: float | Array) -> Array:
    """Return times as a flat array of a signed type.

    Without x64, 64-bit microseconds wrap around to 32 bits. Differences below 2^31 us (35
    minutes) stay right, so the callers compare ``a - b < 0`` instead of ``a < b``.
    """
    t = jnp.asarray(times).reshape(-1)
    if jnp.issubdtype(t.dtype, jnp.unsignedinteger):
        t = t.astype(jnp.int64 if jax.config.jax_enable_x64 else jnp.int32)
    return t


def se3_interpolate_tracks(
    pose_translations: Array,
    pose_rotations: Array,
    pose_times: Array,
    pose_offsets: Array,
    pose_counts: Array,
    query_time: float | Array,
) -> tuple[Array, Array]:
    """Interpolate packed per-track SE(3) keyframe trajectories at query_time (clamped).

    pose_translations: (M, 3), pose_rotations: (M, 4) xyzw, pose_times: (M,)|(M,1)
    pose_offsets: (C,)|(C,1), pose_counts: (C,)|(C,1), query_time: scalar or size 1 or C.
    Returns (translations (C, 3), rotations (C, 4) xyzw), the identity for a track without poses.
    """
    trans, rots = _check_t_q(pose_translations, pose_rotations)
    times = _signed_times(pose_times)
    offsets = jnp.asarray(pose_offsets, dtype=jnp.int32).reshape(-1)
    counts = jnp.asarray(pose_counts, dtype=jnp.int32).reshape(-1)
    num_tracks = offsets.shape[0]
    qt = _signed_times(query_time)
    if qt.size == 1:
        qt = jnp.broadcast_to(qt.reshape(()), (num_tracks,))
    else:
        qt = qt.reshape((num_tracks,))

    def _interp_one(offset, count, qtime):
        end = offset + count - 1
        before = qtime - times[offset] <= 0
        after = qtime - times[end] >= 0

        # Binary search lower_bound in [offset, end]
        def cond(state):
            lo, hi = state
            return lo < hi

        def body(state):
            lo, hi = state
            mid = (lo + hi) // 2
            return jax.lax.cond(times[mid] - qtime < 0, lambda: (mid + 1, hi), lambda: (lo, mid))

        hi_idx, _ = jax.lax.while_loop(cond, body, (offset, end))
        hi_idx = jnp.clip(hi_idx, offset, end)
        lo_idx = jnp.maximum(hi_idx - 1, offset)

        t0 = times[lo_idx]
        t1 = times[hi_idx]
        denom = (t1 - t0).astype(trans.dtype)
        safe_denom = jnp.where(jnp.abs(denom) > 0, denom, 1.0)
        alpha = jnp.where(
            (count <= 1) | before,
            jnp.asarray(0.0, dtype=trans.dtype),
            jnp.where(
                after,
                jnp.asarray(1.0, dtype=trans.dtype),
                jnp.where(
                    jnp.abs(denom) > 0,
                    (qtime - t0).astype(trans.dtype) / safe_denom,
                    jnp.asarray(0.0, dtype=trans.dtype),
                ),
            ),
        )
        i0 = jnp.where(before, offset, jnp.where(after, end, lo_idx))
        i1 = jnp.where(before, offset, jnp.where(after, end, hi_idx))
        out_t = (1.0 - alpha) * trans[i0] + alpha * trans[i1]
        out_q = quat_slerp(rots[i0], rots[i1], alpha)
        identity = jnp.array([0.0, 0.0, 0.0, 1.0], dtype=rots.dtype)
        return jnp.where(count > 0, out_t, 0.0), jnp.where(count > 0, out_q, identity)

    return jax.vmap(_interp_one)(offsets, counts, qt)


def _two_pose_interp(trans0, rot0, time0, trans1, rot1, time1, query_time):
    t0, q0 = _check_t_q(trans0, rot0)
    t1, q1 = _check_t_q(trans1, rot1)
    tm0 = _signed_times(time0)
    tm1 = _signed_times(time1)
    qt = _signed_times(query_time)
    swap = tm1 - tm0 < 0
    t_a = jnp.where(swap[:, None], t1, t0)
    t_b = jnp.where(swap[:, None], t0, t1)
    q_a = jnp.where(swap[:, None], q1, q0)
    q_b = jnp.where(swap[:, None], q0, q1)
    tm_a = jnp.where(swap, tm1, tm0)
    tm_b = jnp.where(swap, tm0, tm1)
    # Subtract before casting so that nearby absolute timestamps remain distinct.
    span = (tm_b - tm_a).astype(t_a.dtype)
    safe_span = jnp.where(span != 0.0, span, 1.0)
    alpha = jnp.where(span != 0.0, (qt - tm_a).astype(t_a.dtype) / safe_span, 0.0)
    out_of_bounds = (qt - tm_a < 0) | (qt - tm_b > 0)
    interp_t = (1.0 - alpha[:, None]) * t_a + alpha[:, None] * t_b
    interp_q = quat_slerp(q_a, q_b, alpha)
    return interp_t, interp_q, out_of_bounds


def trajectory_transform_point_2poses(
    trans0: Array,
    rot0: Array,
    time0: Array,
    trans1: Array,
    rot1: Array,
    time1: Array,
    point: Array,
    query_time: Array,
) -> dict[str, Array]:
    """Interpolate (or extrapolate) 2-pose trajectory and transform point."""
    interp_t, interp_q, oob = _two_pose_interp(trans0, rot0, time0, trans1, rot1, time1, query_time)
    out_point = se3pose_transform_point(interp_t, interp_q, jnp.asarray(point, dtype=jnp.float32))
    return {"point": out_point, "out_of_bounds": oob}


def trajectory_get_rotation_2poses(
    trans0: Array,
    rot0: Array,
    time0: Array,
    trans1: Array,
    rot1: Array,
    time1: Array,
    query_time: Array,
) -> dict[str, Array]:
    """Interpolate (or extrapolate) rotation quaternion along a 2-pose trajectory."""
    _, interp_q, oob = _two_pose_interp(trans0, rot0, time0, trans1, rot1, time1, query_time)
    return {"quat": interp_q, "out_of_bounds": oob}


def trajectory_transform_point_1pose(
    trans: Array,
    rot: Array,
    time: Array,
    point: Array,
    query_time: Array,
) -> dict[str, Array]:
    """Transform point by a single static pose; out_of_bounds if query_time != time."""
    t, q = _check_t_q(trans, rot)
    tm = jnp.asarray(time).reshape(-1)
    qt = jnp.asarray(query_time).reshape(-1)
    out_point = se3pose_transform_point(t, q, jnp.asarray(point, dtype=jnp.float32))
    return {"point": out_point, "out_of_bounds": qt != tm}


def frame_transform_poses_tquat(
    tquat_poses: Array,
    rotation: tuple[float, float, float, float],
    translation: tuple[float, float, float],
    scale: float,
) -> Array:
    """Apply similarity transform (rotation xyzw, translation, scale) to (N, 7) [t, q_xyzw]."""
    poses = jnp.asarray(tquat_poses, dtype=jnp.float32)
    if poses.ndim != 2 or poses.shape[-1] != 7:
        raise ValueError(f"tquat_poses must have shape (N, 7), got {poses.shape}")
    it = poses[:, :3]
    iq = poses[:, 3:7]
    fr = jnp.broadcast_to(jnp.asarray(rotation, dtype=jnp.float32), iq.shape)
    ft = jnp.asarray(translation, dtype=jnp.float32)
    fr_n = quat_normalize_safe(fr)
    new_q = quat_multiply(fr_n, iq)
    new_t = float(scale) * (quat_rotate_vector(fr_n, it) + ft)
    return jnp.concatenate([new_t, new_q], axis=-1)


__all__ = [
    "frame_transform_poses_tquat",
    "se3_interpolate_tracks",
    "se3pose_compose",
    "se3pose_from_matrix",
    "se3pose_inverse_transform_direction",
    "se3pose_inverse_transform_point",
    "se3pose_to_inverse_matrix",
    "se3pose_to_matrix",
    "se3pose_transform_direction",
    "se3pose_transform_point",
    "trajectory_get_rotation_2poses",
    "trajectory_transform_point_1pose",
    "trajectory_transform_point_2poses",
]
