# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Learned corrections of the camera poses."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array

from .._src.cameras import Cameras
from .._src.numerics import _take_fixed_order


def rotation_6d_to_matrix(d6: Array) -> Array:
    """Convert Zhou et al. 6D rotation ``(..., 6)`` to ``(..., 3, 3)`` rotation matrix."""
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = a1 / jnp.maximum(jnp.linalg.norm(a1, axis=-1, keepdims=True), 1e-12)
    b2 = a2 - jnp.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2 / jnp.maximum(jnp.linalg.norm(b2, axis=-1, keepdims=True), 1e-12)
    b3 = jnp.cross(b1, b2, axis=-1)
    return jnp.stack((b1, b2, b3), axis=-2)


def correct_poses(embeds: Array, cameras: Cameras, view_ids: Array) -> Cameras:
    """Move each camera by the correction of its view.

    Args:
        embeds: Motions of ``V`` views in the frames of their cameras, ``(V, 9)``: a translation, and
            a rotation in the form that :func:`rotation_6d_to_matrix` takes, minus the identity.
            Zeros stand for no motion.
        cameras: ``C`` cameras.
        view_ids: View of each camera, ``(C,)``.
    """
    motions = _take_fixed_order(embeds, jnp.asarray(view_ids, dtype=jnp.int32))  # (..., 9)
    translations = motions[..., :3]
    identity_6d = jnp.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=motions.dtype)
    rotations = rotation_6d_to_matrix(motions[..., 3:] + identity_6d)  # (..., 3, 3)
    inverse_rotations = jnp.swapaxes(rotations, -1, -2)
    inverse_translations = -jnp.einsum("...ij,...j->...i", inverse_rotations, translations)

    viewmats = cameras.viewmats
    eye = jnp.broadcast_to(jnp.eye(4, dtype=viewmats.dtype), viewmats.shape).copy()
    inverse = eye.at[..., :3, :3].set(inverse_rotations).at[..., :3, 3].set(inverse_translations)

    # A camera-to-world matrix P becomes P @ motion, so its inverse becomes inverse @ viewmat.
    end = cameras.viewmats_end
    return cameras.replace(
        viewmats=jnp.matmul(inverse, viewmats),
        viewmats_end=None if end is None else jnp.matmul(inverse, end),
    )


class PoseCorrection(nnx.Module):
    """A learned motion of each view, which corrects the pose of its camera.

    Args:
        num_views: Number of views.
        init: Initializer of the motions. By default, they are zero and keep the poses.
        rngs: Random keys for ``init``.

    Attributes:
        embeds: Motions in the form that :func:`correct_poses` takes, ``(num_views, 9)``.
    """

    def __init__(
        self,
        num_views: int,
        *,
        init: nnx.Initializer = nnx.initializers.zeros,
        rngs: nnx.Rngs | None = None,
    ) -> None:
        key = jax.random.key(0) if rngs is None else rngs.params()
        self.embeds = nnx.Param(init(key, (num_views, 9), jnp.float32))

    def __call__(self, cameras: Cameras, view_ids: Array) -> Cameras:
        """Move ``C`` cameras by the corrections of the views ``view_ids``, ``(C,)``."""
        return correct_poses(self.embeds.get_value(), cameras, view_ids)

    def regularization_loss(self) -> Array:
        """Mean of the squared entries of the motions."""
        return jnp.mean(self.embeds.get_value() ** 2)


__all__ = ["PoseCorrection", "correct_poses", "rotation_6d_to_matrix"]
