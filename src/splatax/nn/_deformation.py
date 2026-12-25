# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Deformation network (4DGS)."""

from __future__ import annotations

import jax.numpy as jnp
from flax import nnx
from jax import Array

__all__ = ["DeformNetwork"]


class DeformNetwork(nnx.Module):
    """MLP head emitting per-Gaussian deltas on ``(means, quats, opacities)``.

    The three output heads are zero-initialized so the at-construction forward
    pass is the exact identity map on ``(means, quats, opacities)``.
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> None:
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
        if feature_dim < 1:
            raise ValueError(f"feature_dim must be >= 1, got {feature_dim}.")
        if rngs is None:
            rngs = nnx.Rngs(0)

        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)

        layers: list[nnx.Linear] = [nnx.Linear(self.feature_dim, self.hidden_dim, rngs=rngs)]
        for _ in range(self.num_layers - 1):
            layers.append(nnx.Linear(self.hidden_dim, self.hidden_dim, rngs=rngs))
        self.trunk = nnx.List(layers)

        zeros = nnx.initializers.zeros_init()
        self.pos_head = nnx.Linear(
            self.hidden_dim, 3, kernel_init=zeros, bias_init=zeros, rngs=rngs
        )
        self.quat_head = nnx.Linear(
            self.hidden_dim, 4, kernel_init=zeros, bias_init=zeros, rngs=rngs
        )
        self.opacity_head = nnx.Linear(
            self.hidden_dim, 1, kernel_init=zeros, bias_init=zeros, rngs=rngs
        )

    def forward(
        self,
        means: Array,
        quats: Array,
        opacities: Array,
        t: Array,
        plane_features: Array,
    ) -> tuple[Array, Array, Array]:
        """Add the predicted deltas to ``means``, ``quats`` and ``opacities``.

        The ReLU MLP trunk maps ``plane_features`` ``(N, feature_dim)`` to hidden features,
        and three linear heads predict deltas for ``means`` ``(N, 3)``, ``quats`` ``(N, 4)``
        and ``opacities`` ``(N,)`` or ``(N, 1)``. The quaternions are not renormalized. ``t``
        is not used; the deltas depend only on ``plane_features``.

        Returns:
            Tuple ``(means, quats, opacities)`` with the shapes and dtypes of the inputs.

        Raises:
            ValueError: If the inputs differ in their leading dimension or dtype, or the last
                dimension of ``plane_features`` is not ``feature_dim``.
        """
        del t
        means_a = jnp.asarray(means)
        quats_a = jnp.asarray(quats)
        opacities_a = jnp.asarray(opacities)
        feats_a = jnp.asarray(plane_features)

        n = means_a.shape[0]
        if quats_a.shape[0] != n or opacities_a.shape[0] != n or feats_a.shape[0] != n:
            raise ValueError(
                f"DeformNetwork: batch dim mismatch — means {means_a.shape[0]}, "
                f"quats {quats_a.shape[0]}, opacities {opacities_a.shape[0]}, "
                f"plane_features {feats_a.shape[0]}."
            )
        if feats_a.shape[-1] != self.feature_dim:
            raise ValueError(
                f"DeformNetwork: plane_features last dim "
                f"{feats_a.shape[-1]} != feature_dim {self.feature_dim}."
            )
        if not (means_a.dtype == quats_a.dtype == opacities_a.dtype == feats_a.dtype):
            raise ValueError(
                f"DeformNetwork: dtype mismatch — means {means_a.dtype}, "
                f"quats {quats_a.dtype}, opacities {opacities_a.dtype}, "
                f"plane_features {feats_a.dtype}."
            )

        h = feats_a
        for layer in self.trunk:
            h = nnx.relu(layer(h))

        d_means = self.pos_head(h).astype(means_a.dtype)
        d_quats = self.quat_head(h).astype(quats_a.dtype)
        d_opacities = self.opacity_head(h).astype(opacities_a.dtype)
        if opacities_a.ndim == 1:
            d_opacities = d_opacities.squeeze(-1)
        return means_a + d_means, quats_a + d_quats, opacities_a + d_opacities

    def __call__(
        self,
        means: Array,
        quats: Array,
        opacities: Array,
        t: Array,
        plane_features: Array,
    ) -> tuple[Array, Array, Array]:
        return self.forward(means, quats, opacities, t, plane_features)
