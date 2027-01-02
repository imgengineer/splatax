# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Network that moves Gaussians."""

from __future__ import annotations

import itertools

from flax import nnx
from jax import Array

from .._src.pytree import register_flax_serialization
from ..gaussians import Gaussians

register_flax_serialization()


class DeformNetwork(nnx.Module):
    """A multilayer perceptron that moves Gaussians, given features of their positions and the time.

    It adds to the means, the quaternions and the opacity logits. Before the training, it adds zero.

    Args:
        in_features: Number of features, such as :attr:`HexPlaneField.out_features`.
        hidden_features: Width of the hidden layers.
        num_layers: Number of hidden layers.
        rngs: Random keys for the initial weights.
    """

    def __init__(
        self, in_features: int, hidden_features: int = 64, num_layers: int = 3, *, rngs: nnx.Rngs
    ) -> None:
        widths = [in_features] + [hidden_features] * num_layers
        self.hidden = nnx.List(nnx.Linear(a, b, rngs=rngs) for a, b in itertools.pairwise(widths))
        zeros = nnx.initializers.zeros
        self.out = nnx.Linear(widths[-1], 3 + 4 + 1, kernel_init=zeros, rngs=rngs)

    def __call__(self, gaussians: Gaussians, features: Array) -> Gaussians:
        """Move ``N`` Gaussians with the ``features``, ``(N, in_features)``."""
        for layer in self.hidden:
            features = nnx.relu(layer(features))
        change = self.out(features)
        return gaussians.replace(
            means=gaussians.means + change[..., :3],
            quats=gaussians.quats + change[..., 3:7],
            logit_opacities=gaussians.logit_opacities + change[..., 7],
        )


__all__ = ["DeformNetwork"]
