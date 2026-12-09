# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""XLA-fused Gaussian regularization losses as a Flax NNX Module matching gsplat.losses_fused."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array


@jax.jit
def _fused_gaussian_losses_impl(
    scales: Array,
    densities: Array,
    z_scales: Array,
    positions: Array,
    cuboid_dims: Array,
    z_scale_threshold: float,
    visibility: Array | None,
) -> tuple[Array, Array, Array, Array]:
    if visibility is not None:
        vis = visibility.reshape(-1)
        loss_scale = scales * vis[:, None]
        loss_density = densities * vis.reshape((-1,) + (1,) * (densities.ndim - 1))
    else:
        loss_scale = scales
        loss_density = densities
    loss_z_scale = jax.nn.relu(z_scales - z_scale_threshold)
    loss_oob = jax.nn.relu(jnp.abs(positions) - 0.5 * cuboid_dims)
    return loss_scale, loss_density, loss_z_scale, loss_oob


class FusedGaussianLosses(nnx.Module):
    """Fused (scale, density, z_scale, out_of_bound) Gaussian regularizers."""

    def __init__(self, z_scale_threshold: float = 0.0) -> None:
        self.z_scale_threshold = float(z_scale_threshold)

    def __call__(
        self,
        scales: Array,
        densities: Array,
        z_scales: Array,
        positions: Array,
        cuboid_dims: Array,
        visibility: Array | None = None,
    ) -> tuple[Array, Array, Array, Array]:
        return _fused_gaussian_losses_impl(
            jnp.asarray(scales),
            jnp.asarray(densities),
            jnp.asarray(z_scales),
            jnp.asarray(positions),
            jax.lax.stop_gradient(jnp.asarray(cuboid_dims)),
            self.z_scale_threshold,
            None if visibility is None else jnp.asarray(visibility),
        )

    def forward(
        self,
        scales: Array,
        densities: Array,
        z_scales: Array,
        positions: Array,
        cuboid_dims: Array,
        visibility: Array | None = None,
    ) -> tuple[Array, Array, Array, Array]:
        """Compute the four unreduced regularization terms; same as calling the module.

        No gradient flows into ``cuboid_dims``. Unlike
        :func:`~splatax.losses.gaussian_scale_reg` and
        :func:`~splatax.losses.gaussian_density_reg`, no absolute value is taken, so the
        first two terms match those functions only for non-negative inputs.

        Args:
            scales: Post-activation scales ``(N, 3)``.
            densities: Post-activation densities (opacities) ``(N,)`` or ``(N, 1)``.
            z_scales: Per-Gaussian z-axis scales ``(N,)``.
            positions: Gaussian centers ``(N, 3)``.
            cuboid_dims: Full extents of the origin-centered bounding box, broadcastable to
                ``positions``.
            visibility: Optional per-Gaussian weights ``(N,)`` applied to ``scales`` and
                ``densities``.

        Returns:
            Tuple ``(loss_scale, loss_density, loss_z_scale, loss_oob)``: ``scales`` and
            ``densities`` multiplied by ``visibility`` (unchanged when it is ``None``),
            ``relu(z_scales - z_scale_threshold)`` and
            ``relu(abs(positions) - 0.5 * cuboid_dims)``.
        """
        return self(scales, densities, z_scales, positions, cuboid_dims, visibility)


__all__ = ["FusedGaussianLosses"]
