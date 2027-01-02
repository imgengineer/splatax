# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Optional Flax NNX modules wrapping the pure-JAX pose and color correction ops."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array

from .._src.cameras import Cameras
from .._src.pytree import register_flax_serialization
from ..losses._losses import total_variation_loss
from ._bilateral_grid import _initial_bilateral_grid, apply_bilateral_grid
from ._pose_correction import correct_poses
from ._ppisp import PPISPConfig, _initial_ppisp_params, apply_ppisp, ppisp_regularization_loss

register_flax_serialization()


class BilateralGrid(nnx.Module):
    """A color transform of each view that varies with the position and the luminance of a pixel.

    Args:
        num_views: Number of views.
        shape: Number of grid points along the width, the height and the luminance.

    Attributes:
        grids: Affine transforms, ``(num_views, 12, L, Y, X)``. The initial ones are the identity.
    """

    def __init__(self, num_views: int, shape: tuple[int, int, int] = (16, 16, 8)) -> None:
        self.grids = nnx.Param(_initial_bilateral_grid(num_views, shape))

    def __call__(self, rgb: Array, view_ids: Array) -> Array:
        """Transform images ``(B, H, W, 3)`` of the views ``view_ids``, ``(B,)``."""
        return apply_bilateral_grid(self.grids.get_value(), rgb, view_ids)

    def regularization_loss(self) -> Array:
        """Total variation of the grids, see :func:`~splatax.losses.total_variation_loss`."""
        return total_variation_loss(self.grids.get_value())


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


class PPISP(nnx.Module):
    """A model of how cameras turn light into colors, which evens out differences between views.

    It applies the exposure of the view, the vignetting of the camera, the color matrix and offset of
    the view, and the tone curve of the camera. The initial parameters only clip the colors to [0, 1].

    Args:
        num_cameras: Number of cameras ``D``.
        num_views: Number of views ``V``.
        config: Weights of the regularization.

    Attributes:
        exposure: Exposures as powers of two, ``(V,)``.
        vignetting: Coefficients of the second, fourth and sixth power of the radius, ``(D, 3)``.
        color_matrix_delta: Color matrices minus the identity, ``(V, 3, 3)``.
        color_bias: Offsets of the colors, ``(V, 3)``.
        crf_gamma_delta: Logarithms of the exponents of the tone curves, ``(D, 3)``.
    """

    def __init__(
        self, num_cameras: int, num_views: int, config: PPISPConfig = PPISPConfig()
    ) -> None:
        self.config = config
        params = _initial_ppisp_params(num_cameras, num_views)
        self.exposure = nnx.Param(params["exposure"])
        self.vignetting = nnx.Param(params["vignetting"])
        self.color_matrix_delta = nnx.Param(params["color_matrix_delta"])
        self.color_bias = nnx.Param(params["color_bias"])
        self.crf_gamma_delta = nnx.Param(params["crf_gamma_delta"])

    def __call__(self, rgb: Array, view_ids: Array, camera_ids: Array) -> Array:
        """Correct images ``(B, H, W, 3)`` of the given views and cameras, both ``(B,)``."""
        return apply_ppisp(nnx.to_pure_dict(nnx.state(self)), rgb, view_ids, camera_ids)

    def regularization_loss(self) -> Array:
        """Weighted sum of the mean squares of the parameters."""
        return ppisp_regularization_loss(nnx.to_pure_dict(nnx.state(self)), self.config)


__all__ = ["PPISP", "BilateralGrid", "PoseCorrection"]
