# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Learned response of the cameras: exposure, vignetting, white balance and tone curve."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
from flax import nnx
from jax import Array

from .._src.backend import use_pallas
from .._src.numerics import _take_fixed_order


@dataclass(frozen=True)
class PPISPConfig:
    """Weights of the regularization of :class:`PPISP`, one for each of its parameters."""

    exposure_reg: float = 1e-2
    vignetting_reg: float = 1e-2
    color_matrix_reg: float = 1e-2
    color_bias_reg: float = 1e-2
    crf_reg: float = 1e-2


def apply_ppisp(params: dict[str, Array], rgb: Array, view_ids: Array, camera_ids: Array) -> Array:
    """Apply the camera model of :class:`PPISP`.

    Args:
        params: Arrays with the names and shapes of the parameters of :class:`PPISP`, for example
            ``nnx.to_pure_dict(nnx.state(ppisp))``.
        rgb: Images, ``(B, H, W, 3)``.
        view_ids: View of each image, ``(B,)``.
        camera_ids: Camera of each image, ``(B,)``.
    """
    x = jnp.asarray(rgb, dtype=jnp.float32)
    B, H, W, C = x.shape
    is_float32 = all(param.dtype == jnp.float32 for param in params.values())
    if use_pallas(jnp.float32) and is_float32 and C == 3 and x.size > 0:
        from .._src.pallas._post_process_ppisp import apply_ppisp_pallas

        return apply_ppisp_pallas(params, x, view_ids, camera_ids)
    img_idx = jnp.asarray(view_ids, dtype=jnp.int32).reshape(B)
    cam_idx = jnp.asarray(camera_ids, dtype=jnp.int32).reshape(B)

    # 1. Per-frame exposure gain: 2^(e)
    # The gathers below have fixed-order gradients: a batch often holds several images of one
    # camera, and a gather's scatter-add gradient would add their terms in no fixed order.
    exp_ev = jnp.clip(_take_fixed_order(params["exposure"], img_idx), -4.0, 4.0)[
        :, None, None, None
    ]
    x = x * jnp.exp2(exp_ev)

    # 2. Per-camera radial vignetting: 1 + v1*r^2 + v2*r^4 + v3*r^6
    xs = jnp.linspace(-1.0, 1.0, W, dtype=jnp.float32)
    ys = jnp.linspace(-1.0, 1.0, H, dtype=jnp.float32)
    gx, gy = jnp.meshgrid(xs, ys, indexing="xy")
    r2 = (gx * gx + gy * gy)[None, :, :]  # (1, H, W)
    r4 = r2 * r2
    r6 = r4 * r2
    vig_c = _take_fixed_order(params["vignetting"], cam_idx)  # (B, 3)
    vig = 1.0 + vig_c[:, 0:1, None] * r2 + vig_c[:, 1:2, None] * r4 + vig_c[:, 2:3, None] * r6
    vig = jnp.clip(vig, 0.1, 2.0)[..., None]
    x = x * vig

    # 3. Per-frame white-balance / 3x3 color correction matrix + bias
    eye3 = jnp.eye(3, dtype=jnp.float32)[None]
    cm = eye3 + _take_fixed_order(params["color_matrix_delta"], img_idx)  # (B, 3, 3)
    cb = _take_fixed_order(params["color_bias"], img_idx)[:, None, None, :]  # (B, 1, 1, 3)
    x = jnp.einsum("bij,bhwj->bhwi", cm, x, precision="highest") + cb

    # 4. Per-camera smooth CRF gamma curve: safe_pos(x) ** exp(gamma_delta)
    gamma_delta = _take_fixed_order(params["crf_gamma_delta"], cam_idx)
    gamma = jnp.exp(jnp.clip(gamma_delta, -1.0, 1.0))[:, None, None, :]
    x_pos = jnp.clip(x, 0.0, 10.0)
    # Smooth power preserving exact identity when gamma == 1 and finite grad at 0
    eps = jnp.asarray(1e-6, dtype=jnp.float32)
    x_pow = jnp.where(
        x_pos > eps,
        jnp.power(jnp.maximum(x_pos, eps), gamma),
        x_pos * jnp.power(eps, gamma - 1.0),
    )
    return jnp.clip(x_pow, 0.0, 1.0)


def ppisp_regularization_loss(params: dict[str, Array], cfg: PPISPConfig) -> Array:
    """Weighted sum of the mean squares of the parameters, which are zero for the identity."""
    return (
        cfg.exposure_reg * jnp.mean(params["exposure"] ** 2)
        + cfg.vignetting_reg * jnp.mean(params["vignetting"] ** 2)
        + cfg.color_matrix_reg * jnp.mean(params["color_matrix_delta"] ** 2)
        + cfg.color_bias_reg * jnp.mean(params["color_bias"] ** 2)
        + cfg.crf_reg * jnp.mean(params["crf_gamma_delta"] ** 2)
    )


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
        self.exposure = nnx.Param(jnp.zeros((num_views,), dtype=jnp.float32))
        self.vignetting = nnx.Param(jnp.zeros((num_cameras, 3), dtype=jnp.float32))
        self.color_matrix_delta = nnx.Param(jnp.zeros((num_views, 3, 3), dtype=jnp.float32))
        self.color_bias = nnx.Param(jnp.zeros((num_views, 3), dtype=jnp.float32))
        self.crf_gamma_delta = nnx.Param(jnp.zeros((num_cameras, 3), dtype=jnp.float32))

    def __call__(self, rgb: Array, view_ids: Array, camera_ids: Array) -> Array:
        """Correct images ``(B, H, W, 3)`` of the given views and cameras, both ``(B,)``."""
        return apply_ppisp(nnx.to_pure_dict(nnx.state(self)), rgb, view_ids, camera_ids)

    def regularization_loss(self) -> Array:
        """Weighted sum of the mean squares of the parameters."""
        return ppisp_regularization_loss(nnx.to_pure_dict(nnx.state(self)), self.config)


__all__ = ["PPISP", "PPISPConfig", "apply_ppisp", "ppisp_regularization_loss"]
