# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Auxiliary training modules: LR decay, CameraOptModule, BilateralGrid, and PPISP."""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array

from .._math import _take_fixed_order
from .._ops import _use_pallas
from ..losses import total_variation_loss

_RGB2GRAY_WEIGHT = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def exponential_lr_decay(
    step: int,
    lr_init: float,
    lr_final: float,
    max_steps: int,
    *,
    lr_delay_steps: int = 0,
    lr_delay_mult: float = 1.0,
) -> float:
    """Log-linear exponential LR decay with optional cosine warmup (Plenoxels / 3DGS / gsplat)."""
    if step < 0 or (lr_init <= 0.0 and lr_final <= 0.0):
        return 0.0
    if lr_delay_steps > 0:
        frac = min(max(float(step) / float(lr_delay_steps), 0.0), 1.0)
        delay_rate = lr_delay_mult + (1.0 - lr_delay_mult) * math.sin(0.5 * math.pi * frac)
    else:
        delay_rate = 1.0
    t = min(max(float(step) / float(max(max_steps, 1)), 0.0), 1.0)
    log_lerp = math.exp(
        math.log(max(lr_init, 1e-30)) * (1.0 - t) + math.log(max(lr_final, 1e-30)) * t
    )
    return float(delay_rate * log_lerp)


def rotation_6d_to_matrix(d6: Array) -> Array:
    """Convert Zhou et al. 6D rotation ``(..., 6)`` to ``(..., 3, 3)`` rotation matrix."""
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = a1 / jnp.maximum(jnp.linalg.norm(a1, axis=-1, keepdims=True), 1e-12)
    b2 = a2 - jnp.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2 / jnp.maximum(jnp.linalg.norm(b2, axis=-1, keepdims=True), 1e-12)
    b3 = jnp.cross(b1, b2, axis=-1)
    return jnp.stack((b1, b2, b3), axis=-2)


def apply_pose_deltas_to_viewmats(
    embeds: Array,
    viewmats: Array,
    embed_ids: Array,
) -> Array:
    """Apply per-view 9D pose deltas ``(dx[3], drot[6])`` to ``viewmats (..., 4, 4)``.

    Equivalent to ``inv(camtoworld @ delta) = inv(delta) @ viewmat``, using the
    exact closed-form SE(3) inverse ``[[R^T, -R^T dx], [0, 1]]``.
    """
    idx = jnp.asarray(embed_ids, dtype=jnp.int32)
    pose_deltas = _take_fixed_order(embeds, idx)  # (..., 9)
    dx = pose_deltas[..., :3]
    drot = pose_deltas[..., 3:]
    identity_6d = jnp.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=pose_deltas.dtype)
    rot = rotation_6d_to_matrix(drot + identity_6d)  # (..., 3, 3)
    rot_t = jnp.swapaxes(rot, -1, -2)
    t_inv = -jnp.einsum("...ij,...j->...i", rot_t, dx)

    batch_shape = viewmats.shape[:-2]
    inv_delta = jnp.broadcast_to(jnp.eye(4, dtype=viewmats.dtype), (*batch_shape, 4, 4)).copy()
    inv_delta = inv_delta.at[..., :3, :3].set(rot_t)
    inv_delta = inv_delta.at[..., :3, 3].set(t_inv)
    return jnp.matmul(inv_delta, viewmats)


def apply_pose_deltas_to_camtoworlds(
    embeds: Array,
    camtoworlds: Array,
    embed_ids: Array,
) -> Array:
    """Apply per-view 9D pose deltas ``(dx[3], drot[6])`` to ``camtoworlds (..., 4, 4)``."""
    idx = jnp.asarray(embed_ids, dtype=jnp.int32)
    pose_deltas = _take_fixed_order(embeds, idx)
    dx = pose_deltas[..., :3]
    drot = pose_deltas[..., 3:]
    identity_6d = jnp.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=pose_deltas.dtype)
    rot = rotation_6d_to_matrix(drot + identity_6d)

    batch_shape = camtoworlds.shape[:-2]
    delta = jnp.broadcast_to(jnp.eye(4, dtype=camtoworlds.dtype), (*batch_shape, 4, 4)).copy()
    delta = delta.at[..., :3, :3].set(rot)
    delta = delta.at[..., :3, 3].set(dx)
    return jnp.matmul(camtoworlds, delta)


class CameraOptModule(nnx.Module):
    """Per-view SE(3) camera pose refinement module (Flax NNX port of gsplat CameraOptModule)."""

    def __init__(self, num_views: int) -> None:
        if num_views <= 0:
            raise ValueError(f"num_views must be positive, got {num_views}")
        self.num_views = int(num_views)
        self.embeds = nnx.Param(jnp.zeros((self.num_views, 9), dtype=jnp.float32))

    def zero_init(self) -> None:
        """Reset all pose deltas to zero, so that the module applies the identity transform."""
        self.embeds.set_value(jnp.zeros((self.num_views, 9), dtype=jnp.float32))

    def random_init(self, std: float, key: Array) -> None:
        """Draw all pose deltas from a normal distribution with standard deviation ``std``."""
        self.embeds.set_value(
            jax.random.normal(key, (self.num_views, 9), dtype=jnp.float32) * float(std)
        )

    def apply_to_viewmats(self, viewmats: Array, embed_ids: Array) -> Array:
        """Apply the pose deltas of the views ``embed_ids`` to world-to-camera matrices.

        ``viewmats`` has shape ``(..., 4, 4)`` and ``embed_ids`` the batch shape ``...``. The
        result ``inv(delta) @ viewmats`` is the inverse of the corrected pose
        ``camtoworlds @ delta``; see :func:`~splatax.training.apply_pose_deltas_to_viewmats`.
        """
        return apply_pose_deltas_to_viewmats(self.embeds.get_value(), viewmats, embed_ids)

    def apply_to_camtoworlds(self, camtoworlds: Array, embed_ids: Array) -> Array:
        """Apply the pose deltas of the views ``embed_ids`` to camera-to-world matrices.

        ``camtoworlds`` has shape ``(..., 4, 4)`` and ``embed_ids`` the batch shape ``...``.
        Returns ``camtoworlds @ delta``, where ``delta`` is the rigid transform built from
        the translation in the first three entries of each embedding and the 6D rotation,
        offset from the identity, in the last six; see
        :func:`~splatax.training.apply_pose_deltas_to_camtoworlds`.
        """
        return apply_pose_deltas_to_camtoworlds(self.embeds.get_value(), camtoworlds, embed_ids)

    def __call__(self, camtoworlds: Array, embed_ids: Array) -> Array:
        return self.apply_to_camtoworlds(camtoworlds, embed_ids)

    def reg_loss(self) -> Array:
        """Return the mean of the squared pose deltas, ``mean(embeds ** 2)``."""
        e = self.embeds.get_value()
        return jnp.mean(e * e)


def _trilinear_grid_sample_border(grids: Array, grid_xyz: Array) -> Array:
    """Batched 3D trilinear ``grid_sample(align_corners=True, padding_mode='border')``."""
    N, C, D, H, W = grids.shape
    spatial_shape = grid_xyz.shape[1:-1]
    M = int(math.prod(spatial_shape)) if spatial_shape else 1
    coords = grid_xyz.reshape(N, M, 3)

    x, y, z = coords[..., 0], coords[..., 1], coords[..., 2]
    ix = jnp.clip((x + 1.0) * 0.5 * float(max(W - 1, 0)), 0.0, float(max(W - 1, 0)))
    iy = jnp.clip((y + 1.0) * 0.5 * float(max(H - 1, 0)), 0.0, float(max(H - 1, 0)))
    iz = jnp.clip((z + 1.0) * 0.5 * float(max(D - 1, 0)), 0.0, float(max(D - 1, 0)))

    ix0 = jnp.floor(ix).astype(jnp.int32)
    iy0 = jnp.floor(iy).astype(jnp.int32)
    iz0 = jnp.floor(iz).astype(jnp.int32)
    ix1 = jnp.minimum(ix0 + 1, W - 1)
    iy1 = jnp.minimum(iy0 + 1, H - 1)
    iz1 = jnp.minimum(iz0 + 1, D - 1)

    wx = (ix - ix0.astype(ix.dtype))[..., None]
    wy = (iy - iy0.astype(iy.dtype))[..., None]
    wz = (iz - iz0.astype(iz.dtype))[..., None]

    vol = jnp.transpose(grids, (0, 2, 3, 4, 1))  # (N, D, H, W, C)
    n_idx = jnp.arange(N, dtype=jnp.int32)[:, None]

    c000 = vol[n_idx, iz0, iy0, ix0]
    c001 = vol[n_idx, iz0, iy0, ix1]
    c010 = vol[n_idx, iz0, iy1, ix0]
    c011 = vol[n_idx, iz0, iy1, ix1]
    c100 = vol[n_idx, iz1, iy0, ix0]
    c101 = vol[n_idx, iz1, iy0, ix1]
    c110 = vol[n_idx, iz1, iy1, ix0]
    c111 = vol[n_idx, iz1, iy1, ix1]

    c00 = c000 * (1.0 - wx) + c001 * wx
    c01 = c010 * (1.0 - wx) + c011 * wx
    c10 = c100 * (1.0 - wx) + c101 * wx
    c11 = c110 * (1.0 - wx) + c111 * wx
    c0 = c00 * (1.0 - wy) + c01 * wy
    c1 = c10 * (1.0 - wy) + c11 * wy
    out = c0 * (1.0 - wz) + c1 * wz
    return out.reshape(N, *spatial_shape, C)


def apply_bilateral_grid(
    grids: Array,
    rgb: Array,
    view_ids: Array,
) -> Array:
    """Apply per-view 3D bilateral grid ``grids [V, 12, L, Y, X]`` to ``rgb [B, H, W, 3]``."""
    rgb = jnp.asarray(rgb, dtype=jnp.float32)
    if _use_pallas(grids.dtype):
        from ..pallas.post_process import (
            apply_bilateral_grid_pallas,
            bilateral_grid_pallas_supported,
        )

        if bilateral_grid_pallas_supported(grids, rgb):
            return apply_bilateral_grid_pallas(grids, rgb, view_ids)
    B, H, W, _ = rgb.shape
    idx = jnp.asarray(view_ids, dtype=jnp.int32).reshape(B)
    sel_grids = grids[idx]

    xs = (jnp.arange(W, dtype=jnp.float32) + 0.5) / float(W)
    ys = (jnp.arange(H, dtype=jnp.float32) + 0.5) / float(H)
    gx, gy = jnp.meshgrid(xs, ys, indexing="xy")
    xy = jnp.broadcast_to(jnp.stack([gx, gy], axis=-1)[None], (B, H, W, 2))
    xy_norm = (xy - 0.5) * 2.0
    z_norm = jnp.sum(rgb * _RGB2GRAY_WEIGHT, axis=-1, keepdims=True) * 2.0 - 1.0
    grid_xyz = jnp.concatenate([xy_norm, z_norm], axis=-1)
    affine = _trilinear_grid_sample_border(sel_grids, grid_xyz).reshape(B, H, W, 3, 4)
    return jnp.einsum("...ij,...j->...i", affine[..., :3], rgb) + affine[..., 3]


class BilateralGrid(nnx.Module):
    """Per-view 3D Bilateral Grid appearance compensation module (identity at init)."""

    def __init__(self, num_views: int, grid_X: int = 16, grid_Y: int = 16, grid_W: int = 8) -> None:
        if num_views <= 0:
            raise ValueError(f"num_views must be positive, got {num_views}")
        self.num_views = int(num_views)
        self.grid_width = int(grid_X)
        self.grid_height = int(grid_Y)
        self.grid_guidance = int(grid_W)
        eye = jnp.array(
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            dtype=jnp.float32,
        )
        grid = jnp.broadcast_to(
            eye[None, :, None, None, None],
            (self.num_views, 12, self.grid_guidance, self.grid_height, self.grid_width),
        ).copy()
        self.grids = nnx.Param(grid)

    def __call__(self, rgb: Array, view_ids: Array) -> Array:
        return apply_bilateral_grid(self.grids.get_value(), rgb, view_ids)

    def tv_loss(self) -> Array:
        """Return the total variation of the grids.

        The result is the mean squared difference between neighboring grid cells, summed over
        the three grid axes; see :func:`~splatax.losses.total_variation_loss`.
        """
        return total_variation_loss(self.grids.get_value())


@dataclass
class PPISPConfig:
    """Regularization weights for :class:`PPISP` physically-inspired ISP compensation."""

    exposure_reg: float = 1e-2
    vignetting_reg: float = 1e-2
    color_matrix_reg: float = 1e-2
    color_bias_reg: float = 1e-2
    crf_reg: float = 1e-2


def apply_ppisp(
    params: dict[str, Array],
    rgb: Array,
    image_ids: Array,
    camera_ids: Array,
) -> Array:
    """Apply physically-inspired ISP (exposure, vignetting, color matrix, CRF) to ``[B, H, W, 3]``."""
    x = jnp.asarray(rgb, dtype=jnp.float32)
    B, H, W, C = x.shape
    if (
        C == 3
        and B > 0
        and H > 0
        and W > 0
        and _use_pallas(jnp.float32)
        and all(
            params[k].dtype == jnp.float32
            for k in (
                "exposure",
                "vignetting",
                "color_matrix_delta",
                "color_bias",
                "crf_gamma_delta",
            )
        )
    ):
        from ..pallas.post_process import apply_ppisp_pallas

        return apply_ppisp_pallas(params, x, image_ids, camera_ids)
    img_idx = jnp.asarray(image_ids, dtype=jnp.int32).reshape(B)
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
    x = jnp.einsum("bij,bhwj->bhwi", cm, x) + cb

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
    """Quadratic zero-drift regularization on PPISP parameters."""
    return (
        cfg.exposure_reg * jnp.mean(params["exposure"] ** 2)
        + cfg.vignetting_reg * jnp.mean(params["vignetting"] ** 2)
        + cfg.color_matrix_reg * jnp.mean(params["color_matrix_delta"] ** 2)
        + cfg.color_bias_reg * jnp.mean(params["color_bias"] ** 2)
        + cfg.crf_reg * jnp.mean(params["crf_gamma_delta"] ** 2)
    )


class PPISP(nnx.Module):
    """Physically-Inspired ISP post-processing module (identity at init)."""

    def __init__(
        self,
        num_cameras: int,
        num_frames: int,
        config: PPISPConfig | None = None,
    ) -> None:
        if num_cameras <= 0 or num_frames <= 0:
            raise ValueError(
                f"num_cameras ({num_cameras}) and num_frames ({num_frames}) must be positive"
            )
        self.num_cameras = int(num_cameras)
        self.num_frames = int(num_frames)
        self.config = config or PPISPConfig()
        self.exposure = nnx.Param(jnp.zeros((self.num_frames,), dtype=jnp.float32))
        self.vignetting = nnx.Param(jnp.zeros((self.num_cameras, 3), dtype=jnp.float32))
        self.color_matrix_delta = nnx.Param(jnp.zeros((self.num_frames, 3, 3), dtype=jnp.float32))
        self.color_bias = nnx.Param(jnp.zeros((self.num_frames, 3), dtype=jnp.float32))
        self.crf_gamma_delta = nnx.Param(jnp.zeros((self.num_cameras, 3), dtype=jnp.float32))

    def param_dict(self) -> dict[str, Array]:
        """Return the current parameter values, keyed by parameter name.

        The keys are ``exposure`` ``(num_frames,)``, ``vignetting`` ``(num_cameras, 3)``,
        ``color_matrix_delta`` ``(num_frames, 3, 3)``, ``color_bias`` ``(num_frames, 3)`` and
        ``crf_gamma_delta`` ``(num_cameras, 3)``, the layout that
        :func:`~splatax.training.apply_ppisp` takes.
        """
        return {
            "exposure": self.exposure.get_value(),
            "vignetting": self.vignetting.get_value(),
            "color_matrix_delta": self.color_matrix_delta.get_value(),
            "color_bias": self.color_bias.get_value(),
            "crf_gamma_delta": self.crf_gamma_delta.get_value(),
        }

    def set_param_dict(self, params: dict[str, Array]) -> None:
        """Set all parameters from a dictionary with the keys of :meth:`param_dict`."""
        self.exposure.set_value(params["exposure"])
        self.vignetting.set_value(params["vignetting"])
        self.color_matrix_delta.set_value(params["color_matrix_delta"])
        self.color_bias.set_value(params["color_bias"])
        self.crf_gamma_delta.set_value(params["crf_gamma_delta"])

    def __call__(self, rgb: Array, image_ids: Array, camera_ids: Array) -> Array:
        return apply_ppisp(self.param_dict(), rgb, image_ids, camera_ids)

    def regularization_loss(self) -> Array:
        """Return the quadratic regularization of the parameters, weighted by ``config``.

        Each parameter contributes the mean of its squared values times its weight; see
        :func:`~splatax.training.ppisp_regularization_loss`.
        """
        return ppisp_regularization_loss(self.param_dict(), self.config)


__all__ = [
    "PPISP",
    "BilateralGrid",
    "CameraOptModule",
    "PPISPConfig",
    "apply_bilateral_grid",
    "apply_pose_deltas_to_camtoworlds",
    "apply_pose_deltas_to_viewmats",
    "apply_ppisp",
    "exponential_lr_decay",
    "ppisp_regularization_loss",
    "rotation_6d_to_matrix",
]
