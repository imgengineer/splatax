# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""High-level rendering entrypoints matching gsplat.rendering 1:1."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
from jax import Array

from ._cameras import (
    CameraModel,
    ExternalDistortionModelParameters,
    FThetaCameraDistortionParameters,
    RollingShutterType,
    UnscentedTransformParameters,
)
from ._constants import FILTER_INV_SQUARE_2DGS
from ._lidar import RowOffsetStructuredSpinningLidarModelParametersExt
from ._ops import (
    _use_cute,
    _use_pallas,
    fully_fused_projection,
    fully_fused_projection_2dgs,
    fully_fused_projection_with_ut,
    isect_offset_encode,
    isect_tiles,
    isect_tiles_lidar,
    rasterize_to_pixels,
    rasterize_to_pixels_2dgs,
    rasterize_to_pixels_eval3d_extra,
    renderer_config_mixed_batch,
    renderer_config_parallel_batch,
    spherical_harmonics,
)
from .profile import capture_inputs
from .trace import trace_function
from .utils import depth_to_normal, depth_to_normal_cam

#: Render modes accepted by :func:`~splatax.rasterization`. ``"RGB"`` renders color, ``"D"``
#: accumulated depth and ``"ED"`` expected depth, i.e. accumulated depth divided by the
#: accumulated alpha. ``"d"`` and ``"Ed"`` render the accumulated and expected hit distance, the
#: distance along each ray to the point of peak Gaussian response, and require
#: ``with_eval3d=True``. ``"RGB+D"``, ``"RGB+ED"``, ``"RGB-d"`` and ``"RGB-Ed"`` append the depth
#: or hit-distance channel after the color channels.
RenderMode = Literal["RGB", "d", "Ed", "D", "ED", "RGB-d", "RGB-Ed", "RGB+D", "RGB+ED"]
#: Rasterization modes accepted by :func:`~splatax.rasterization`. ``"antialiased"`` multiplies
#: each projected opacity by a factor that compensates for the ``eps2d`` screen-space blur, and
#: ``"classic"`` does not. 3DGUT rendering supports only ``"classic"``.
RasterizeMode = Literal["classic", "antialiased"]


class RendererConfig:
    """Base class for public rasterizer selection configs."""

    def __new__(cls, *args, **kwargs):
        if cls is RendererConfig:
            raise TypeError(
                "RendererConfig is a base class; instantiate "
                "RendererConfig_MixedBatch or RendererConfig_ParallelBatch."
            )
        return super().__new__(cls)


@dataclass
class RendererConfig_MixedBatch(RendererConfig):
    """Eval3d rasterizer: serial-batch forward, batch-parallel backward."""


@dataclass
class RendererConfig_ParallelBatch(RendererConfig):
    """Eval3d rasterizer: batch-parallel forward and backward."""


def _validate_renderer_config(renderer_config: RendererConfig) -> str:
    if renderer_config is None:
        raise TypeError("renderer_config must be a RendererConfig instance, got None.")
    if not isinstance(renderer_config, RendererConfig):
        raise TypeError(
            "renderer_config must be a RendererConfig instance, "
            f"got {type(renderer_config).__name__}."
        )
    if isinstance(renderer_config, RendererConfig_MixedBatch):
        return renderer_config_mixed_batch()
    if isinstance(renderer_config, RendererConfig_ParallelBatch):
        return renderer_config_parallel_batch()
    raise NotImplementedError(
        f"Unsupported renderer_config type: {type(renderer_config).__name__}."
    )


def render_mode_has_color(mode: RenderMode) -> bool:
    """Return whether ``mode`` renders color.

    This holds for ``"RGB"``, ``"RGB-d"``, ``"RGB-Ed"``, ``"RGB+D"`` and ``"RGB+ED"``.
    """
    return mode in {"RGB", "RGB-d", "RGB-Ed", "RGB+D", "RGB+ED"}


def render_mode_has_hit_distance(mode: RenderMode) -> bool:
    """Return whether ``mode`` renders hit distance.

    This holds for ``"d"``, ``"Ed"``, ``"RGB-d"`` and ``"RGB-Ed"``.
    """
    return mode in {"d", "Ed", "RGB-d", "RGB-Ed"}


def render_mode_has_depth(mode: RenderMode) -> bool:
    """Return whether ``mode`` renders depth, not counting hit distance.

    This holds for ``"D"``, ``"ED"``, ``"RGB+D"`` and ``"RGB+ED"``.
    """
    return mode in {"D", "ED", "RGB+D", "RGB+ED"}


def render_mode_has_expected_depth(mode: RenderMode) -> bool:
    """Return whether ``mode`` divides its depth or hit-distance channel by the accumulated alpha.

    This holds for ``"Ed"``, ``"ED"``, ``"RGB-Ed"`` and ``"RGB+ED"``.
    """
    return mode in {"Ed", "ED", "RGB-Ed", "RGB+ED"}


def render_mode_has_depth_channel(mode: RenderMode) -> bool:
    """Return whether ``mode`` renders a depth or hit-distance channel."""
    return render_mode_has_depth(mode) or render_mode_has_hit_distance(mode)


def render_mode_has_only_depth_channel(mode: RenderMode) -> bool:
    """Return whether ``mode`` renders a depth or hit-distance channel without color."""
    return render_mode_has_depth_channel(mode) and not render_mode_has_color(mode)


def render_mode_has_only_color(mode: RenderMode) -> bool:
    """Return whether ``mode`` renders color without a depth or hit-distance channel."""
    return not render_mode_has_depth_channel(mode) and render_mode_has_color(mode)


def _analytic_inv_4x4(m: Array) -> Array:
    """Closed-form cofactor inverse of batched ``[..., 4, 4]`` matrices.

    Avoids cuSOLVER ``lu``/``trsm`` calls that fragment XLA CUDA Graphs when inverting
    camera ``viewmats`` inside single-graph 2DGS training steps.
    """
    m00, m01, m02, m03 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2], m[..., 0, 3]
    m10, m11, m12, m13 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2], m[..., 1, 3]
    m20, m21, m22, m23 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2], m[..., 2, 3]
    m30, m31, m32, m33 = m[..., 3, 0], m[..., 3, 1], m[..., 3, 2], m[..., 3, 3]

    # 2x2 sub-determinants of rows (2, 3) and rows (0, 1)
    s0 = m00 * m11 - m10 * m01
    s1 = m00 * m12 - m10 * m02
    s2 = m00 * m13 - m10 * m03
    s3 = m01 * m12 - m11 * m02
    s4 = m01 * m13 - m11 * m03
    s5 = m02 * m13 - m12 * m03

    c5 = m22 * m33 - m32 * m23
    c4 = m21 * m33 - m31 * m23
    c3 = m21 * m32 - m31 * m22
    c2 = m20 * m33 - m30 * m23
    c1 = m20 * m32 - m30 * m22
    c0 = m20 * m31 - m30 * m21

    inv_det = 1.0 / (s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0)

    r0 = jnp.stack(
        [
            (m11 * c5 - m12 * c4 + m13 * c3) * inv_det,
            (-m01 * c5 + m02 * c4 - m03 * c3) * inv_det,
            (m31 * s5 - m32 * s4 + m33 * s3) * inv_det,
            (-m21 * s5 + m22 * s4 - m23 * s3) * inv_det,
        ],
        axis=-1,
    )
    r1 = jnp.stack(
        [
            (-m10 * c5 + m12 * c2 - m13 * c1) * inv_det,
            (m00 * c5 - m02 * c2 + m03 * c1) * inv_det,
            (-m30 * s5 + m32 * s2 - m33 * s1) * inv_det,
            (m20 * s5 - m22 * s2 + m23 * s1) * inv_det,
        ],
        axis=-1,
    )
    r2 = jnp.stack(
        [
            (m10 * c4 - m11 * c2 + m13 * c0) * inv_det,
            (-m00 * c4 + m01 * c2 - m03 * c0) * inv_det,
            (m30 * s4 - m31 * s2 + m33 * s0) * inv_det,
            (-m20 * s4 + m21 * s2 - m23 * s0) * inv_det,
        ],
        axis=-1,
    )
    r3 = jnp.stack(
        [
            (-m10 * c3 + m11 * c1 - m12 * c0) * inv_det,
            (m00 * c3 - m01 * c1 + m02 * c0) * inv_det,
            (-m30 * s3 + m31 * s1 - m32 * s0) * inv_det,
            (m20 * s3 - m21 * s1 + m22 * s0) * inv_det,
        ],
        axis=-1,
    )
    return jnp.stack([r0, r1, r2, r3], axis=-2)


def _resolve_tile_size(tile_size: int | None, with_eval3d: bool, width: int, height: int) -> int:
    if tile_size is not None:
        return tile_size
    if with_eval3d:
        return 16 if min(width, height) >= 1080 else 8
    return 16


def _gather_packed_sh(
    coeffs: Array | tuple[Array, Array],
    batch_shape: tuple[int, ...],
    C: int,
    N: int,
    batch_ids: Array | None,
    camera_ids: Array | None,
    gaussian_ids: Array,
) -> Array:
    """Gather packed SH coefficients supporting arbitrary leading ``batch_shape``."""
    arr = jnp.concatenate([coeffs[0], coeffs[1]], axis=-2) if isinstance(coeffs, tuple) else coeffs
    B = int(math.prod(batch_shape)) if batch_shape else 1
    K, D = int(arr.shape[-2]), int(arr.shape[-1])
    if arr.ndim == len(batch_shape) + 4 and batch_ids is not None and camera_ids is not None:
        return arr.reshape(B, C, N, K, D)[batch_ids, camera_ids, gaussian_ids]
    if batch_ids is not None:
        return arr.reshape(B, N, K, D)[batch_ids, gaussian_ids]
    return arr[gaussian_ids]


def _normalize_feature_layout(
    feats: Array,
    batch_shape: tuple[int, ...],
    C: int,
    N: int,
    packed: bool,
    batch_ids: Array | None,
    camera_ids: Array | None,
    gaussian_ids: Array | None,
) -> Array:
    """Normalize [..., N, D] or [..., C, N, D] to [..., C, N, D] or [nnz, D]."""
    B = int(math.prod(batch_shape)) if batch_shape else 1
    D = feats.shape[-1]
    has_c_dim = feats.ndim == len(batch_shape) + 3
    if packed:
        assert batch_ids is not None and camera_ids is not None and gaussian_ids is not None
        if has_c_dim:
            return feats.reshape(B, C, N, D)[batch_ids, camera_ids, gaussian_ids]
        return feats.reshape(B, N, D)[batch_ids, gaussian_ids]
    if has_c_dim:
        return feats
    return jnp.broadcast_to(feats[..., None, :, :], (*batch_shape, C, N, D))


def _resolve_distributed_axis(
    distributed_axis_name: str | None,
) -> tuple[str | None, int]:
    """Return ``(axis_name, world_size)`` when inside a JAX collective context."""
    candidates = (
        (distributed_axis_name,)
        if distributed_axis_name is not None
        else ("dp", "data", "devices", "batch")
    )
    for name in candidates:
        try:
            ws = int(jax.lax.axis_size(name))
            return name, ws
        except NameError:
            continue
    return distributed_axis_name, 1


def _scatter_distributed_dense(
    arr: Array,
    world_size: int,
    local_c: int,
    local_n: int,
    axis_name: str,
) -> Array:
    """Seam B all-to-all scatter: ``[W * C_loc, N_loc, ...] -> [C_loc, W * N_loc, ...]``."""
    tail = arr.shape[2:]
    reshaped = arr.reshape(world_size, local_c, local_n, *tail)
    exchanged = jax.lax.all_to_all(reshaped, axis_name=axis_name, split_axis=0, concat_axis=0)
    perm = (1, 0, 2, *range(3, exchanged.ndim))
    return jnp.transpose(exchanged, perm).reshape(local_c, world_size * local_n, *tail)


def _validate_rasterization_args(
    *,
    means: Array,
    width: int,
    height: int,
    tile_size: int | None,
    packed: bool,
    sparse_grad: bool,
    rasterize_mode: RasterizeMode,
    render_mode: RenderMode,
    distributed: bool,
    camera_model: CameraModel,
    covars: Array | None,
    with_ut: bool,
    with_eval3d: bool,
    return_normals: bool,
    global_z_order: bool,
    rays: Array | None,
    radial_coeffs: Array | None,
    tangential_coeffs: Array | None,
    thin_prism_coeffs: Array | None,
    lidar_coeffs: RowOffsetStructuredSpinningLidarModelParametersExt | None,
    external_distortion_coeffs: ExternalDistortionModelParameters | None,
    rolling_shutter: RollingShutterType,
    viewmats_rs: Array | None,
    rc: RendererConfig,
) -> int:
    """Validate rasterization contracts matching gsplat's Rendering.cpp and resolve tile_size."""
    if distributed:
        if means.ndim != 2:
            raise ValueError("distributed=True requires unbatched means [N, 3]")
        if with_ut or with_eval3d:
            raise ValueError("distributed=True does not support with_ut=True or with_eval3d=True")
        if lidar_coeffs is not None or external_distortion_coeffs is not None or rays is not None:
            raise ValueError(
                "distributed=True does not support lidar, external distortion, or custom rays"
            )
        if rolling_shutter != RollingShutterType.GLOBAL:
            raise ValueError("distributed=True requires RollingShutterType.GLOBAL")

    if rasterize_mode not in ("classic", "antialiased"):
        raise ValueError(f"Unsupported rasterize_mode: {rasterize_mode!r}")
    if (with_ut or with_eval3d) and rasterize_mode != "classic":
        raise ValueError("3DGUT rendering only supports rasterize_mode='classic'.")
    if (with_ut or with_eval3d) and (packed or sparse_grad or covars is not None):
        raise ValueError(
            "with_ut/with_eval3d requires packed=False, sparse_grad=False, covars=None"
        )
    if (
        not global_z_order
        or camera_model in ("ftheta", "lidar")
        or rolling_shutter != RollingShutterType.GLOBAL
        or radial_coeffs is not None
        or tangential_coeffs is not None
        or thin_prism_coeffs is not None
        or external_distortion_coeffs is not None
    ) and not with_ut:
        raise ValueError(
            "Distortion, rolling shutter, ftheta, lidar, or radial depth ordering requires with_ut=True"
        )
    if (camera_model == "lidar") != (lidar_coeffs is not None):
        raise ValueError("camera_model='lidar' and lidar_coeffs must be specified together")
    if camera_model == "ortho" and (
        radial_coeffs is not None or tangential_coeffs is not None or thin_prism_coeffs is not None
    ):
        raise ValueError(
            "camera_model='ortho' does not support radial/tangential/thin_prism coeffs"
        )
    if rolling_shutter == RollingShutterType.GLOBAL and viewmats_rs is not None:
        raise ValueError("viewmats_rs must be None when rolling_shutter is GLOBAL")
    if rolling_shutter != RollingShutterType.GLOBAL and viewmats_rs is None:
        raise ValueError("viewmats_rs is required when rolling_shutter is not GLOBAL")
    if (
        render_mode_has_hit_distance(render_mode)
        or return_normals
        or rays is not None
        or isinstance(rc, RendererConfig_ParallelBatch)
    ) and not with_eval3d:
        raise ValueError(
            "hit-distance modes, return_normals, custom rays, and ParallelBatch require with_eval3d=True"
        )
    if sparse_grad and (not packed or means.ndim != 2):
        raise ValueError("sparse_grad=True requires packed=True and unbatched means [N, 3]")

    resolved_tile_size = _resolve_tile_size(tile_size, with_eval3d, width, height)
    if with_eval3d and resolved_tile_size not in (8, 16):
        raise ValueError(f"Eval3D supports tile_size in {{8, 16}}, got {resolved_tile_size}")
    if not with_eval3d and resolved_tile_size not in (4, 8, 16):
        raise ValueError(f"3DGS supports tile_size in {{4, 8, 16}}, got {resolved_tile_size}")
    return resolved_tile_size


def _project_gaussians(
    *,
    means: Array,
    quats: Array | None,
    scales: Array | None,
    covars: Array | None,
    opacities: Array,
    proj_viewmats: Array,
    proj_Ks: Array,
    width: int,
    height: int,
    batch_shape: tuple[int, ...],
    B: int,
    C: int,
    N: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    effective_packed: bool,
    sparse_grad: bool,
    calc_comp: bool,
    camera_model: CameraModel,
    with_ut: bool,
    ut_params: UnscentedTransformParameters | None,
    radial_coeffs: Array | None,
    tangential_coeffs: Array | None,
    thin_prism_coeffs: Array | None,
    ftheta_coeffs: FThetaCameraDistortionParameters | None,
    lidar_coeffs: RowOffsetStructuredSpinningLidarModelParametersExt | None,
    external_distortion_coeffs: ExternalDistortionModelParameters | None,
    rolling_shutter: RollingShutterType,
    viewmats_rs: Array | None,
    global_z_order: bool,
    absgrad: bool,
    means2d_grad_carrier: Array | None,
    compute_cam_grad: bool = True,
    packed_slots: tuple[Array, int] | None = None,
    visible_only: bool = False,
    defer_activation_bwd: bool = False,
    projection_grad_carriers: tuple[Array, ...] | None = None,
    tile_count_spec: tuple[int, int, int, bool] | None = None,
):
    """Run 3DGS or UT projection, apply compensation opacities, and attach grad carriers."""
    tile_counts: Array | None = None
    vis_words: Array | None = None
    if with_ut:
        radii, means2d, depths, conics, compensations = fully_fused_projection_with_ut(
            means,
            quats,
            scales,
            opacities,
            proj_viewmats,
            proj_Ks,
            width,
            height,
            eps2d=eps2d,
            near_plane=near_plane,
            far_plane=far_plane,
            radius_clip=radius_clip,
            calc_compensations=calc_comp,
            camera_model=camera_model,
            ut_params=ut_params,
            radial_coeffs=radial_coeffs,
            tangential_coeffs=tangential_coeffs,
            thin_prism_coeffs=thin_prism_coeffs,
            ftheta_coeffs=ftheta_coeffs,
            lidar_coeffs=lidar_coeffs,
            external_distortion_coeffs=external_distortion_coeffs,
            rolling_shutter=rolling_shutter,
            viewmats_rs=viewmats_rs,
            global_z_order=global_z_order,
        )
        batch_ids = camera_ids = gaussian_ids = None
        proj_opacities = jnp.broadcast_to(opacities[..., None, :], (*batch_shape, C, N))
    else:
        proj_covars = None
        if covars is not None:
            covars = jnp.asarray(covars)
            if covars.ndim >= 3 and covars.shape[-2:] == (3, 3):
                proj_covars = jnp.stack(
                    [
                        covars[..., 0, 0],
                        covars[..., 0, 1],
                        covars[..., 0, 2],
                        covars[..., 1, 1],
                        covars[..., 1, 2],
                        covars[..., 2, 2],
                    ],
                    axis=-1,
                )
            else:
                proj_covars = covars
        proj_out = fully_fused_projection(
            means,
            proj_covars,
            quats if proj_covars is None else None,
            scales if proj_covars is None else None,
            proj_viewmats,
            proj_Ks,
            width,
            height,
            eps2d=eps2d,
            near_plane=near_plane,
            far_plane=far_plane,
            radius_clip=radius_clip,
            packed=effective_packed,
            sparse_grad=sparse_grad,
            calc_compensations=calc_comp,
            camera_model=camera_model,
            opacities=opacities,
            _compute_cam_grad=compute_cam_grad,
            _visible_only=visible_only,
            _defer_activation_bwd=defer_activation_bwd,
            _packed_slots=packed_slots if effective_packed else None,
            _tile_count_spec=tile_count_spec,
        )
        if effective_packed:
            (
                batch_ids,
                camera_ids,
                gaussian_ids,
                _indptr,
                radii,
                means2d,
                depths,
                conics,
                compensations,
            ) = proj_out
            proj_opacities = opacities.reshape(B, N)[batch_ids, gaussian_ids]
        elif defer_activation_bwd:
            batch_ids = camera_ids = gaussian_ids = compensations = None
            if tile_count_spec is not None:
                radii, means2d, depths, conics, proj_opacities, tile_counts, vis_words = proj_out
            else:
                radii, means2d, depths, conics, proj_opacities = proj_out
            if projection_grad_carriers is not None:
                # End autodiff at the raster inputs. The trainer runs the projection
                # pullback once, with Adam state, outside the differentiated loss.
                if len(projection_grad_carriers) == 3:
                    means2d = jax.lax.stop_gradient(means2d) + projection_grad_carriers[2]
                else:
                    means2d = jax.lax.stop_gradient(means2d)
                conics = jax.lax.stop_gradient(conics) + projection_grad_carriers[0]
                proj_opacities = jax.lax.stop_gradient(proj_opacities) + projection_grad_carriers[1]
        else:
            batch_ids = camera_ids = gaussian_ids = None
            if tile_count_spec is not None:
                radii, means2d, depths, conics, compensations, tile_counts, vis_words = proj_out
            else:
                radii, means2d, depths, conics, compensations = proj_out
            proj_opacities = jnp.broadcast_to(opacities[..., None, :], (*batch_shape, C, N))

    if compensations is not None:
        proj_opacities = proj_opacities * compensations

    abs_carrier = None
    if means2d_grad_carrier is not None:
        carrier = (
            means2d_grad_carrier.reshape(B, C, N, 2)[batch_ids, camera_ids, gaussian_ids]
            if effective_packed
            else means2d_grad_carrier
        )
        if absgrad:
            abs_carrier = carrier
        else:
            means2d = means2d + carrier

    return (
        batch_ids,
        camera_ids,
        gaussian_ids,
        radii,
        means2d,
        depths,
        conics,
        proj_opacities,
        abs_carrier,
        tile_counts,
        vis_words,
    )


def _assemble_render_features(
    *,
    means: Array,
    proj_viewmats: Array,
    viewmats_rs: Array | None,
    colors: Array | tuple[Array, Array] | None,
    sh_degree: int | None,
    extra_signals: Array | None,
    extra_signals_sh_degree: int | None,
    depths: Array,
    valid_gauss: Array,
    render_mode: RenderMode,
    batch_shape: tuple[int, ...],
    C: int,
    N: int,
    effective_packed: bool,
    batch_ids: Array | None,
    camera_ids: Array | None,
    gaussian_ids: Array | None,
    skip_shN_grad: bool = False,
    compute_cam_grad: bool = True,
    defer_sh_bwd: bool = False,
    visible_only: bool = False,
    radii: Array | None = None,
    active_sh_degree: Array | None = None,
    shn_v_gate: tuple[Array, Array] | None = None,
) -> tuple[Array, int, int]:
    """Assemble color, extra_signals, and depth channels into a single feature tensor."""
    feat_parts: list[Array] = []
    has_color = render_mode_has_color(render_mode)
    has_depth = render_mode_has_depth_channel(render_mode)
    has_hit = render_mode_has_hit_distance(render_mode)

    color_dim = 0
    if has_color:
        if colors is None:
            raise ValueError(f"colors must be provided for render_mode={render_mode!r}")
        if sh_degree is not None:
            sh_coeffs: Any = (
                _gather_packed_sh(colors, batch_shape, C, N, batch_ids, camera_ids, gaussian_ids)
                if (effective_packed and gaussian_ids is not None)
                else colors
            )
            c_eval = spherical_harmonics(
                sh_degree,
                means,
                proj_viewmats,
                sh_coeffs,
                masks=valid_gauss,
                batch_ids=batch_ids,
                camera_ids=camera_ids,
                gaussian_ids=gaussian_ids,
                viewmats_rs=viewmats_rs,
                clamp_rgb=True,
                _skip_shN_grad=skip_shN_grad,
                _compute_cam_grad=compute_cam_grad,
                _defer_bwd=defer_sh_bwd,
                _visible_only=visible_only,
                _radii_mask=None if effective_packed else radii,
                _active_sh_degree=active_sh_degree,
                _shn_v_gate=shn_v_gate,
            )
        else:
            c_eval = _normalize_feature_layout(
                colors, batch_shape, C, N, effective_packed, batch_ids, camera_ids, gaussian_ids
            )
        color_dim = int(c_eval.shape[-1])
        feat_parts.append(c_eval)

    extra_dim = 0
    if extra_signals is not None:
        if extra_signals_sh_degree is not None:
            ex_coeffs = (
                _gather_packed_sh(
                    extra_signals, batch_shape, C, N, batch_ids, camera_ids, gaussian_ids
                )
                if (effective_packed and gaussian_ids is not None)
                else extra_signals
            )
            ex_eval = (
                spherical_harmonics(
                    extra_signals_sh_degree,
                    means,
                    proj_viewmats,
                    ex_coeffs,
                    masks=valid_gauss,
                    batch_ids=batch_ids,
                    camera_ids=camera_ids,
                    gaussian_ids=gaussian_ids,
                    viewmats_rs=viewmats_rs,
                    _compute_cam_grad=compute_cam_grad,
                )
                + 0.5
            )
        else:
            ex_eval = _normalize_feature_layout(
                extra_signals,
                batch_shape,
                C,
                N,
                effective_packed,
                batch_ids,
                camera_ids,
                gaussian_ids,
            )
        extra_dim = int(ex_eval.shape[-1])
        feat_parts.append(ex_eval)

    if has_depth:
        feat_parts.append(jnp.zeros_like(depths)[..., None] if has_hit else depths[..., None])

    features = feat_parts[0] if len(feat_parts) == 1 else jnp.concatenate(feat_parts, axis=-1)
    return features, color_dim, extra_dim


def _pad_background(backgrounds: Array | None, total_ch: int, dtype) -> Array | None:
    if backgrounds is None:
        return None
    bg_arr = jnp.asarray(backgrounds, dtype=dtype)
    if bg_arr.shape[-1] < total_ch:
        pad_ch = total_ch - bg_arr.shape[-1]
        return jnp.concatenate(
            [bg_arr, jnp.zeros((*bg_arr.shape[:-1], pad_ch), dtype=bg_arr.dtype)], axis=-1
        )
    return bg_arr


def _finalize_isect_meta(
    isect_ids: Array,
    flatten_ids: Array,
    pair_count: Array,
    *,
    lazy_tail_mask: bool,
    compact_vis: tuple[Array, Array] | None,
    n_entries: int,
) -> tuple[Array, Array]:
    """Lazily restore public ``uint32`` / ``-1`` padding and uncompacted ids in ``meta``.

    Under ``jax.jit``, XLA eliminates these elementwise masks whenever callers ignore
    ``meta["isect_ids"]`` and ``meta["flatten_ids"]``.
    """
    n_slots = int(flatten_ids.shape[0])
    pair_in_range: Array | None = None
    if lazy_tail_mask and n_slots > 0:
        pair_in_range = jnp.arange(n_slots, dtype=jnp.int32) < pair_count
        meta_isect_ids = jnp.where(
            pair_in_range, isect_ids.astype(jnp.uint32), jnp.uint32(0xFFFFFFFF)
        )
    elif lazy_tail_mask and isect_ids.dtype != jnp.uint32:
        meta_isect_ids = isect_ids.astype(jnp.uint32)
    else:
        meta_isect_ids = isect_ids
    if compact_vis is not None and n_slots > 0:
        in_range = (
            pair_in_range
            if pair_in_range is not None
            else (jnp.arange(n_slots, dtype=jnp.int32) < pair_count)
        )
        meta_flatten_ids = jnp.where(
            in_range,
            compact_vis[0][jnp.clip(flatten_ids, 0, max(n_entries - 1, 0))],
            jnp.int32(-1),
        )
    elif pair_in_range is not None:
        meta_flatten_ids = jnp.where(pair_in_range, flatten_ids, jnp.int32(-1))
    else:
        meta_flatten_ids = flatten_ids
    return meta_isect_ids, meta_flatten_ids


def _slice_rendered_outputs(
    rendered_all: Array,
    render_alphas: Array,
    *,
    render_mode: RenderMode,
    color_dim: int,
    extra_dim: int,
    has_extra: bool,
) -> tuple[Array, Array | None]:
    out_parts: list[Array] = []
    if render_mode_has_color(render_mode):
        out_parts.append(rendered_all[..., :color_dim])
    render_extra = rendered_all[..., color_dim : color_dim + extra_dim] if has_extra else None
    if render_mode_has_depth_channel(render_mode):
        r_depth = rendered_all[..., -1:]
        if render_mode_has_expected_depth(render_mode):
            r_depth = r_depth / jnp.maximum(render_alphas, 1e-10)
        out_parts.append(r_depth)
    render_colors = jnp.concatenate(out_parts, axis=-1) if len(out_parts) > 1 else out_parts[0]
    return render_colors, render_extra


@trace_function("render")
@capture_inputs(envvar="GSPLAT_INPUT_CAPTURE_RASTERIZATION")
def rasterization(
    means: Array,
    quats: Array | None,
    scales: Array | None,
    opacities: Array,
    colors: Array | None,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    eps2d: float = 0.3,
    sh_degree: int | None = None,
    packed: bool = True,
    tile_size: int | None = None,
    backgrounds: Array | None = None,
    render_mode: RenderMode = "RGB",
    sparse_grad: bool = False,
    absgrad: bool = False,
    rasterize_mode: RasterizeMode = "classic",
    channel_chunk: int = 32,
    distributed: bool = False,
    camera_model: CameraModel = "pinhole",
    segmented: bool = False,
    covars: Array | None = None,
    with_ut: bool = False,
    with_eval3d: bool = False,
    return_normals: bool = False,
    global_z_order: bool = True,
    rays: Array | None = None,
    radial_coeffs: Array | None = None,
    tangential_coeffs: Array | None = None,
    thin_prism_coeffs: Array | None = None,
    ftheta_coeffs: FThetaCameraDistortionParameters | None = None,
    lidar_coeffs: RowOffsetStructuredSpinningLidarModelParametersExt | None = None,
    external_distortion_coeffs: ExternalDistortionModelParameters | None = None,
    rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
    viewmats_rs: Array | None = None,
    ut_params: UnscentedTransformParameters | None = None,
    extra_signals: Array | None = None,
    extra_signals_sh_degree: int | None = None,
    renderer_config: RendererConfig | None = None,
    *,
    max_isects: int | None = None,
    means2d_grad_carrier: Array | None = None,
    distributed_axis_name: str | None = None,
    deterministic: bool = False,
    _skip_shN_grad: bool = False,
    _compute_cam_grad: bool = True,
    _has_alpha_grad: bool = True,
    _visible_only_projection: bool = False,
    _projection_grad_carriers: tuple[Array, ...] | None = None,
    _defer_activation_bwd: bool = False,
    _means_sh: Array | None = None,
    _skip_isect_tail: bool = False,
    _defer_sh_bwd: bool = False,
    _packed_slots: tuple[Array, int] | None = None,
    _active_sh_degree: Array | None = None,
    _shn_v_gate: tuple[Array, Array] | None = None,
) -> tuple[Array, Array, dict[str, Any]]:
    """Differentiable 3D Gaussian Splatting / 3DGUT rasterization matching gsplat.rasterization.

    ``deterministic=True`` (a splatax extension) makes the gradients bitwise reproducible: the
    3DGS backward adds each Gaussian's per-tile gradients in a fixed order instead of with float
    atomics. It renders the cameras of one scene per call and raises ``NotImplementedError`` for
    leading batch dimensions, 3DGUT, sparse gradients and the distributed path.
    """
    means = jnp.asarray(means)
    _means_sh = None if _means_sh is None else jnp.asarray(_means_sh)
    viewmats = jnp.asarray(viewmats)
    Ks = jnp.asarray(Ks)
    opacities = jnp.asarray(opacities)
    quats = None if quats is None else jnp.asarray(quats)
    scales = None if scales is None else jnp.asarray(scales)
    if colors is not None:
        colors = (
            (jnp.asarray(colors[0]), jnp.asarray(colors[1]))
            if isinstance(colors, tuple)
            else jnp.asarray(colors)
        )
    extra_signals = None if extra_signals is None else jnp.asarray(extra_signals)

    if lidar_coeffs is not None:
        width = lidar_coeffs.n_columns
        height = lidar_coeffs.n_rows

    rc = RendererConfig_MixedBatch() if renderer_config is None else renderer_config
    rc_type = _validate_renderer_config(rc)
    resolved_tile_size = _validate_rasterization_args(
        means=means,
        width=width,
        height=height,
        tile_size=tile_size,
        packed=packed,
        sparse_grad=sparse_grad,
        rasterize_mode=rasterize_mode,
        render_mode=render_mode,
        distributed=distributed,
        camera_model=camera_model,
        covars=covars,
        with_ut=with_ut,
        with_eval3d=with_eval3d,
        return_normals=return_normals,
        global_z_order=global_z_order,
        rays=rays,
        radial_coeffs=radial_coeffs,
        tangential_coeffs=tangential_coeffs,
        thin_prism_coeffs=thin_prism_coeffs,
        lidar_coeffs=lidar_coeffs,
        external_distortion_coeffs=external_distortion_coeffs,
        rolling_shutter=rolling_shutter,
        viewmats_rs=viewmats_rs,
        rc=rc,
    )

    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    local_C = int(viewmats.shape[-3])
    C = local_C
    n_imgs = B * local_C
    calc_comp = rasterize_mode == "antialiased"
    if deterministic:
        # A batch of scenes, 3DGUT, sparse gradients and the distributed path accumulate
        # gradients with float atomics outside the 3DGS rasterizer.
        unsupported = [
            name
            for name, on in (
                ("with_ut", with_ut),
                ("with_eval3d", with_eval3d),
                ("sparse_grad", sparse_grad),
                ("distributed", distributed),
            )
            if on
        ]
        if unsupported or B != 1:
            raise NotImplementedError(
                "rasterization(deterministic=True) renders the cameras of one scene per call, "
                "without leading batch dimensions, with_ut, with_eval3d, sparse_grad or "
                f"distributed; got batch shape {tuple(batch_shape)}"
                + (f" and {', '.join(unsupported)}" if unsupported else "")
            )
        channel_chunk = min(channel_chunk, 8)  # every chunk takes the fused 3DGS backward

    # Seam A (distributed): all-gather cameras across ranks
    dist_axis: str | None = None
    world_size = 1
    proj_viewmats, proj_Ks, effective_packed = viewmats, Ks, packed
    if distributed:
        dist_axis, world_size = _resolve_distributed_axis(distributed_axis_name)
        if world_size > 1 and dist_axis is not None:
            proj_viewmats = jax.lax.all_gather(viewmats, axis_name=dist_axis, tiled=True)
            proj_Ks = jax.lax.all_gather(Ks, axis_name=dist_axis, tiled=True)
            C = int(proj_viewmats.shape[-3])
            effective_packed = False

    compact_layout = resolved_tile_size == 16 and not (
        effective_packed or with_ut or with_eval3d or deterministic
    )
    # The fused SH trainer supplies FP32 RGB. Only skip writes when both depth sorting
    # and AoS packing use compact visible IDs; a dense depth sort reads every row.
    visible_only = False
    if _visible_only_projection and _defer_sh_bwd and compact_layout:
        _vis_min: int | None = None
        if _use_pallas(means.dtype):
            from .pallas.isect import _COMPACT_VIS_IDS_MIN as _vis_min
        elif _use_cute(means.dtype):
            from .kernels.isect import _COMPACT_VIS_IDS_MIN as _vis_min

        if _vis_min is not None:
            visible_only = (
                C == 1
                and not (batch_shape or distributed or jax.config.jax_enable_x64)
                and not (_compute_cam_grad or _has_alpha_grad)
                and sh_degree is not None
                and render_mode == "RGB"
                and isinstance(colors, tuple)
                and colors[0].shape[-1] == 3
                and extra_signals is None
                and channel_chunk >= 3
                and lidar_coeffs is None
                and not segmented
                and max_isects is not None
                and max_isects > 0
                and N >= _vis_min
                and math.ceil(width / 16) * math.ceil(height / 16) <= 1 << 24
            )

    if not (
        visible_only
        and _defer_activation_bwd
        and means2d_grad_carrier is not None
        and camera_model == "pinhole"
        and (
            not absgrad
            or (_projection_grad_carriers is not None and len(_projection_grad_carriers) == 3)
        )
    ):
        _projection_grad_carriers = None

    # Only the fused trainer can consume dL/dRGB directly through SH0. Defer the
    # SH3 forward until the tile scan has identified the rows needed by the rasterizer.
    pack_sh3 = None
    if (
        visible_only
        and sh_degree == 3
        and _shn_v_gate is None
        and _means_sh is None
        and isinstance(colors, tuple)
        and colors[0].shape == (N, 1, 3)
        and colors[1].shape == (N, 15, 3)
        and means.dtype == colors[0].dtype == colors[1].dtype == jnp.float32
    ):
        if _use_pallas(means.dtype) and _active_sh_degree is not None:
            from .pallas._mgpu import _is_blackwell

            if _is_blackwell():
                pack_sh3 = (
                    means.reshape(-1),
                    proj_viewmats.astype(jnp.float32).reshape(-1),
                    colors[1].reshape(-1),
                    jnp.asarray(_active_sh_degree, dtype=jnp.int32).reshape(1),
                )
        elif _use_cute(means.dtype):
            act_deg_arr = (
                jnp.asarray(_active_sh_degree, dtype=jnp.int32).reshape(1)
                if _active_sh_degree is not None
                else jnp.full((1,), 3, dtype=jnp.int32)
            )
            pack_sh3 = (
                means.reshape(-1),
                proj_viewmats.astype(jnp.float32).reshape(-1),
                colors[1].reshape(-1),
                act_deg_arr,
            )

    tile_count_spec: tuple[int, int, int, bool] | None = None
    _tc_pallas = _use_pallas(means.dtype)
    _tc_cute = (not _tc_pallas) and _use_cute(means.dtype)
    if (
        not with_ut
        and not effective_packed
        and not distributed
        and lidar_coeffs is None
        and camera_model in ("pinhole", "ortho")
        and (_tc_pallas or _tc_cute)
        and not bool(jax.config.jax_enable_x64)
        and B * C * N > 0
        and means.shape[:-2] == proj_viewmats.shape[:-3] == proj_Ks.shape[:-3]
    ):
        tw_proj = math.ceil(width / resolved_tile_size)
        th_proj = math.ceil(height / resolved_tile_size)
        if _tc_pallas:
            from .pallas.isect import should_use_inline_meta_3dgs

            use_inl_proj = should_use_inline_meta_3dgs(
                B * C * N,
                B * C,
                tw_proj,
                th_proj,
                sort=True,
                packed=False,
                x64=False,
                is_padded_call=(
                    max_isects is not None
                    or isinstance(means, jax.core.Tracer)
                    or isinstance(viewmats, jax.core.Tracer)
                ),
                return_det_perm=deterministic,
                return_compact_vis=compact_layout,
            )
        else:
            from .kernels.isect import should_use_inline_meta_3dgs_cute

            use_inl_proj = should_use_inline_meta_3dgs_cute(
                B * C * N,
                B * C,
                tw_proj,
                th_proj,
                sort=True,
                packed=False,
                x64=False,
            )
        tile_count_spec = (resolved_tile_size, tw_proj, th_proj, use_inl_proj)

    def _project_and_assemble(
        vms,
        ks,
        vms_rs,
        carrier,
        cols,
        extras,
        n_cams: int,
        slots_arg: tuple[Array, int] | None,
    ):
        # 1. Projection
        proj = _project_gaussians(
            means=means,
            quats=quats,
            scales=scales,
            covars=covars,
            opacities=opacities,
            proj_viewmats=vms,
            proj_Ks=ks,
            width=width,
            height=height,
            batch_shape=batch_shape,
            B=B,
            C=n_cams,
            N=N,
            eps2d=eps2d,
            near_plane=near_plane,
            far_plane=far_plane,
            radius_clip=radius_clip,
            effective_packed=effective_packed,
            sparse_grad=sparse_grad,
            calc_comp=calc_comp,
            camera_model=camera_model,
            with_ut=with_ut,
            ut_params=ut_params,
            radial_coeffs=radial_coeffs,
            tangential_coeffs=tangential_coeffs,
            thin_prism_coeffs=thin_prism_coeffs,
            ftheta_coeffs=ftheta_coeffs,
            lidar_coeffs=lidar_coeffs,
            external_distortion_coeffs=external_distortion_coeffs,
            rolling_shutter=rolling_shutter,
            viewmats_rs=vms_rs,
            global_z_order=global_z_order,
            absgrad=absgrad,
            means2d_grad_carrier=carrier,
            compute_cam_grad=_compute_cam_grad,
            visible_only=visible_only,
            defer_activation_bwd=_defer_activation_bwd,
            projection_grad_carriers=_projection_grad_carriers,
            packed_slots=slots_arg,
            tile_count_spec=tile_count_spec,
        )
        b_ids, c_ids, g_ids, cam_radii, _, cam_depths = proj[:6]

        # 2. Feature assembly
        if pack_sh3 is not None:
            return proj, (cols[0].reshape(1, N, 3), 3, 0)
        feats = _assemble_render_features(
            means=(means if _means_sh is None else _means_sh),
            proj_viewmats=vms,
            viewmats_rs=vms_rs,
            colors=cols,
            sh_degree=sh_degree,
            extra_signals=extras,
            extra_signals_sh_degree=extra_signals_sh_degree,
            depths=cam_depths,
            valid_gauss=jnp.all(cam_radii > 0, axis=-1),
            render_mode=render_mode,
            batch_shape=batch_shape,
            C=n_cams,
            N=N,
            effective_packed=effective_packed,
            batch_ids=b_ids,
            camera_ids=c_ids,
            gaussian_ids=g_ids,
            skip_shN_grad=_skip_shN_grad,
            compute_cam_grad=_compute_cam_grad,
            defer_sh_bwd=_defer_sh_bwd,
            visible_only=visible_only,
            radii=cam_radii,
            active_sh_degree=_active_sh_degree,
            shn_v_gate=_shn_v_gate,
        )
        return proj, feats

    if deterministic and C > 1:
        # The projection and SH backward passes add a Gaussian's gradients from the cameras of
        # one call with atomics. Projecting and shading each camera in a call of its own leaves
        # one term per Gaussian there, and autodiff adds the cameras' terms in a fixed order.
        cam_ax = len(batch_shape)  # camera axis of the dense arrays (one scene: B == 1)

        def _cam(x, c: int, ndim: int):
            """Camera ``c`` of ``x`` when ``x`` has a camera axis, i.e. ``ndim`` dimensions."""
            if x is None:
                return None
            if isinstance(x, tuple):
                return tuple(_cam(e, c, ndim) for e in x)
            return jax.lax.slice_in_dim(x, c, c + 1, axis=cam_ax) if x.ndim == ndim else x

        carrier_all = (
            None
            if means2d_grad_carrier is None
            else jnp.asarray(means2d_grad_carrier).reshape(*batch_shape, C, N, 2)
        )
        col_ndim = cam_ax + (4 if sh_degree is not None else 3)
        ext_ndim = cam_ax + (4 if extra_signals_sh_degree is not None else 3)

        def _cam_slots(c: int) -> tuple[Array, int] | None:
            if _packed_slots is None:
                return None
            slots_all, cap_all = _packed_slots
            base = jnp.int32(0) if c == 0 else slots_all[c * N - 1]
            return (slots_all[c * N : (c + 1) * N] - base, min(int(cap_all), N))

        parts = [
            _project_and_assemble(
                _cam(proj_viewmats, c, cam_ax + 3),
                _cam(proj_Ks, c, cam_ax + 3),
                _cam(viewmats_rs, c, cam_ax + 3),
                _cam(carrier_all, c, cam_ax + 3),
                _cam(colors, c, col_ndim),
                _cam(extra_signals, c, ext_ndim),
                1,
                _cam_slots(c),
            )
            for c in range(C)
        ]
        # Packed outputs list each camera's entries in turn, as one call orders them for B == 1.
        cat_ax = 0 if effective_packed else cam_ax
        proj_out = [
            None if p0 is None else jnp.concatenate([p[i] for p, _ in parts], axis=cat_ax)
            for i, p0 in enumerate(parts[0][0])
        ]
        if effective_packed:
            proj_out[1] = jnp.concatenate([p[1] + c for c, (p, _) in enumerate(parts)])
        features = jnp.concatenate([f[0] for _, f in parts], axis=cat_ax)
        color_dim, extra_dim = parts[0][1][1:]
    else:
        proj_out, (features, color_dim, extra_dim) = _project_and_assemble(
            proj_viewmats,
            proj_Ks,
            viewmats_rs,
            means2d_grad_carrier,
            colors,
            extra_signals,
            C,
            _packed_slots,
        )
    (
        batch_ids,
        camera_ids,
        gaussian_ids,
        radii,
        means2d,
        depths,
        conics,
        proj_opacities,
        abs_carrier,
        tile_counts,
        vis_words,
    ) = proj_out
    total_ch = int(features.shape[-1])
    # Compact RGB training already has the clamped colors in rasterizer shared memory.
    # Apply their derivative there so the dense RGB array can die after packing.
    sh_colors = (
        (features if color_dim == total_ch else features[..., :color_dim])
        if _defer_sh_bwd and not visible_only
        else None
    )

    # Capture rank-local pre-scatter metadata (matches gsplat's Rendering.cpp)
    meta_n_cameras = C
    meta_radii, meta_means2d, meta_depths, meta_conics, meta_opacities = (
        radii,
        means2d,
        depths,
        conics,
        proj_opacities,
    )

    if visible_only:
        # The trainer never requests these fields; XLA drops the masks in a compiled step.
        assert (
            radii is not None
            and means2d is not None
            and depths is not None
            and conics is not None
            and proj_opacities is not None
        )
        visible = (radii[..., 0] > 0) & (radii[..., 1] > 0)
        meta_means2d = jnp.where(visible[..., None], means2d, 0.0)
        meta_depths = jnp.where(visible, depths, 0.0)
        meta_conics = jnp.where(visible[..., None], conics, 0.0)
        if _defer_activation_bwd or calc_comp:
            meta_opacities = jnp.where(visible, proj_opacities, 0.0)

    # Seam B (distributed): all-to-all scatter projected Gaussians to camera-owning ranks
    if distributed and world_size > 1 and dist_axis is not None:
        radii = _scatter_distributed_dense(radii, world_size, local_C, N, dist_axis)
        means2d = _scatter_distributed_dense(means2d, world_size, local_C, N, dist_axis)
        depths = _scatter_distributed_dense(depths, world_size, local_C, N, dist_axis)
        conics = _scatter_distributed_dense(conics, world_size, local_C, N, dist_axis)
        proj_opacities = _scatter_distributed_dense(
            proj_opacities, world_size, local_C, N, dist_axis
        )
        features = _scatter_distributed_dense(features, world_size, local_C, N, dist_axis)
        if abs_carrier is not None:
            abs_carrier = _scatter_distributed_dense(abs_carrier, world_size, local_C, N, dist_axis)
        C = local_C

    assert depths is not None
    bg_full = _pad_background(backgrounds, total_ch, features.dtype)

    # 3. Tile intersection & offset encoding
    pair_count: Array | None = None
    det_perm = None  # deterministic row layout of the pairs, when the isect backend provides it
    compact_vis_3d = None  # optional (vis_order, vis_count) for compacted Pallas rasterization
    if lidar_coeffs is not None:
        tile_width = lidar_coeffs.tiling.n_bins_azimuth
        tile_height = lidar_coeffs.tiling.n_bins_elevation
        (
            tiles_per_gauss,
            isect_ids,
            flatten_ids,
            pair_count,
            isect_required,
            isect_overflow,
        ) = isect_tiles_lidar(
            lidar_coeffs,
            jax.lax.stop_gradient(means2d),
            radii,
            jax.lax.stop_gradient(depths),
            sort=True,
            segmented=segmented,
            packed=effective_packed,
            n_images=n_imgs if effective_packed else None,
            image_ids=(
                (batch_ids * C + camera_ids)
                if (effective_packed and batch_ids is not None and camera_ids is not None)
                else None
            ),
            gaussian_ids=gaussian_ids,
            max_isects=max_isects,
            _return_pair_count=True,
            _return_overflow=True,
        )
        can_skip_tail = False
    else:
        tile_width = math.ceil(width / resolved_tile_size)
        tile_height = math.ceil(height / resolved_tile_size)
        use_pallas_3d = (
            _use_pallas(features.dtype)
            and _use_pallas(depths.dtype)
            and not bool(jax.config.jax_enable_x64)
        )
        use_cute_3d = (
            (not use_pallas_3d)
            and _use_cute(features.dtype)
            and _use_cute(depths.dtype)
            and not bool(jax.config.jax_enable_x64)
        )
        can_skip_tail = (
            (use_pallas_3d or use_cute_3d)
            and resolved_tile_size <= 16
            and min(total_ch, channel_chunk) <= 64
            and not bool(jax.config.jax_enable_x64)
            and (not with_eval3d or N > 0)
        )
        can_compact_3d = (
            can_skip_tail
            and compact_layout
            and total_ch <= channel_chunk
            and (
                (use_pallas_3d and total_ch in (1, 3, 5, 6, 7))
                or (use_cute_3d and total_ch in (3, 4))
            )
        )
        use_ut_pinhole_ell = (
            with_ut
            and with_eval3d
            and not effective_packed
            and not distributed
            and quats is not None
            and scales is not None
            and camera_model == "pinhole"
            and radial_coeffs is None
            and tangential_coeffs is None
            and thin_prism_coeffs is None
            and external_distortion_coeffs is None
            and rolling_shutter == RollingShutterType.GLOBAL
            and viewmats_rs is None
            and rays is None
            and not bool(jax.config.jax_enable_x64)
            and _use_pallas(means.dtype)
            and _use_pallas(depths.dtype)
            and N > 0
        )
        isect_ell_m2d: Array | None = None
        if use_ut_pinhole_ell:
            from .pallas.isect import conics_from_3dgut_pinhole_pallas

            isect_ell_m2d, isect_con = conics_from_3dgut_pinhole_pallas(
                jax.lax.stop_gradient(means),
                jax.lax.stop_gradient(quats),
                jax.lax.stop_gradient(scales),
                jax.lax.stop_gradient(proj_viewmats),
                jax.lax.stop_gradient(proj_Ks),
                jax.lax.stop_gradient(means2d),
                radii,
                jax.lax.stop_gradient(proj_opacities),
            )
            isect_opa: Array | None = jax.lax.stop_gradient(proj_opacities)
        elif with_ut:
            isect_con = None
            isect_opa = None
        else:
            isect_con = jax.lax.stop_gradient(conics)
            isect_opa = jax.lax.stop_gradient(proj_opacities)
        isect_res = isect_tiles(
            jax.lax.stop_gradient(means2d),
            radii,
            jax.lax.stop_gradient(depths),
            resolved_tile_size,
            tile_width,
            tile_height,
            sort=True,
            segmented=segmented,
            packed=effective_packed,
            n_images=n_imgs if effective_packed else None,
            image_ids=(
                (batch_ids * C + camera_ids)
                if (effective_packed and batch_ids is not None and camera_ids is not None)
                else None
            ),
            gaussian_ids=gaussian_ids,
            conics=isect_con,
            opacities=isect_opa,
            max_isects=max_isects,
            _skip_tail=can_skip_tail,
            _return_pair_count=True,
            _return_overflow=True,
            _return_det_perm=deterministic,
            _return_compact_vis=can_compact_3d,
            _ell_means2d=isect_ell_m2d,
            _precomputed_counts=(
                (tile_counts, tile_count_spec[3])
                if (tile_counts is not None and tile_count_spec is not None)
                else None
            ),
        )
        compact_vis_3d = None
        if can_compact_3d:
            *isect_res, compact_vis_3d = isect_res
        if deterministic:
            *isect_res, det_perm = isect_res
        (
            tiles_per_gauss,
            isect_ids,
            flatten_ids,
            pair_count,
            isect_required,
            isect_overflow,
        ) = isect_res

    isect_offsets = isect_offset_encode(
        isect_ids, n_imgs, tile_width, tile_height, _pair_count=pair_count
    ).reshape(*batch_shape, C, tile_height, tile_width)

    # 4. Chunked rasterization
    has_hit = render_mode_has_hit_distance(render_mode)
    rendered_chunks: list[Array] = []
    render_alphas = None
    render_normals = None
    num_chunks = math.ceil(total_ch / channel_chunk)
    for chunk_idx in range(num_chunks):
        c0 = chunk_idx * channel_chunk
        c1 = min(c0 + channel_chunk, total_ch)
        f_chunk = features[..., c0:c1]
        bg_chunk = None if bg_full is None else bg_full[..., c0:c1]
        is_last_chunk = chunk_idx == num_chunks - 1
        if with_eval3d:
            r_c, r_a, _, _, r_n = rasterize_to_pixels_eval3d_extra(
                means,
                quats,
                scales,
                f_chunk,
                proj_opacities,
                viewmats,
                Ks,
                width,
                height,
                resolved_tile_size,
                isect_offsets,
                flatten_ids,
                backgrounds=bg_chunk,
                camera_model=camera_model,
                ut_params=ut_params,
                rays=rays,
                radial_coeffs=radial_coeffs,
                tangential_coeffs=tangential_coeffs,
                thin_prism_coeffs=thin_prism_coeffs,
                ftheta_coeffs=ftheta_coeffs,
                lidar_coeffs=lidar_coeffs,
                external_distortion_coeffs=external_distortion_coeffs,
                rolling_shutter=rolling_shutter,
                viewmats_rs=viewmats_rs,
                use_hit_distance=has_hit and is_last_chunk,
                return_normals=return_normals and (chunk_idx == 0),
                renderer_config=rc_type,
                return_last_ids=False,
                _pair_count=pair_count,
                _compute_cam_grad=_compute_cam_grad,
            )
            if chunk_idx == 0 and return_normals:
                render_normals = r_n
        else:
            eff_alpha_grad = (_has_alpha_grad or render_mode_has_expected_depth(render_mode)) and (
                chunk_idx == 0
            )
            r_c, r_a = rasterize_to_pixels(
                means2d,
                conics,
                f_chunk,
                proj_opacities,
                width,
                height,
                resolved_tile_size,
                isect_offsets,
                flatten_ids,
                backgrounds=bg_chunk,
                packed=effective_packed,
                absgrad=absgrad,
                absgrad_carrier=abs_carrier,
                deterministic=deterministic,
                _pair_count=pair_count,
                _has_alpha_grad=eff_alpha_grad,
                _det_perm=det_perm,
                _compact_vis=compact_vis_3d,
                _radii=radii,
                _vis_words=vis_words,
                _mask_sh_grad=visible_only,
                _pack_sh3=pack_sh3,
                _skip_invisible_zero=bool(
                    _defer_sh_bwd
                    and (not effective_packed)
                    and (not batch_shape)
                    and C == 1
                    and sh_degree is not None
                    and (not deterministic)
                    and num_chunks == 1
                    and render_mode in ("RGB", "RGB+ED", "RGB+D")
                ),
            )
        rendered_chunks.append(r_c)
        if chunk_idx == 0:
            render_alphas = r_a

    assert render_alphas is not None
    rendered_all = (
        rendered_chunks[0]
        if len(rendered_chunks) == 1
        else jnp.concatenate(rendered_chunks, axis=-1)
    )

    # 5. Slice outputs & normalize expected depth
    render_colors, render_extra = _slice_rendered_outputs(
        rendered_all,
        render_alphas,
        render_mode=render_mode,
        color_dim=color_dim,
        extra_dim=extra_dim,
        has_extra=extra_signals is not None,
    )

    meta_isect_ids, meta_flatten_ids = _finalize_isect_meta(
        isect_ids,
        flatten_ids,
        pair_count,
        lazy_tail_mask=(not _skip_isect_tail) and can_skip_tail,
        compact_vis=compact_vis_3d,
        n_entries=int(depths.size),
    )
    meta: dict[str, Any] = {
        "batch_ids": batch_ids,
        "camera_ids": camera_ids,
        "gaussian_ids": gaussian_ids,
        "radii": meta_radii,
        "means2d": meta_means2d,
        "depths": meta_depths,
        "conics": meta_conics,
        "opacities": meta_opacities,
        "tile_width": tile_width,
        "tile_height": tile_height,
        "tiles_per_gauss": tiles_per_gauss,
        "isect_ids": meta_isect_ids,
        "flatten_ids": meta_flatten_ids,
        "isect_offsets": isect_offsets,
        "width": width,
        "height": height,
        "tile_size": resolved_tile_size,
        "n_batches": B,
        "n_cameras": meta_n_cameras,
    }
    if distributed and world_size > 1:
        meta["n_local_cameras"] = local_C
        meta["world_size"] = world_size
    if pair_count is not None:
        meta["pair_count"] = pair_count
    meta["max_isects_required"] = isect_required[0]
    meta["isect_overflow"] = isect_overflow[0]
    if _projection_grad_carriers is not None:
        # The pullback checks radii before reading unmasked conics.
        meta["_projection_conics"] = conics
    if vis_words is not None:
        # The same visibility as radii, one bit per Gaussian (see the projection kernel).
        meta["_vis_words"] = vis_words
    if _defer_sh_bwd:
        meta["sh_colors"] = sh_colors
    if render_extra is not None:
        meta["render_extra_signals"] = render_extra
    if return_normals and render_normals is not None:
        meta["normals"] = render_normals
    return render_colors, render_alphas, meta


def rasterization_2dgs(
    means: Array,
    quats: Array,
    scales: Array,
    opacities: Array,
    colors: Array,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    eps2d: float = 0.3,
    sh_degree: int | None = None,
    packed: bool = False,
    tile_size: int = 16,
    backgrounds: Array | None = None,
    render_mode: RenderMode = "RGB",
    sparse_grad: bool = False,
    absgrad: bool = False,
    distloss: bool = False,
    depth_mode: Literal["expected", "median"] = "expected",
    *,
    max_isects: int | None = None,
    gradient_2dgs_carrier: Array | None = None,
    _skip_shN_grad: bool = False,
    _compute_cam_grad: bool = True,
    _means_sh: Array | None = None,
    _skip_isect_tail: bool = False,
    _defer_sh_bwd: bool = False,
    _packed_slots: tuple[Array, int] | None = None,
    _active_sh_degree: Array | None = None,
    _shn_v_gate: tuple[Array, Array] | None = None,
    _skip_aux_outputs: bool = False,
    _skip_median: bool = False,
    _camera_space_normals: bool = False,
    _skip_depth_normal: bool = False,
    _visible_only_projection: bool = False,
    _defer_activation_bwd: bool = False,
    _projection_grad_carriers: tuple[Array, ...] | None = None,
) -> tuple[Array, Array, Array, Array | None, Array, Array, dict[str, Any]]:
    """Differentiable 2D Gaussian Splatting (surfel) rasterization matching gsplat."""
    means = jnp.asarray(means)
    _means_sh = None if _means_sh is None else jnp.asarray(_means_sh)
    quats = jnp.asarray(quats)
    scales = jnp.asarray(scales)
    opacities = jnp.asarray(opacities)
    if isinstance(colors, tuple):
        colors = (jnp.asarray(colors[0]), jnp.asarray(colors[1]))
    else:
        colors = jnp.asarray(colors)
    viewmats = jnp.asarray(viewmats)
    Ks = jnp.asarray(Ks)

    has_color = render_mode_has_color(render_mode)
    has_depth = render_mode_has_depth(render_mode)
    has_exp_depth = render_mode_has_expected_depth(render_mode)
    if distloss and not has_depth:
        raise ValueError("distloss=True requires a depth render_mode (D, ED, RGB+D, RGB+ED)")

    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    n_imgs = B * C

    want_fused_ell_2d = (
        (not packed)
        and N > 0
        and (
            (_use_pallas(means.dtype) and _use_pallas(opacities.dtype))
            or (_use_cute(means.dtype) and _use_cute(opacities.dtype))
        )
        and not bool(jax.config.jax_enable_x64)
        and means.shape[:-2] == viewmats.shape[:-3] == Ks.shape[:-3]
        and quats.shape[:-2] == means.shape[:-2]
        and scales.shape[:-2] == means.shape[:-2]
        and opacities.shape == (*batch_shape, N)
    )
    # Fused trainer only. Tile counting gates by radii and, from _COMPACT_VIS_IDS_MIN rows on,
    # depth sorting and AoS packing use compact visible IDs, so the culled rows of the
    # projection and SH outputs (and of their gradients) are never read: skip writing them, and
    # give the zero fill, projection backward and Adam tail 32-row visibility words, not radii.
    vis_only_2d = False
    if _visible_only_projection and want_fused_ell_2d and _defer_sh_bwd:
        if _use_pallas(means.dtype):
            from .pallas.isect import _COMPACT_VIS_IDS_MIN as _vis_min_2d
        else:
            from .kernels.isect import _COMPACT_VIS_IDS_MIN as _vis_min_2d

        vis_only_2d = bool(
            C == 1
            and not batch_shape
            and not _compute_cam_grad
            and tile_size == 16
            and sh_degree is not None
            and render_mode in ("RGB", "RGB+D", "RGB+ED")
            and isinstance(colors, tuple)
            and colors[0].shape[-1] == 3
            and max_isects is not None
            and max_isects > 0
            and N >= _vis_min_2d
            and math.ceil(width / 16) * math.ceil(height / 16) <= 1 << 24
        )
    defer_act_2d = bool(
        _defer_activation_bwd
        and want_fused_ell_2d
        and C == 1
        and not batch_shape
        and _use_pallas(means.dtype)
    )
    tile_count_spec_2d: tuple[int, int, int, bool] | None = None
    if want_fused_ell_2d and _use_pallas(means.dtype) and tile_size <= 16:
        from .pallas.isect import should_use_inline_meta_3dgs

        tw_2d_p = math.ceil(width / tile_size)
        th_2d_p = math.ceil(height / tile_size)
        is_pad_2d_p = (
            max_isects is not None
            or isinstance(means, jax.core.Tracer)
            or isinstance(viewmats, jax.core.Tracer)
        )
        c_dim_2d_est = (
            0
            if not has_color
            else int(colors[0].shape[-1] if isinstance(colors, tuple) else colors.shape[-1])
        )
        feat_cdim_2d_est = c_dim_2d_est + (1 if has_depth else 0)
        can_cmp_2d_est = (
            is_pad_2d_p and (not packed) and tile_size == 16 and feat_cdim_2d_est in (2, 3, 4)
        )
        use_inl_2d = should_use_inline_meta_3dgs(
            B * C * N,
            B * C,
            tw_2d_p,
            th_2d_p,
            sort=True,
            packed=False,
            x64=False,
            use_accutile=True,
            has_lp=True,
            is_padded_call=is_pad_2d_p,
            return_det_perm=False,
            return_compact_vis=can_cmp_2d_est,
        )
        tile_count_spec_2d = (tile_size, tw_2d_p, th_2d_p, use_inl_2d)
    proj_out = fully_fused_projection_2dgs(
        means,
        quats,
        scales,
        viewmats,
        Ks,
        width,
        height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        packed=packed,
        sparse_grad=sparse_grad,
        _compute_cam_grad=_compute_cam_grad,
        _packed_slots=_packed_slots if packed else None,
        _ell_opacities=(opacities if defer_act_2d else jax.lax.stop_gradient(opacities))
        if want_fused_ell_2d
        else None,
        _ell_include_lp_pad=False,
        _visible_only=vis_only_2d,
        _vis_words=vis_only_2d,
        _defer_activation_bwd=defer_act_2d,
        _tile_count_spec=tile_count_spec_2d,
    )
    vis_words_2d: Array | None = None
    if vis_only_2d:
        *proj_out, vis_words_2d = proj_out
    tile_counts_2d: Array | None = None
    if tile_count_spec_2d is not None:
        *proj_out, tile_counts_2d = proj_out
    fused_ell_m2d_2d: Array | None = None
    fused_ell_con_2d: Array | None = None
    if packed:
        (
            batch_ids,
            camera_ids,
            gaussian_ids,
            _indptr,
            radii,
            means2d,
            depths,
            ray_transforms,
            normals,
        ) = proj_out
        proj_opacities = opacities.reshape(B, N)[batch_ids, gaussian_ids]
    else:
        batch_ids = camera_ids = gaussian_ids = None
        if defer_act_2d:
            (
                radii,
                means2d,
                depths,
                ray_transforms,
                normals,
                fused_ell_m2d_2d,
                fused_ell_con_2d,
                proj_opacities,
            ) = proj_out
        elif want_fused_ell_2d:
            (
                radii,
                means2d,
                depths,
                ray_transforms,
                normals,
                fused_ell_m2d_2d,
                fused_ell_con_2d,
            ) = proj_out
            proj_opacities = jnp.broadcast_to(opacities[..., None, :], (*batch_shape, C, N))
        else:
            radii, means2d, depths, ray_transforms, normals = proj_out
            proj_opacities = jnp.broadcast_to(opacities[..., None, :], (*batch_shape, C, N))

    proj_2d_state: tuple[Array, Array] | None = None
    if (
        _projection_grad_carriers is not None
        and len(_projection_grad_carriers) == 5
        and vis_only_2d
        and defer_act_2d
        and not packed
        and _use_pallas(means.dtype)
    ):
        proj_2d_state = (jax.lax.stop_gradient(ray_transforms), jax.lax.stop_gradient(means2d))
        means2d = jax.lax.stop_gradient(means2d) + _projection_grad_carriers[0]
        ray_transforms = jax.lax.stop_gradient(ray_transforms) + _projection_grad_carriers[1]
        proj_opacities = jax.lax.stop_gradient(proj_opacities) + _projection_grad_carriers[2]
        depths = (
            jax.lax.stop_gradient(depths) + _projection_grad_carriers[3]
            if has_depth
            else jax.lax.stop_gradient(depths)
        )
        normals = (
            jax.lax.stop_gradient(normals) + _projection_grad_carriers[4]
            if not _skip_aux_outputs
            else jax.lax.stop_gradient(normals)
        )

    if gradient_2dgs_carrier is not None:
        densify = (
            gradient_2dgs_carrier.reshape(B, C, N, 2)[batch_ids, camera_ids, gaussian_ids]
            if (
                packed
                and batch_ids is not None
                and camera_ids is not None
                and gaussian_ids is not None
            )
            else gradient_2dgs_carrier
        )
    else:
        densify = jnp.zeros_like(means2d)

    valid_gauss = jnp.all(radii > 0, axis=-1)
    pack_sh3_2d: tuple[Array, Array, Array, Array] | None = None
    mask_sh_grad_2d = False
    if (
        vis_only_2d
        and has_color
        and sh_degree is not None
        and _use_pallas(means.dtype)
        and _use_pallas(depths.dtype)
        and not bool(jax.config.jax_enable_x64)
    ):
        mask_sh_grad_2d = True
        if (
            sh_degree == 3
            and _shn_v_gate is None
            and _means_sh is None
            and isinstance(colors, tuple)
            and colors[0].shape == (N, 1, 3)
            and colors[1].shape == (N, 15, 3)
            and means.dtype == colors[0].dtype == colors[1].dtype == jnp.float32
        ):
            from .pallas._mgpu import _is_blackwell

            if _is_blackwell():
                act_deg_arr = (
                    jnp.asarray(_active_sh_degree, dtype=jnp.int32).reshape(1)
                    if _active_sh_degree is not None
                    else jnp.full((1,), 3, dtype=jnp.int32)
                )
                pack_sh3_2d = (
                    means.reshape(-1),
                    viewmats.astype(jnp.float32).reshape(-1),
                    colors[1].reshape(-1),
                    act_deg_arr,
                )
    if pack_sh3_2d is not None:
        assert isinstance(colors, tuple)
        c_eval = colors[0].reshape(1, N, 3)
    elif sh_degree is not None:
        sh_coeffs_2d: Any = (
            _gather_packed_sh(colors, batch_shape, C, N, batch_ids, camera_ids, gaussian_ids)
            if (packed and gaussian_ids is not None)
            else colors
        )
        c_eval = spherical_harmonics(
            sh_degree,
            means if _means_sh is None else _means_sh,
            viewmats,
            sh_coeffs_2d,
            masks=valid_gauss,
            batch_ids=batch_ids,
            camera_ids=camera_ids,
            gaussian_ids=gaussian_ids,
            clamp_rgb=True,
            _skip_shN_grad=_skip_shN_grad,
            _compute_cam_grad=_compute_cam_grad,
            _defer_bwd=_defer_sh_bwd,
            _visible_only=vis_only_2d,
            _radii_mask=None if packed else radii,
            _active_sh_degree=_active_sh_degree,
            _shn_v_gate=_shn_v_gate,
        )
    else:
        c_eval = _normalize_feature_layout(
            colors, batch_shape, C, N, packed, batch_ids, camera_ids, gaussian_ids
        )

    # With color and depth, the rasterizer renders depth as one more channel after the colors.
    # It takes the depth values separately so the concatenated features (and the split of their
    # gradient) need not be materialized.
    depth_feature: Array | None = None
    if has_color and has_depth:
        features = c_eval
        depth_feature = depths
    elif has_depth:
        features = depths[..., None]
    else:
        features = c_eval

    tile_width = math.ceil(width / tile_size)
    tile_height = math.ceil(height / tile_size)
    feat_cdim_2d = int(features.shape[-1]) + (0 if depth_feature is None else 1)
    use_pallas_2d = (
        _use_pallas(features.dtype)
        and _use_pallas(depths.dtype)
        and not bool(jax.config.jax_enable_x64)
    )
    use_cute_2d = (
        _use_cute(features.dtype)
        and _use_cute(depths.dtype)
        and not bool(jax.config.jax_enable_x64)
    )
    can_skip_tail_2d = (
        (use_pallas_2d or use_cute_2d)
        and tile_size <= 16
        and feat_cdim_2d <= 64
        and not bool(jax.config.jax_enable_x64)
    )
    lp_inv_sq_2d: float | None = None
    if (use_pallas_2d or use_cute_2d) and int(depths.size) > 0:
        lp_inv_sq_2d = float(FILTER_INV_SQUARE_2DGS)
        if fused_ell_m2d_2d is not None and fused_ell_con_2d is not None:
            isect_ell_m2d_2d, isect_con_2d = fused_ell_m2d_2d, fused_ell_con_2d
        elif use_pallas_2d:
            from .pallas.isect import conics_from_2dgs_pallas

            isect_ell_m2d_2d, isect_con_2d = conics_from_2dgs_pallas(
                jax.lax.stop_gradient(means2d),
                radii,
                jax.lax.stop_gradient(ray_transforms),
                jax.lax.stop_gradient(proj_opacities),
                include_lp_pad=False,
            )
        else:
            from .kernels.projection_2dgs import conics_from_2dgs_cute

            isect_ell_m2d_2d, isect_con_2d = conics_from_2dgs_cute(
                jax.lax.stop_gradient(means2d),
                radii,
                jax.lax.stop_gradient(ray_transforms),
                jax.lax.stop_gradient(proj_opacities),
                include_lp_pad=False,
            )
        isect_opa_2d: Array | None = jax.lax.stop_gradient(proj_opacities)
    else:
        isect_ell_m2d_2d = None
        isect_con_2d = None
        isect_opa_2d = None
    can_compact_2d = (
        can_skip_tail_2d
        and (use_pallas_2d or use_cute_2d)
        and (not packed)
        and tile_size == 16
        and feat_cdim_2d in (2, 3, 4)
    )
    assert can_compact_2d or not vis_only_2d
    isect_res_2d = isect_tiles(
        jax.lax.stop_gradient(means2d),
        radii,
        jax.lax.stop_gradient(depths),
        tile_size,
        tile_width,
        tile_height,
        sort=True,
        packed=packed,
        n_images=n_imgs if packed else None,
        image_ids=(batch_ids * C + camera_ids) if packed else None,
        gaussian_ids=gaussian_ids,
        conics=isect_con_2d,
        opacities=isect_opa_2d,
        max_isects=max_isects,
        _skip_tail=can_skip_tail_2d,
        _return_pair_count=True,
        _return_overflow=True,
        _return_compact_vis=can_compact_2d,
        _ell_means2d=isect_ell_m2d_2d,
        _lp_filter_inv_sq=lp_inv_sq_2d,
        _precomputed_counts=(
            (tile_counts_2d, tile_count_spec_2d[3])
            if (tile_counts_2d is not None and tile_count_spec_2d is not None)
            else None
        ),
    )
    compact_vis_2d = None
    if can_compact_2d:
        *isect_res_2d, compact_vis_2d = isect_res_2d
    (
        tiles_per_gauss,
        isect_ids,
        flatten_ids,
        pair_count_2d,
        isect_required,
        isect_overflow,
    ) = isect_res_2d
    isect_offsets = isect_offset_encode(
        isect_ids, n_imgs, tile_width, tile_height, _pair_count=pair_count_2d
    ).reshape(*batch_shape, C, tile_height, tile_width)

    bg_full = None
    if backgrounds is not None:
        bg_arr = jnp.asarray(backgrounds, dtype=features.dtype)
        if bg_arr.shape[-1] < feat_cdim_2d:
            pad_ch = feat_cdim_2d - bg_arr.shape[-1]
            bg_full = jnp.concatenate(
                [bg_arr, jnp.zeros((*bg_arr.shape[:-1], pad_ch), dtype=bg_arr.dtype)], axis=-1
            )
        else:
            bg_full = bg_arr

    (
        render_colors,
        render_alphas,
        render_normals_cam,
        render_distort,
        render_median,
    ) = rasterize_to_pixels_2dgs(
        means2d,
        ray_transforms,
        features,
        proj_opacities,
        normals,
        densify,
        width,
        height,
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds=bg_full,
        packed=packed,
        absgrad=absgrad,
        distloss=distloss,
        _pair_count=pair_count_2d,
        _compact_vis=compact_vis_2d,
        _radii=radii,
        _skip_invisible_zero=bool(
            _defer_sh_bwd
            and (not packed)
            and (not batch_shape)
            and C == 1
            and sh_degree is not None
            and render_mode in ("RGB", "RGB+ED", "RGB+D")
        ),
        _skip_aux_outputs=bool(_skip_aux_outputs and (not has_depth) and render_mode == "RGB"),
        _skip_median=bool(_skip_median and depth_mode != "median"),
        _depth_feature=depth_feature,
        _vis_words=vis_words_2d,
        _mask_sh_grad=mask_sh_grad_2d,
        _pack_sh3=pack_sh3_2d,
    )

    raw_render_colors = render_colors
    # The Trainer's fused geometry loss reads the raw (alpha-weighted) depth channel and
    # computes the depth normals itself (``_skip_depth_normal``).
    if has_exp_depth and not _skip_depth_normal:
        depth_ch = raw_render_colors[..., -1:] / jnp.maximum(render_alphas, 1e-10)
        render_colors = (
            jnp.concatenate([raw_render_colors[..., :-1], depth_ch], axis=-1)
            if has_color
            else depth_ch
        )

    render_normals_from_depth = None
    if _camera_space_normals:
        # Camera-space mode (the Trainer with fixed viewmats): R is orthogonal, so
        # <R n_cam, R n_depth_cam> == <n_cam, n_depth_cam>; skip the world transforms.
        if has_depth and has_color and not _skip_depth_normal:
            depth_for_norm = render_median if depth_mode == "median" else render_colors[..., -1:]
            render_normals_from_depth = depth_to_normal_cam(depth_for_norm, Ks)
            if render_normals_from_depth.ndim > 3 and render_normals_from_depth.shape[0] == 1:
                render_normals_from_depth = render_normals_from_depth[0]
        render_normals = render_normals_cam
    else:
        camtoworlds = _analytic_inv_4x4(viewmats)
        if has_depth and has_color:
            if use_pallas_2d and raw_render_colors.dtype == jnp.float32:
                from .pallas.post_process import depth_to_normal_pallas

                if depth_mode == "median":
                    render_normals_from_depth = depth_to_normal_pallas(
                        render_median, camtoworlds, Ks
                    )
                else:
                    render_normals_from_depth = depth_to_normal_pallas(
                        raw_render_colors[..., -1:],
                        camtoworlds,
                        Ks,
                        alphas=render_alphas,
                        div_alpha=has_exp_depth,
                    )
            else:
                depth_for_norm = (
                    render_median if depth_mode == "median" else render_colors[..., -1:]
                )
                render_normals_from_depth = depth_to_normal(depth_for_norm, camtoworlds, Ks)
            if render_normals_from_depth.ndim > 3 and render_normals_from_depth.shape[0] == 1:
                render_normals_from_depth = render_normals_from_depth[0]

        # Rotate camera-space rendered normals to world space via elementwise 3x3 matvec
        # (avoids XLA lowering einsum to padded GEMM kernels in both fwd and bwd).
        rot_c2w = camtoworlds[..., :3, :3]
        nx_c = render_normals_cam[..., 0]
        ny_c = render_normals_cam[..., 1]
        nz_c = render_normals_cam[..., 2]
        render_normals = jnp.stack(
            [
                rot_c2w[..., 0, 0][..., None, None] * nx_c
                + rot_c2w[..., 0, 1][..., None, None] * ny_c
                + rot_c2w[..., 0, 2][..., None, None] * nz_c,
                rot_c2w[..., 1, 0][..., None, None] * nx_c
                + rot_c2w[..., 1, 1][..., None, None] * ny_c
                + rot_c2w[..., 1, 2][..., None, None] * nz_c,
                rot_c2w[..., 2, 0][..., None, None] * nx_c
                + rot_c2w[..., 2, 1][..., None, None] * ny_c
                + rot_c2w[..., 2, 2][..., None, None] * nz_c,
            ],
            axis=-1,
        )

    meta_isect_ids, meta_flatten_ids = _finalize_isect_meta(
        isect_ids,
        flatten_ids,
        pair_count_2d,
        lazy_tail_mask=(not _skip_isect_tail) and can_skip_tail_2d,
        compact_vis=compact_vis_2d,
        n_entries=int(depths.size),
    )
    meta: dict[str, Any] = {
        "camera_ids": camera_ids,
        "gaussian_ids": gaussian_ids,
        "radii": radii,
        "means2d": means2d,
        "depths": depths,
        "ray_transforms": ray_transforms,
        "opacities": proj_opacities,
        "normals": normals,
        "tile_width": tile_width,
        "tile_height": tile_height,
        "tiles_per_gauss": tiles_per_gauss,
        "isect_ids": meta_isect_ids,
        "flatten_ids": meta_flatten_ids,
        "isect_offsets": isect_offsets,
        "width": width,
        "height": height,
        "tile_size": tile_size,
        "n_cameras": C,
        "render_distort": render_distort,
        "gradient_2dgs": densify,
    }
    if pair_count_2d is not None:
        meta["pair_count"] = pair_count_2d
    meta["max_isects_required"] = isect_required[0]
    meta["isect_overflow"] = isect_overflow[0]
    if _defer_sh_bwd:
        meta["sh_colors"] = None if mask_sh_grad_2d else c_eval
    if vis_words_2d is not None:
        # Same layout as radii > 0 (one camera): the trainer's Adam tail reads them instead.
        meta["_vis_words"] = vis_words_2d
    if proj_2d_state is not None:
        meta["_projection_2dgs_state"] = proj_2d_state
    return (
        render_colors,
        render_alphas,
        render_normals,
        render_normals_from_depth,
        render_distort,
        render_median,
        meta,
    )


def rasterization_inria_wrapper(
    means: Array,
    quats: Array,
    scales: Array,
    opacities: Array,
    colors: Array,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    near_plane: float = 0.01,
    far_plane: float = 100.0,
    eps2d: float = 0.3,
    sh_degree: int | None = None,
    backgrounds: Array | None = None,
    **kwargs: Any,
) -> tuple[Array, Array, dict[str, Any]]:
    """API-compatible wrapper delegating to `rasterization` (INRIA comparison shim)."""
    return rasterization(
        means,
        quats,
        scales,
        opacities,
        colors,
        viewmats,
        Ks,
        width,
        height,
        near_plane=near_plane,
        far_plane=far_plane,
        eps2d=eps2d,
        sh_degree=sh_degree,
        backgrounds=backgrounds,
        packed=False,
        **kwargs,
    )


def rasterization_2dgs_inria_wrapper(
    means: Array,
    quats: Array,
    scales: Array,
    opacities: Array,
    colors: Array,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    near_plane: float = 0.01,
    far_plane: float = 100.0,
    eps2d: float = 0.3,
    sh_degree: int | None = None,
    backgrounds: Array | None = None,
    depth_ratio: int = 0,
    **kwargs: Any,
) -> tuple[Array, Array, Array, Array | None, Array, Array, dict[str, Any]]:
    """API-compatible wrapper delegating to `rasterization_2dgs` (INRIA 2DGS shim)."""
    depth_mode: Literal["expected", "median"] = "median" if depth_ratio >= 0.5 else "expected"
    return rasterization_2dgs(
        means,
        quats,
        scales,
        opacities,
        colors,
        viewmats,
        Ks,
        width,
        height,
        near_plane=near_plane,
        far_plane=far_plane,
        eps2d=eps2d,
        sh_degree=sh_degree,
        backgrounds=backgrounds,
        packed=False,
        depth_mode=kwargs.pop("depth_mode", depth_mode),
        **kwargs,
    )


__all__ = [
    "RasterizeMode",
    "RenderMode",
    "RendererConfig",
    "RendererConfig_MixedBatch",
    "RendererConfig_ParallelBatch",
    "rasterization",
    "rasterization_2dgs",
    "rasterization_2dgs_inria_wrapper",
    "rasterization_inria_wrapper",
    "render_mode_has_color",
    "render_mode_has_depth",
    "render_mode_has_depth_channel",
    "render_mode_has_expected_depth",
    "render_mode_has_hit_distance",
    "render_mode_has_only_color",
    "render_mode_has_only_depth_channel",
]
