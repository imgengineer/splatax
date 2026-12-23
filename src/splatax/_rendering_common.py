# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared config types, validation, projection, and feature helpers for rendering."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Literal, NamedTuple, get_args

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
from ._lidar import RowOffsetStructuredSpinningLidarModelParametersExt
from ._ops import (
    fully_fused_projection,
    fully_fused_projection_with_ut,
    renderer_config_mixed_batch,
    renderer_config_parallel_batch,
    spherical_harmonics,
)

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


def _validate_render_mode(render_mode: RenderMode) -> None:
    if render_mode not in get_args(RenderMode):
        raise ValueError(
            f"Unsupported render_mode {render_mode!r}; expected one of {get_args(RenderMode)}"
        )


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
    if arr.ndim == 3:  # shared by all scenes
        return arr[gaussian_ids]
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
    if feats.shape[-3 if has_c_dim else -2 : -1] != ((C, N) if has_c_dim else (N,)):
        raise ValueError(
            f"Expected features of shape [..., N, D] or [..., C, N, D] with C={C} and N={N}, got "
            f"{feats.shape}. SH coefficients [N, K, D] need sh_degree "
            "(or extra_signals_sh_degree)."
        )
    if packed:
        assert batch_ids is not None and camera_ids is not None and gaussian_ids is not None
        if has_c_dim:
            return feats.reshape(B, C, N, D)[batch_ids, camera_ids, gaussian_ids]
        return feats.reshape(B, N, D)[batch_ids, gaussian_ids]
    if has_c_dim:
        return feats
    return jnp.broadcast_to(feats[..., None, :, :], (*batch_shape, C, N, D))


def _resolve_distributed_axis(
    distributed_axis_name: str | None, varying: frozenset = frozenset()
) -> tuple[str | None, int]:
    """Return ``(axis_name, world_size)`` of the mapped axis that shards the Gaussians.

    ``varying`` holds the mapped axes over which the Gaussians differ. Outside ``shard_map``
    and without a name there is one device, which holds the whole scene.
    """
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
    if distributed_axis_name is not None or varying:
        raise ValueError(
            f"distributed=True found no mapped axis named {' or '.join(map(repr, candidates))}. "
            "Pass the axis of the enclosing jax.shard_map or jax.pmap as distributed_axis_name"
            + (f"; the Gaussians vary over {sorted(varying)}." if varying else ".")
        )
    return None, 1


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

    _validate_render_mode(render_mode)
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


@jax.custom_vjp
def _warn_ut_gradient(x: Array) -> Array:
    """Identity that warns when a gradient with respect to ``x`` is requested."""
    return x


def _warn_ut_gradient_fwd(x: Array) -> tuple[Array, None]:
    warnings.warn(
        "with_ut=True on the Pallas and CuTe backends has no gradient with respect to means, "
        "quats and scales; pass with_eval3d=True as well to train the geometry.",
        stacklevel=2,
    )
    return x, None


_warn_ut_gradient.defvjp(_warn_ut_gradient_fwd, lambda _, g: (g,))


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


class _ProjectionLayout(NamedTuple):
    """Projection indices for viewing per-Gaussian or per-camera features."""

    batch_shape: tuple[int, ...]
    cameras: int
    gaussians: int
    packed: bool
    batch_ids: Array | None
    camera_ids: Array | None
    gaussian_ids: Array | None

    def features(self, values: Array) -> Array:
        return _normalize_feature_layout(
            values,
            self.batch_shape,
            self.cameras,
            self.gaussians,
            self.packed,
            self.batch_ids,
            self.camera_ids,
            self.gaussian_ids,
        )

    def sh_coeffs(self, values: Array | tuple[Array, Array]) -> Array | tuple[Array, Array]:
        if not self.packed or self.gaussian_ids is None:
            return values
        return _gather_packed_sh(
            values,
            self.batch_shape,
            self.cameras,
            self.gaussians,
            self.batch_ids,
            self.camera_ids,
            self.gaussian_ids,
        )


def _evaluate_colors(
    layout: _ProjectionLayout,
    colors: Array | tuple[Array, Array],
    sh_degree: int | None,
    means: Array,
    viewmats: Array,
    radii: Array,
    valid_gauss: Array | None,
    *,
    viewmats_rs: Array | None = None,
    skip_shN_grad: bool,
    compute_cam_grad: bool,
    defer_sh_bwd: bool,
    visible_only: bool,
    active_sh_degree: Array | None,
    shn_v_gate: tuple[Array, Array] | None,
) -> Array:
    """Evaluate RGB or gather direct features in the projected layout."""
    if sh_degree is None:
        if isinstance(colors, tuple):
            raise ValueError("colors=(sh0, shN) are SH coefficients and need sh_degree")
        return layout.features(colors)
    return spherical_harmonics(
        sh_degree,
        means,
        viewmats,
        layout.sh_coeffs(colors),
        masks=valid_gauss,
        batch_ids=layout.batch_ids,
        camera_ids=layout.camera_ids,
        gaussian_ids=layout.gaussian_ids,
        viewmats_rs=viewmats_rs,
        clamp_rgb=True,
        _skip_shN_grad=skip_shN_grad,
        _compute_cam_grad=compute_cam_grad,
        _defer_bwd=defer_sh_bwd,
        _visible_only=visible_only,
        _radii_mask=None if layout.packed else radii,
        _active_sh_degree=active_sh_degree,
        _shn_v_gate=shn_v_gate,
    )


def _pack_sh3_inputs(
    means: Array,
    viewmats: Array,
    colors: Array | tuple[Array, Array] | None,
    sh_degree: int | None,
    active_degree: Array | None,
    *,
    pallas: bool,
    is_2dgs: bool,
) -> tuple[Array, Array, Array, Array] | None:
    """Defer eligible SH3 evaluation to the compact rasterizer's packing kernel."""
    n = means.shape[-2]
    if not (
        sh_degree == 3
        and isinstance(colors, tuple)
        and colors[0].shape == (n, 1, 3)
        and colors[1].shape == (n, 15, 3)
        and means.dtype == colors[0].dtype == colors[1].dtype == jnp.float32
    ):
        return None
    if pallas:
        from .pallas._mgpu import _is_blackwell

        if not _is_blackwell():
            return None

    def degree_array() -> Array:
        if active_degree is None:
            return jnp.full((1,), 3, dtype=jnp.int32)
        return jnp.asarray(active_degree, dtype=jnp.int32).reshape(1)

    # Preserve the existing StableHLO operation order and compilation cache keys.
    # Blackwell 3DGS reshapes the degree after the three feature buffers.
    degree = None if pallas and not is_2dgs else degree_array()
    return (
        means.reshape(-1),
        viewmats.astype(jnp.float32).reshape(-1),
        colors[1].reshape(-1),
        degree if degree is not None else degree_array(),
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
    valid_gauss: Array | None,
    render_mode: RenderMode,
    layout: _ProjectionLayout,
    radii: Array,
    skip_shN_grad: bool = False,
    compute_cam_grad: bool = True,
    defer_sh_bwd: bool = False,
    visible_only: bool = False,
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
        c_eval = _evaluate_colors(
            layout,
            colors,
            sh_degree,
            means,
            proj_viewmats,
            radii,
            valid_gauss,
            viewmats_rs=viewmats_rs,
            skip_shN_grad=skip_shN_grad,
            compute_cam_grad=compute_cam_grad,
            defer_sh_bwd=defer_sh_bwd,
            visible_only=visible_only,
            active_sh_degree=active_sh_degree,
            shn_v_gate=shn_v_gate,
        )
        color_dim = int(c_eval.shape[-1])
        feat_parts.append(c_eval)

    extra_dim = 0
    if extra_signals is not None:
        if extra_signals_sh_degree is not None:
            ex_eval = (
                spherical_harmonics(
                    extra_signals_sh_degree,
                    means,
                    proj_viewmats,
                    layout.sh_coeffs(extra_signals),
                    masks=valid_gauss,
                    batch_ids=layout.batch_ids,
                    camera_ids=layout.camera_ids,
                    gaussian_ids=layout.gaussian_ids,
                    viewmats_rs=viewmats_rs,
                    _compute_cam_grad=compute_cam_grad,
                )
                + 0.5
            )
        else:
            ex_eval = layout.features(extra_signals)
        extra_dim = int(ex_eval.shape[-1])
        feat_parts.append(ex_eval)

    if has_depth:
        feat_parts.append(jnp.zeros_like(depths)[..., None] if has_hit else depths[..., None])

    features = feat_parts[0] if len(feat_parts) == 1 else jnp.concatenate(feat_parts, axis=-1)
    return features, color_dim, extra_dim


def _pad_background(
    backgrounds: Array | None, color_dim: int, extra_dim: int, has_depth: bool, dtype
) -> Array | None:
    """Extend ``backgrounds`` with zeros for the depth channel and, if left out, extra signals."""
    if backgrounds is None or color_dim + extra_dim == 0:
        return None
    bg_arr = jnp.asarray(backgrounds, dtype=dtype)
    if bg_arr.shape[-1] not in (color_dim or extra_dim, color_dim + extra_dim):
        raise ValueError(
            f"backgrounds need one value for each of the {color_dim} color channels"
            + (f", optionally followed by the {extra_dim} extra signals" if extra_dim else "")
            + f", got shape {bg_arr.shape}"
        )
    pad_ch = color_dim + extra_dim + int(has_depth) - bg_arr.shape[-1]
    if pad_ch:
        return jnp.concatenate(
            [bg_arr, jnp.zeros((*bg_arr.shape[:-1], pad_ch), dtype=bg_arr.dtype)], axis=-1
        )
    return bg_arr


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
