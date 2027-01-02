# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""3DGS, 2DGS, sparse, and Eval3D pixel rasterization primitive dispatchers."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from ..backend import require_deterministic_fallback, use_cute, use_pallas
from ..cameras import Cameras
from ..constants import TRANSMITTANCE_THRESHOLD
from ..pure_jax.rasterize import _rasterize_to_pixels
from ..pure_jax.rasterize_2dgs import _rasterize_to_pixels_2dgs
from ..pure_jax.rasterize_eval3d import _eval3d_rays, _rasterize_to_pixels_eval3d_extra


def rasterize_3dgs(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    absgrad: bool = False,
    *,
    absgrad_carrier: Array | None = None,
    deterministic: bool = False,
    _pair_count: Array | None = None,
    _has_alpha_grad: bool = True,
    _compact_vis: tuple[Array, Array] | None = None,
    _radii: Array | None = None,
    _vis_words: Array | None = None,
    _skip_invisible_zero: bool = False,
    _mask_sh_grad: bool = False,
    _pack_sh3: tuple[Array, Array, Array, Array] | None = None,
    _rows: Array | None = None,
    _grad_rows: Array | None = None,
    _min_transmittance: float = TRANSMITTANCE_THRESHOLD,
) -> tuple[Array, Array]:
    """Rasterize projected 3D Gaussians into images by tile-based alpha compositing.

    Each pixel composites, front to back, the Gaussians that intersect its tile, with
    ``alpha = min(0.99, opacity * exp(-sigma))`` and ``sigma`` half the conic quadratic form at
    the pixel center. Contributions with ``alpha < 1/255`` are skipped, and compositing stops
    before a contribution would bring the transmittance to ``1e-4`` or below. Integer and
    boolean arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``.
        conics: Upper triangles ``(xx, xy, yy)`` of the inverse 2D covariances,
            ``(..., C, N, 3)``.
        colors: Colors or features with ``D`` channels, ``(..., C, N, D)``.
        opacities: Opacities, ``(..., C, N)``.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Tile edge length in pixels.
        isect_offsets: Per-tile start offsets from :func:`encode_tile_offsets`,
            ``(..., C, tile_height, tile_width)``; their leading dimensions set the batch
            shape of the outputs.
        flatten_ids: Sorted intersections from :func:`intersect_tiles`, ``(n_isects,)``; they
            index the flattened Gaussian arrays, and negative entries mark padding.
        backgrounds: Optional background colors, ``(..., C, D)``, weighted by the final
            transmittance; ``None`` means zero.
        masks: Optional boolean tile mask, ``(..., C, tile_height, tile_width)``; pixels of
            masked-out tiles receive only the background and zero alpha.
        absgrad: When ``True`` and ``absgrad_carrier`` is given, the backward pass also
            accumulates absolute ``means2d`` gradients; without a carrier it has no effect.
        absgrad_carrier: Optional array with the shape of ``means2d`` whose values are not
            read. With ``absgrad=True``, its gradient receives, for each Gaussian, the sum
            over pixels of the component-wise absolute values of the ``means2d`` gradients.
        deterministic: When ``True``, make the backward pass bitwise reproducible: the sums of
            the gradients do not depend on the order in which the threads add to them. Supported
            by the Pallas backend for ``tile_size=16`` and at most 8 channels, and by the pure
            JAX backend on CPU; other configurations raise ``NotImplementedError``.
        _pair_count: Internal. Optional ``(1,)`` number of valid entries of a padded
            ``flatten_ids``, as returned by ``intersect_tiles(..., _return_pair_count=True)``; the
            Pallas and CuTe backends read no entries past it, and the pure JAX backend ignores
            it.
        _has_alpha_grad: Internal. When ``False``, the Pallas and CuTe backward passes treat
            the cotangent of ``render_alphas`` as zero; the pure JAX backend ignores it.
        _compact_vis: Internal. Optional ``(vis_ids, vis_count)`` pair returned by
            ``intersect_tiles(..., _return_compact_vis=True)`` on the Pallas backend when
            ``flatten_ids`` stores ascending compact visible indices.
        _radii: Internal. Optional projected radii used on the Pallas and CuTe backends to skip
            culled entries during uncompacted AoS attribute packing.
        _vis_words: Internal. Optional visibility words of ``_radii`` (one bit per entry, as
            returned by the Pallas projection with a tile-count spec); the Pallas backward zero
            fill reads them instead of ``_radii``.
        _skip_invisible_zero: Internal. When ``True``, skip zero-initializing wide backward
            gradient buffers on 32-row warps where all entries have ``radii <= 0`` (only safe when
            every downstream consumer masks those buffers on ``radii > 0``).
        _mask_sh_grad: Internal. Apply the deferred SH clamp derivative in the Pallas RGB
            backward pass, before the color gradient atomics.
        _pack_sh3: Internal. In compact Pallas training, evaluate RGB from SH0 in ``colors``
            and the flattened (means, view matrix, SHN, active degree) during AoS packing.
        _rows: Internal. Rows of :func:`project_rows_pallas`, which the Pallas backend reads
            instead of the first four arguments. These then only take the gradients.
        _grad_rows: Internal, Pallas only. Zeros for each Gaussian, which take the gradients of the
            first four arguments together, as ``GaussianGradients.rows``.
        _min_transmittance: Internal. Transmittance at which 3DGS compositing stops instead of
            ``1e-4`` (all backends; on Pallas, applies to ``tile_size=16`` with at most 8
            channels).

    Returns:
        ``(render_colors, render_alphas)`` of shapes ``(..., C, image_height, image_width, D)``
        and ``(..., C, image_height, image_width, 1)``.
    """
    means2d = jnp.asarray(means2d)
    conics = jnp.asarray(conics)
    colors = jnp.asarray(colors)
    opacities = jnp.asarray(opacities)
    cdim = int(colors.shape[-1])
    if use_pallas(colors.dtype) and tile_size <= 16 and cdim <= 64:
        from ..pallas.rasterize import rasterize_3dgs_pallas

        return rasterize_3dgs_pallas(
            means2d,
            conics,
            colors,
            opacities,
            image_width,
            image_height,
            tile_size,
            isect_offsets,
            flatten_ids,
            backgrounds=backgrounds,
            masks=masks,
            absgrad=absgrad,
            absgrad_carrier=absgrad_carrier,
            pair_count=_pair_count,
            has_alpha_grad=_has_alpha_grad,
            deterministic=deterministic,
            compact_vis=_compact_vis,
            radii=_radii,
            vis_words=_vis_words,
            skip_invisible_zero=_skip_invisible_zero,
            mask_sh_grad=_mask_sh_grad,
            sh3=_pack_sh3,
            rows=_rows,
            grad_rows=_grad_rows,
            min_transmittance=_min_transmittance,
        )
    if deterministic:
        require_deterministic_fallback("rasterize_3dgs")
    if use_cute(colors.dtype) and tile_size <= 16 and cdim <= 64:
        from ..cute.rasterize import rasterize_3dgs_cute

        return rasterize_3dgs_cute(
            means2d,
            conics,
            colors,
            opacities,
            image_width,
            image_height,
            tile_size,
            isect_offsets,
            flatten_ids,
            backgrounds=backgrounds,
            masks=masks,
            absgrad=absgrad,
            absgrad_carrier=absgrad_carrier,
            pair_count=_pair_count,
            has_alpha_grad=_has_alpha_grad,
            compact_vis=_compact_vis,
            radii=_radii,
            vis_words=_vis_words,
            skip_invisible_zero=_skip_invisible_zero,
            mask_sh_grad=_mask_sh_grad,
            sh3=_pack_sh3,
            min_transmittance=_min_transmittance,
        )
    if _pack_sh3 is not None:
        raise ValueError("_pack_sh3 is only supported on the CuTe or Pallas backend")
    if _mask_sh_grad:
        raise ValueError("_mask_sh_grad is only supported on the Pallas and CuTe backends")
    return _rasterize_to_pixels(
        means2d,
        conics,
        colors,
        opacities,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds=backgrounds,
        masks=masks,
        absgrad=absgrad,
        absgrad_carrier=absgrad_carrier,
        min_transmittance=_min_transmittance,
    )


def _broadcast_cameras(cameras: Cameras, prefix: tuple[int, ...]) -> Cameras:
    """``cameras`` with one pose and one set of intrinsics for each image of ``prefix``."""
    end = cameras.viewmats_end
    return cameras.replace(
        viewmats=jnp.broadcast_to(cameras.viewmats, (*prefix, 4, 4)),
        Ks=jnp.broadcast_to(cameras.Ks, (*prefix, 3, 3)),
        viewmats_end=None if end is None else jnp.broadcast_to(end, (*prefix, 4, 4)),
    )


def _pinhole_rays(cameras: Cameras) -> Array:
    """``(..., C, 16)`` ray parameters: origin, rotation, inverse focal lengths and center."""
    prefix = cameras.viewmats.shape[:-2]
    vm_f = cameras.viewmats.astype(jnp.float32)
    k_f = cameras.Ks.astype(jnp.float32)
    R_wc = jnp.swapaxes(vm_f[..., :3, :3], -1, -2)
    t_cw = vm_f[..., :3, 3]
    o_w = -jnp.einsum("...ij,...j->...i", R_wc, t_cw)
    return jnp.concatenate(
        [
            o_w,
            R_wc.reshape(*prefix, 9),
            (1.0 / k_f[..., 0, 0])[..., None],
            (1.0 / k_f[..., 1, 1])[..., None],
            k_f[..., 0, 2][..., None],
            k_f[..., 1, 2][..., None],
        ],
        axis=-1,
    )


def rasterize_3dgut(
    means: Array,
    quats: Array,
    scales: Array,
    colors: Array,
    opacities: Array,
    cameras: Cameras,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    *,
    use_hit_distance: bool = False,
    return_normals: bool = False,
    return_last_ids: bool = False,
    return_sample_counts: bool = False,
    _pair_count: Array | None = None,
    _compute_cam_grad: bool = True,
) -> tuple[Array, Array, Array | None, Array | None, Array | None]:
    """Rasterize 3D Gaussians by evaluating them along per-pixel rays (3DGUT Eval3D).

    Unlike :func:`rasterize_3dgs`, which evaluates projected 2D Gaussians, this function
    generates a world-space ray for every pixel from the camera model, or takes it from
    ``cameras.rays``, and evaluates each Gaussian at the point of maximum density along that
    ray; Gaussians whose point of maximum density lies behind the ray origin are skipped. The
    compositing rules are those of :func:`rasterize_3dgs`. Non-array arguments are static.

    Args:
        means: World-space means, ``(..., N, 3)``.
        quats: Rotations as ``(w, x, y, z)`` quaternions, ``(..., N, 4)``.
        scales: Per-axis scales, ``(..., N, 3)``.
        colors: Colors or features with ``D`` channels, ``(..., C, N, D)``.
        opacities: Opacities, ``(..., C, N)``.
        cameras: Cameras of any model.
        tile_size: Tile edge length in pixels; not used for a LiDAR, whose tiles follow
            ``cameras.lidar.tiling``.
        isect_offsets: Per-tile start offsets from :func:`encode_tile_offsets`,
            ``(..., C, tile_height, tile_width)``.
        flatten_ids: Sorted intersections into the flattened ``(..., C, N)`` arrays,
            ``(n_isects,)``.
        backgrounds: Optional background colors, ``(..., C, D)``, weighted by the final
            transmittance; ``None`` means zero.
        masks: Optional boolean tile mask, ``(..., C, tile_height, tile_width)``; pixels of
            masked-out tiles receive only the background.
        use_hit_distance: When ``True``, the last channel of ``colors`` is replaced by the
            distance from the ray origin to each Gaussian's point of maximum density.
        return_normals: When ``True``, also render normals. The normal of a Gaussian is its
            third principal axis, turned towards the ray origin.
        return_last_ids: When ``True``, also return the index of the last Gaussian composited
            into each pixel, ``-1`` where there is none.
        return_sample_counts: When ``True``, also return the number of Gaussians composited
            into each pixel.
        _pair_count: Internal; see :func:`rasterize_3dgs`.
        _compute_cam_grad: Internal. When ``False``, skip the gradients of the cameras.

    Returns:
        ``(colors, alphas, last_ids, sample_counts, normals)`` of shapes ``(..., C, H, W, D)``,
        ``(..., C, H, W, 1)``, ``(..., C, H, W)``, ``(..., C, H, W)`` and ``(..., C, H, W, 3)``.
        The last three are ``None`` unless requested.
    """
    means = jnp.asarray(means)
    quats = jnp.asarray(quats)
    scales = jnp.asarray(scales)
    colors = jnp.asarray(colors)
    opacities = jnp.asarray(opacities)
    cameras = _broadcast_cameras(
        jax.tree.map(jnp.asarray, cameras),
        (*means.shape[:-2], int(isect_offsets.shape[-3])),
    )
    options: dict[str, Any] = {
        "backgrounds": backgrounds,
        "masks": masks,
        "use_hit_distance": use_hit_distance,
        "return_normals": return_normals,
        "return_sample_counts": return_sample_counts,
        "return_last_ids": return_last_ids,
    }
    lidar = cameras.lidar
    on_gpu = (
        int(colors.shape[-1]) <= 64
        and int(means.shape[-2]) > 0
        and (lidar is not None or tile_size <= 16)
    )
    pallas = on_gpu and use_pallas(colors.dtype)
    if not pallas and not (on_gpu and use_cute(colors.dtype)):
        if not _compute_cam_grad:
            cameras = cameras.replace(
                viewmats=jax.lax.stop_gradient(cameras.viewmats),
                Ks=jax.lax.stop_gradient(cameras.Ks),
                viewmats_end=jax.lax.stop_gradient(cameras.viewmats_end),
            )
        return _rasterize_to_pixels_eval3d_extra(
            means,
            quats,
            scales,
            colors,
            opacities,
            cameras,
            tile_size,
            isect_offsets,
            flatten_ids,
            **options,
        )

    options.update(
        pair_count=_pair_count,
        compute_ray_grad=bool(_compute_cam_grad or cameras.rays is not None),
    )
    if lidar is not None:
        if pallas:
            from ..pallas.lidar import rasterize_eval3d_lidar_pallas as _lidar_gpu_fn
        else:
            from ..cute.lidar import rasterize_eval3d_lidar_cute as _lidar_gpu_fn

        return _lidar_gpu_fn(
            means,
            quats,
            scales,
            colors,
            opacities,
            *_eval3d_rays(cameras),
            lidar,
            cameras.width,
            cameras.height,
            isect_offsets,
            flatten_ids,
            **options,
        )

    if pallas:
        from ..pallas.rasterize_eval3d import rasterize_eval3d_pallas as _eval3d_gpu_fn
    else:
        from ..cute.rasterize_eval3d import rasterize_eval3d_cute as _eval3d_gpu_fn

    # The kernels compute the rays of a pinhole themselves.
    rays: tuple[Any, Any, Any] = (None, None, None)
    if cameras.is_plain_pinhole and cameras.rays is None:
        options["pinhole_cam"] = _pinhole_rays(cameras)
    else:
        rays = _eval3d_rays(cameras)
    return _eval3d_gpu_fn(
        means,
        quats,
        scales,
        colors,
        opacities,
        *rays,
        cameras.width,
        cameras.height,
        tile_size,
        isect_offsets,
        flatten_ids,
        **options,
    )


def rasterize_2dgs(
    means2d: Array,
    ray_transforms: Array,
    colors: Array,
    opacities: Array,
    normals: Array,
    densify: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    absgrad: bool = False,
    distloss: bool = False,
    *,
    _pair_count: Array | None = None,
    _compact_vis: tuple[Array, Array] | None = None,
    _radii: Array | None = None,
    _skip_invisible_zero: bool = False,
    _skip_aux_outputs: bool = False,
    _skip_median: bool = False,
    _depth_feature: Array | None = None,
    _vis_words: Array | None = None,
    _mask_sh_grad: bool = False,
    _pack_sh3: tuple[Array, Array, Array, Array] | None = None,
    _rows: Array | None = None,
    _grad_rows: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Rasterize 2D Gaussian surfels (2DGS) into images by tile-based alpha compositing.

    Each surfel is evaluated through ``ray_transforms`` at the intersection of the pixel ray
    with its plane; the larger of this response and that of a screen-space filter around
    ``means2d`` is used. Compositing follows :func:`rasterize_3dgs`. Besides colors and
    alphas, the function renders normals, the depth distortion term and the median depth; the
    latter two take depth from the last channel of ``colors``. Integer and boolean arguments
    are static.

    Args:
        means2d: Projected centers in pixels, ``(..., C, N, 2)``.
        ray_transforms: Ray-to-splat transforms from :func:`project_2dgs`,
            ``(..., C, N, 3, 3)``.
        colors: Colors or features with ``D`` channels, ``(..., C, N, D)``.
        opacities: Opacities, ``(..., C, N)``.
        normals: Camera-space normals, ``(..., C, N, 3)``.
        densify: Array with the shape of ``means2d`` whose values are not read; its gradient
            receives, for each surfel, the accumulated screen-space positional gradient used
            for densification.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Tile edge length in pixels.
        isect_offsets: Per-tile start offsets from :func:`encode_tile_offsets`,
            ``(..., C, tile_height, tile_width)``; their leading dimensions set the batch
            shape of the outputs.
        flatten_ids: Sorted intersections into the flattened surfel arrays, ``(n_isects,)``.
        backgrounds: Optional background colors, ``(..., C, D)``, weighted by the final
            transmittance; ``None`` means zero.
        masks: Optional boolean tile mask, ``(..., C, tile_height, tile_width)``; pixels of
            masked-out tiles receive only the background.
        absgrad: When ``True``, the gradient of ``densify`` accumulates absolute per-pixel
            values.
        distloss: When ``True``, compute the depth distortion term into ``render_distort``;
            otherwise that output is zero.
        _pair_count: Internal; see :func:`rasterize_3dgs`.
        _compact_vis: Internal; see :func:`rasterize_3dgs`.
        _radii: Internal; see :func:`rasterize_3dgs`.
        _skip_invisible_zero: Internal; see :func:`rasterize_3dgs`.
        _skip_aux_outputs: Internal. When ``True`` on the fused Pallas path, omit accumulating
            rendered normal and median-depth outputs (and normal Split-K checkpoints) to reduce
            forward register pressure when only color/alpha are consumed.
        _skip_median: Internal. When ``True`` on the fused Pallas path, permit sparse Split-K
            forward merging when normals/distortion are computed without exact median depth.
        _depth_feature: Internal. Per-Gaussian values rendered as one more channel after
            ``colors`` (same result as concatenating them); the Pallas backend avoids building
            the concatenated array on its compact path.
        _vis_words: Internal. Optional visibility words of ``_radii`` (one bit per entry, as
            returned by the projection with ``_vis_words``); the Pallas backward zero fill
            reads them instead of the radii.
        _rows: Internal. Rows of :func:`project_rows_2dgs_pallas`, which the Pallas backend reads
            instead of the first five arguments and ``_depth_feature``. These then only take the
            gradients.
        _grad_rows: Internal, Pallas only. Zeros for each surfel, which take the gradients of all
            other arguments but the colors and opacities as ``SurfelGradients.rows``.

    Returns:
        ``(render_colors, render_alphas, render_normals, render_distort, render_median)`` with
        shapes ``(..., C, H, W, D)``, ``(..., C, H, W, 1)``, ``(..., C, H, W, 3)``,
        ``(..., C, H, W, 1)`` and ``(..., C, H, W, 1)``, where ``H`` is ``image_height`` and
        ``W`` is ``image_width``. ``render_median`` carries no gradient.
    """
    means2d = jnp.asarray(means2d)
    ray_transforms = jnp.asarray(ray_transforms)
    colors = jnp.asarray(colors)
    opacities = jnp.asarray(opacities)
    normals = jnp.asarray(normals)
    densify = jnp.asarray(densify)
    cdim = int(colors.shape[-1]) + (0 if _depth_feature is None else 1)
    if use_pallas(colors.dtype) and tile_size <= 16 and cdim <= 64:
        from ..pallas.rasterize_2dgs import rasterize_2dgs_pallas

        return rasterize_2dgs_pallas(
            means2d,
            ray_transforms,
            colors,
            opacities,
            normals,
            densify,
            image_width,
            image_height,
            tile_size,
            isect_offsets,
            flatten_ids,
            backgrounds=backgrounds,
            masks=masks,
            absgrad=absgrad,
            distloss=distloss,
            pair_count=_pair_count,
            compact_vis=_compact_vis,
            radii=_radii,
            skip_invisible_zero=_skip_invisible_zero,
            skip_aux_outputs=_skip_aux_outputs,
            skip_median=_skip_median,
            depth_feature=_depth_feature,
            vis_words=_vis_words,
            mask_sh_grad=_mask_sh_grad,
            sh3=_pack_sh3,
            rows=_rows,
            grad_rows=_grad_rows,
        )
    if _pack_sh3 is not None:
        raise ValueError("_pack_sh3 for 2DGS is only supported on the Pallas backend")
    if _mask_sh_grad:
        raise ValueError("_mask_sh_grad for 2DGS is only supported on the Pallas backend")
    if use_cute(colors.dtype) and tile_size <= 16 and cdim <= 64:
        from ..cute.rasterize_2dgs import rasterize_2dgs_cute

        return rasterize_2dgs_cute(
            means2d,
            ray_transforms,
            colors,
            opacities,
            normals,
            densify,
            image_width,
            image_height,
            tile_size,
            isect_offsets,
            flatten_ids,
            backgrounds=backgrounds,
            masks=masks,
            absgrad=absgrad,
            distloss=distloss,
            pair_count=_pair_count,
            compact_vis=_compact_vis,
            radii=_radii,
            skip_invisible_zero=_skip_invisible_zero,
            skip_aux_outputs=_skip_aux_outputs,
            skip_median=_skip_median,
            depth_feature=_depth_feature,
            vis_words=_vis_words,
        )
    if _depth_feature is not None:
        colors = jnp.concatenate(
            [colors, jnp.asarray(_depth_feature)[..., None].astype(colors.dtype)], axis=-1
        )
    return _rasterize_to_pixels_2dgs(
        means2d,
        ray_transforms,
        colors,
        opacities,
        normals,
        densify,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds=backgrounds,
        masks=masks,
        absgrad=absgrad,
        distloss=distloss,
    )
