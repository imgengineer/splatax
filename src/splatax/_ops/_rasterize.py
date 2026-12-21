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

from .._cameras import (
    CameraModel,
    ExternalDistortionModelParameters,
    FThetaCameraDistortionParameters,
    RollingShutterType,
    UnscentedTransformParameters,
)
from .._impl import (
    _eval3d_rays,
    _rasterize_to_pixels,
    _rasterize_to_pixels_2dgs,
    _rasterize_to_pixels_eval3d_extra,
    _rasterize_to_pixels_sparse,
)
from .._lidar import RowOffsetStructuredSpinningLidarModelParametersExt
from ._backend import _require_deterministic_fallback, _use_cute, _use_pallas


def rasterize_to_pixels(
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
    packed: bool = False,
    absgrad: bool = False,
    *,
    absgrad_carrier: Array | None = None,
    deterministic: bool = False,
    _pair_count: Array | None = None,
    _has_alpha_grad: bool = True,
    _det_perm: Any = None,
    _compact_vis: tuple[Array, Array] | None = None,
    _radii: Array | None = None,
    _vis_words: Array | None = None,
    _skip_invisible_zero: bool = False,
    _mask_sh_grad: bool = False,
    _pack_sh3: tuple[Array, Array, Array, Array] | None = None,
) -> tuple[Array, Array]:
    """Rasterize projected 3D Gaussians into images by tile-based alpha compositing.

    Each pixel composites, front to back, the Gaussians that intersect its tile, with
    ``alpha = min(0.99, opacity * exp(-sigma))`` and ``sigma`` half the conic quadratic form at
    the pixel center. Contributions with ``alpha < 1/255`` are skipped, and compositing stops
    before a contribution would bring the transmittance to ``1e-4`` or below. Integer and
    boolean arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``, or ``(nnz, 2)`` for packed
            inputs.
        conics: Upper triangles ``(xx, xy, yy)`` of the inverse 2D covariances,
            ``(..., C, N, 3)`` or ``(nnz, 3)``.
        colors: Colors or features with ``D`` channels, ``(..., C, N, D)`` or ``(nnz, D)``.
        opacities: Opacities, ``(..., C, N)`` or ``(nnz,)``.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Tile edge length in pixels.
        isect_offsets: Per-tile start offsets from :func:`isect_offset_encode`,
            ``(..., C, tile_height, tile_width)``; their leading dimensions set the batch
            shape of the outputs.
        flatten_ids: Sorted intersections from :func:`isect_tiles`, ``(n_isects,)``; they
            index the flattened Gaussian arrays, and negative entries mark padding.
        backgrounds: Optional background colors, ``(..., C, D)``, weighted by the final
            transmittance; ``None`` means zero.
        masks: Optional boolean tile mask, ``(..., C, tile_height, tile_width)``; pixels of
            masked-out tiles receive only the background and zero alpha.
        packed: Accepted for API compatibility; it has no effect, since ``flatten_ids`` index
            the flattened inputs of either layout.
        absgrad: When ``True`` and ``absgrad_carrier`` is given, the backward pass also
            accumulates absolute ``means2d`` gradients; without a carrier it has no effect.
        absgrad_carrier: Optional array with the shape of ``means2d`` whose values are not
            read. With ``absgrad=True``, its gradient receives, for each Gaussian, the sum
            over pixels of the component-wise absolute values of the ``means2d`` gradients.
        deterministic: When ``True``, make the backward pass bitwise reproducible by summing
            the per-tile gradients of each Gaussian in a fixed order. Supported by the Pallas
            backend for ``tile_size=16`` and at most 8 channels, and by the pure JAX backend on
            CPU; other configurations raise ``NotImplementedError``.
        _pair_count: Internal. Optional ``(1,)`` number of valid entries of a padded
            ``flatten_ids``, as returned by ``isect_tiles(..., _return_pair_count=True)``; the
            Pallas and CuTe backends read no entries past it, and the pure JAX backend ignores
            it.
        _has_alpha_grad: Internal. When ``False``, the Pallas and CuTe backward passes treat
            the cotangent of ``render_alphas`` as zero; the pure JAX backend ignores it.
        _det_perm: Internal. Row layout returned by ``isect_tiles(..., _return_det_perm=True)``
            for these ``flatten_ids``; with ``deterministic=True``, the Pallas backend uses it
            instead of rebuilding it, and the other backends ignore it.
        _compact_vis: Internal. Optional ``(vis_ids, vis_count)`` pair returned by
            ``isect_tiles(..., _return_compact_vis=True)`` on the Pallas backend when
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

    Returns:
        ``(render_colors, render_alphas)`` of shapes ``(..., C, image_height, image_width, D)``
        and ``(..., C, image_height, image_width, 1)``.
    """
    means2d = jnp.asarray(means2d)
    conics = jnp.asarray(conics)
    colors = jnp.asarray(colors)
    opacities = jnp.asarray(opacities)
    cdim = int(colors.shape[-1])
    if _use_pallas(colors.dtype) and tile_size <= 16 and cdim <= 64:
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
            det_perm=_det_perm,
            compact_vis=_compact_vis,
            radii=_radii,
            vis_words=_vis_words,
            skip_invisible_zero=_skip_invisible_zero,
            mask_sh_grad=_mask_sh_grad,
            sh3=_pack_sh3,
        )
    if deterministic:
        _require_deterministic_fallback("rasterize_to_pixels")
    if _use_cute(colors.dtype) and tile_size <= 16 and cdim <= 64:
        from ..kernels.rasterize import rasterize_3dgs_cute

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
        packed=packed,
        absgrad=absgrad,
        absgrad_carrier=absgrad_carrier,
    )


def rasterize_to_pixels_sparse(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    image_ids: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    packed: bool = False,
    absgrad: bool = False,
) -> tuple[Array, Array]:
    """Rasterize projected 3D Gaussians at a sparse set of pixels.

    Renders only the pixels described by the layout of :func:`build_sparse_tile_layout`, using
    the intersections of :func:`isect_tiles_sparse` and the compositing rules of
    :func:`rasterize_to_pixels`. The outputs follow the order of the ``pixels`` given to
    :func:`build_sparse_tile_layout`. Integer and boolean arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``, or ``(nnz, 2)`` for packed
            inputs.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)`` or
            ``(nnz, 3)``.
        colors: Colors or features with ``D`` channels, ``(..., C, N, D)`` or ``(nnz, D)``.
        opacities: Opacities, ``(..., C, N)`` or ``(nnz,)``.
        image_ids: Image index of each pixel, ``(P,)``; accepted for API compatibility and not
            read, since the image of each pixel is decoded from ``active_tiles``.
        active_tiles: Active tile ids from :func:`build_sparse_tile_layout`, ``(AT,)``.
        tile_offsets: Per-active-tile offsets from :func:`isect_tiles_sparse`, ``(AT + 1,)``.
        flatten_ids: Intersections from :func:`isect_tiles_sparse`, ``(n_isects,)``.
        tile_pixel_mask: Requested-pixel bitmask of each active tile, ``(AT, words)``.
        tile_pixel_cumsum: Inclusive prefix sum of the requested pixels per active tile,
            ``(AT,)``.
        pixel_map: Pixel permutation from :func:`build_sparse_tile_layout`, ``(P,)``.
        image_width: Accepted for API compatibility; not read.
        image_height: Accepted for API compatibility; not read.
        tile_size: Tile edge length in pixels.
        tile_width: Number of tiles along the image width.
        tile_height: Number of tiles along the image height.
        backgrounds: Optional background colors weighted by the final transmittance. With
            ``packed=False`` and a camera dimension in ``means2d``, ``(..., C, D)``; otherwise a
            single ``(D,)`` color shared by all images or one per image, ``(n_images, D)``.
            ``None`` means zero.
        masks: Optional boolean tile mask. With ``packed=False`` and a camera dimension in
            ``means2d``, ``(..., C, tile_height, tile_width)``; otherwise a single
            ``(tile_height, tile_width)`` mask or one per image,
            ``(n_images, tile_height, tile_width)``. Pixels of masked-out tiles receive only the
            background.
        packed: Whether the Gaussian arrays use the packed layout; it selects how
            ``backgrounds`` and ``masks`` are interpreted.
        absgrad: Accepted for API compatibility; it has no effect.

    Returns:
        ``(render_colors, render_alphas)`` of shapes ``(P, D)`` and ``(P, 1)``.
    """
    means2d = jnp.asarray(means2d)
    conics = jnp.asarray(conics)
    colors = jnp.asarray(colors)
    opacities = jnp.asarray(opacities)
    cdim = int(colors.shape[-1])
    if _use_pallas(colors.dtype) and tile_size <= 16 and cdim <= 64:
        from ..pallas.sparse import rasterize_to_pixels_sparse_pallas

        return rasterize_to_pixels_sparse_pallas(
            means2d,
            conics,
            colors,
            opacities,
            image_ids,
            active_tiles,
            tile_offsets,
            flatten_ids,
            tile_pixel_mask,
            tile_pixel_cumsum,
            pixel_map,
            image_width,
            image_height,
            tile_size,
            tile_width,
            tile_height,
            backgrounds=backgrounds,
            masks=masks,
            packed=packed,
            absgrad=absgrad,
        )
    if _use_cute(colors.dtype) and tile_size <= 16 and cdim <= 64:
        from ..kernels.sparse import rasterize_to_pixels_sparse_cute

        return rasterize_to_pixels_sparse_cute(
            means2d,
            conics,
            colors,
            opacities,
            image_ids,
            active_tiles,
            tile_offsets,
            flatten_ids,
            tile_pixel_mask,
            tile_pixel_cumsum,
            pixel_map,
            image_width,
            image_height,
            tile_size,
            tile_width,
            tile_height,
            backgrounds=backgrounds,
            masks=masks,
            packed=packed,
            absgrad=absgrad,
        )
    return _rasterize_to_pixels_sparse(
        means2d,
        conics,
        colors,
        opacities,
        image_ids,
        active_tiles,
        tile_offsets,
        flatten_ids,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        image_width,
        image_height,
        tile_size,
        tile_width,
        tile_height,
        backgrounds=backgrounds,
        masks=masks,
        packed=packed,
        absgrad=absgrad,
    )


def rasterize_to_pixels_eval3d_extra(
    means: Array,
    quats: Array,
    scales: Array,
    colors: Array,
    opacities: Array,
    viewmats: Array,
    Ks: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    camera_model: CameraModel = "pinhole",
    ut_params: UnscentedTransformParameters | None = None,
    rays: Array | None = None,
    radial_coeffs: Array | None = None,
    tangential_coeffs: Array | None = None,
    thin_prism_coeffs: Array | None = None,
    ftheta_coeffs: FThetaCameraDistortionParameters | None = None,
    lidar_coeffs: RowOffsetStructuredSpinningLidarModelParametersExt | None = None,
    external_distortion_coeffs: ExternalDistortionModelParameters | None = None,
    rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
    viewmats_rs: Array | None = None,
    return_sample_counts: bool = False,
    use_hit_distance: bool = False,
    return_normals: bool = False,
    renderer_config=None,
    return_last_ids: bool = True,
    unsafe_masked_tile_outputs: bool = False,
    *,
    _pair_count: Array | None = None,
    _compute_cam_grad: bool = True,
):
    means = jnp.asarray(means)
    quats = jnp.asarray(quats)
    scales = jnp.asarray(scales)
    colors = jnp.asarray(colors)
    opacities = jnp.asarray(opacities)
    viewmats = jnp.asarray(viewmats)
    Ks = jnp.asarray(Ks)
    cdim = int(colors.shape[-1])
    use_pallas_lidar = (
        _use_pallas(colors.dtype)
        and camera_model == "lidar"
        and lidar_coeffs is not None
        and cdim <= 64
        and int(means.shape[-2]) > 0
    )
    use_cute_lidar = (
        not use_pallas_lidar
        and _use_cute(colors.dtype)
        and camera_model == "lidar"
        and lidar_coeffs is not None
        and cdim <= 64
        and int(means.shape[-2]) > 0
    )
    if use_pallas_lidar or use_cute_lidar:
        if use_pallas_lidar:
            from ..pallas.lidar import rasterize_eval3d_lidar_pallas as _lidar_gpu_fn
        else:
            from ..kernels.lidar import rasterize_eval3d_lidar_cute as _lidar_gpu_fn

        cam_prefix = (*means.shape[:-2], int(isect_offsets.shape[-3]))
        vm_b = jnp.broadcast_to(viewmats, (*cam_prefix, 4, 4))
        k_b = jnp.broadcast_to(Ks, (*cam_prefix, 3, 3))
        vm_rs_b = (
            None if viewmats_rs is None else jnp.broadcast_to(viewmats_rs, (*cam_prefix, 4, 4))
        )
        ray_o, ray_d, ray_valid = _eval3d_rays(
            vm_b,
            k_b,
            image_width,
            image_height,
            camera_model,
            rays,
            radial_coeffs,
            tangential_coeffs,
            thin_prism_coeffs,
            ftheta_coeffs,
            lidar_coeffs,
            external_distortion_coeffs,
            rolling_shutter,
            vm_rs_b,
        )
        assert lidar_coeffs is not None
        return _lidar_gpu_fn(
            means,
            quats,
            scales,
            colors,
            opacities,
            ray_o,
            ray_d,
            ray_valid,
            lidar_coeffs,
            image_width,
            image_height,
            isect_offsets,
            flatten_ids,
            backgrounds=backgrounds,
            masks=masks,
            use_hit_distance=use_hit_distance,
            return_normals=return_normals,
            return_sample_counts=return_sample_counts,
            return_last_ids=return_last_ids,
            pair_count=_pair_count,
            compute_ray_grad=(_compute_cam_grad or rays is not None),
        )
    use_pallas_eval3d = (
        _use_pallas(colors.dtype)
        and tile_size <= 16
        and cdim <= 64
        and camera_model != "lidar"
        and lidar_coeffs is None
        and int(means.shape[-2]) > 0
    )
    use_cute_eval3d = (
        not use_pallas_eval3d
        and _use_cute(colors.dtype)
        and tile_size <= 16
        and cdim <= 64
        and camera_model != "lidar"
        and lidar_coeffs is None
        and int(means.shape[-2]) > 0
    )
    if use_pallas_eval3d or use_cute_eval3d:
        if use_pallas_eval3d:
            from ..pallas.rasterize_eval3d import rasterize_eval3d_pallas as _eval3d_gpu_fn
        else:
            from ..kernels.rasterize_eval3d import rasterize_eval3d_cute as _eval3d_gpu_fn

        use_pinhole_inline = (
            camera_model == "pinhole"
            and rays is None
            and radial_coeffs is None
            and tangential_coeffs is None
            and thin_prism_coeffs is None
            and ftheta_coeffs is None
            and external_distortion_coeffs is None
            and RollingShutterType(rolling_shutter) == RollingShutterType.GLOBAL
            and viewmats_rs is None
        )
        if use_pinhole_inline:
            cam_prefix = (*means.shape[:-2], int(isect_offsets.shape[-3]))
            vm_f = jnp.broadcast_to(viewmats.astype(jnp.float32), (*cam_prefix, 4, 4))
            k_f = jnp.broadcast_to(Ks.astype(jnp.float32), (*cam_prefix, 3, 3))
            R_wc = jnp.swapaxes(vm_f[..., :3, :3], -1, -2)
            t_cw = vm_f[..., :3, 3]
            o_w = -jnp.einsum("...ij,...j->...i", R_wc, t_cw)
            pinhole_cam = jnp.concatenate(
                [
                    o_w,
                    R_wc.reshape(*cam_prefix, 9),
                    (1.0 / k_f[..., 0, 0])[..., None],
                    (1.0 / k_f[..., 1, 1])[..., None],
                    k_f[..., 0, 2][..., None],
                    k_f[..., 1, 2][..., None],
                ],
                axis=-1,
            )
            return _eval3d_gpu_fn(
                means,
                quats,
                scales,
                colors,
                opacities,
                None,
                None,
                None,
                image_width,
                image_height,
                tile_size,
                isect_offsets,
                flatten_ids,
                backgrounds=backgrounds,
                masks=masks,
                use_hit_distance=use_hit_distance,
                return_normals=return_normals,
                return_sample_counts=return_sample_counts,
                return_last_ids=return_last_ids,
                pinhole_cam=pinhole_cam,
                pair_count=_pair_count,
                compute_ray_grad=bool(_compute_cam_grad),
            )

        cam_prefix = (*means.shape[:-2], int(isect_offsets.shape[-3]))
        vm_b = jnp.broadcast_to(viewmats, (*cam_prefix, 4, 4))
        k_b = jnp.broadcast_to(Ks, (*cam_prefix, 3, 3))
        vm_rs_b = (
            None if viewmats_rs is None else jnp.broadcast_to(viewmats_rs, (*cam_prefix, 4, 4))
        )
        ray_o, ray_d, ray_valid = _eval3d_rays(
            vm_b,
            k_b,
            image_width,
            image_height,
            camera_model,
            rays,
            radial_coeffs,
            tangential_coeffs,
            thin_prism_coeffs,
            ftheta_coeffs,
            lidar_coeffs,
            external_distortion_coeffs,
            rolling_shutter,
            vm_rs_b,
        )
        return _eval3d_gpu_fn(
            means,
            quats,
            scales,
            colors,
            opacities,
            ray_o,
            ray_d,
            ray_valid,
            image_width,
            image_height,
            tile_size,
            isect_offsets,
            flatten_ids,
            backgrounds=backgrounds,
            masks=masks,
            use_hit_distance=use_hit_distance,
            return_normals=return_normals,
            return_sample_counts=return_sample_counts,
            return_last_ids=return_last_ids,
            pair_count=_pair_count,
            compute_ray_grad=bool(_compute_cam_grad or rays is not None),
        )
    cam_prefix = (*means.shape[:-2], int(isect_offsets.shape[-3]))
    vm_b = jnp.broadcast_to(viewmats, (*cam_prefix, 4, 4))
    k_b = jnp.broadcast_to(Ks, (*cam_prefix, 3, 3))
    vm_rs_b = None if viewmats_rs is None else jnp.broadcast_to(viewmats_rs, (*cam_prefix, 4, 4))
    vm_fb = vm_b if _compute_cam_grad else jax.lax.stop_gradient(vm_b)
    k_fb = k_b if _compute_cam_grad else jax.lax.stop_gradient(k_b)
    vm_rs_fb = vm_rs_b if (vm_rs_b is None or _compute_cam_grad) else jax.lax.stop_gradient(vm_rs_b)
    return _rasterize_to_pixels_eval3d_extra(
        means,
        quats,
        scales,
        colors,
        opacities,
        vm_fb,
        k_fb,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds=backgrounds,
        masks=masks,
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
        viewmats_rs=vm_rs_fb,
        return_sample_counts=return_sample_counts,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        renderer_config=renderer_config,
        return_last_ids=return_last_ids,
        unsafe_masked_tile_outputs=unsafe_masked_tile_outputs,
    )


def rasterize_to_pixels_eval3d(
    means: Array,
    quats: Array,
    scales: Array,
    colors: Array,
    opacities: Array,
    viewmats: Array,
    Ks: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    camera_model: CameraModel = "pinhole",
    ut_params: UnscentedTransformParameters | None = None,
    rays: Array | None = None,
    radial_coeffs: Array | None = None,
    tangential_coeffs: Array | None = None,
    thin_prism_coeffs: Array | None = None,
    ftheta_coeffs: FThetaCameraDistortionParameters | None = None,
    lidar_coeffs: RowOffsetStructuredSpinningLidarModelParametersExt | None = None,
    external_distortion_coeffs: ExternalDistortionModelParameters | None = None,
    rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
    viewmats_rs: Array | None = None,
    use_hit_distance: bool = False,
    return_normals: bool = False,
    renderer_config=None,
) -> tuple[Array, Array]:
    """Rasterize 3D Gaussians by evaluating them along per-pixel rays (3DGUT Eval3D).

    Unlike :func:`rasterize_to_pixels`, which evaluates projected 2D Gaussians, this function
    generates a world-space ray for every pixel from the camera model, or takes it from
    ``rays``, and evaluates each Gaussian at the point of maximum density along that ray;
    Gaussians whose point of maximum density lies behind the ray origin are skipped. The
    compositing rules are those of :func:`rasterize_to_pixels`. Non-array arguments are static.

    Args:
        means: World-space means, ``(..., N, 3)``.
        quats: Rotations as ``(w, x, y, z)`` quaternions, ``(..., N, 4)``.
        scales: Per-axis scales, ``(..., N, 3)``.
        colors: Colors or features with ``D`` channels, ``(..., C, N, D)``.
        opacities: Opacities, ``(..., C, N)``.
        viewmats: World-to-camera matrices, ``(..., C, 4, 4)``; with a rolling shutter, the
            poses at the start of the exposure.
        Ks: Camera intrinsics, ``(..., C, 3, 3)``.
        image_width: Image width in pixels; for ``"lidar"``, the number of LiDAR columns.
        image_height: Image height in pixels; for ``"lidar"``, the number of LiDAR rows.
        tile_size: Tile edge length in pixels; not used for ``"lidar"``, whose tiles follow
            ``lidar_coeffs.tiling``.
        isect_offsets: Per-tile start offsets from :func:`isect_offset_encode`,
            ``(..., C, tile_height, tile_width)``.
        flatten_ids: Sorted intersections into the flattened ``(..., C, N)`` arrays,
            ``(n_isects,)``.
        backgrounds: Optional background colors, ``(..., C, D)``, weighted by the final
            transmittance; ``None`` means zero.
        masks: Optional boolean tile mask, ``(..., C, tile_height, tile_width)``; pixels of
            masked-out tiles receive only the background.
        camera_model: ``"pinhole"``, ``"ortho"``, ``"fisheye"``, ``"ftheta"`` or ``"lidar"``.
        ut_params: Accepted for API compatibility; it has no effect.
        rays: Optional world-space rays, ``(..., C, image_height, image_width, 6)``, holding
            the origin followed by the direction of each pixel's ray; when given, they replace
            the rays of the camera model, and the directions are normalized internally.
        radial_coeffs: Optional radial distortion coefficients, ``(..., C, 6)`` for
            ``"pinhole"`` or ``(..., C, 4)`` for ``"fisheye"``.
        tangential_coeffs: Optional tangential distortion coefficients for ``"pinhole"``,
            ``(..., C, 2)``.
        thin_prism_coeffs: Optional thin-prism distortion coefficients for ``"pinhole"``,
            ``(..., C, 4)``.
        ftheta_coeffs: F-theta distortion parameters, required for ``"ftheta"``.
        lidar_coeffs: Spinning LiDAR model, required for ``"lidar"``.
        external_distortion_coeffs: Optional external distortion model applied in addition to
            the camera model.
        rolling_shutter: Readout direction of a rolling shutter;
            ``RollingShutterType.GLOBAL`` uses ``viewmats`` only.
        viewmats_rs: World-to-camera matrices at the end of the exposure, ``(..., C, 4, 4)``,
            used with a rolling shutter.
        use_hit_distance: When ``True``, the last channel of ``colors`` is replaced by the
            distance from the ray origin to each Gaussian's point of maximum density.
        return_normals: Accepted for API compatibility; this function does not return
            normals.
        renderer_config: Accepted for API compatibility; it has no effect.

    Returns:
        ``(render_colors, render_alphas)`` of shapes ``(..., C, image_height, image_width, D)``
        and ``(..., C, image_height, image_width, 1)``.
    """
    rgb, alpha, _, _, _ = rasterize_to_pixels_eval3d_extra(
        means,
        quats,
        scales,
        colors,
        opacities,
        viewmats,
        Ks,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds=backgrounds,
        masks=masks,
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
        return_sample_counts=False,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        renderer_config=renderer_config,
        return_last_ids=False,
    )
    return rgb, alpha


def rasterize_to_pixels_2dgs(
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
    packed: bool = False,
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
) -> tuple[Array, Array, Array, Array, Array]:
    """Rasterize 2D Gaussian surfels (2DGS) into images by tile-based alpha compositing.

    Each surfel is evaluated through ``ray_transforms`` at the intersection of the pixel ray
    with its plane; the larger of this response and that of a screen-space filter around
    ``means2d`` is used. Compositing follows :func:`rasterize_to_pixels`. Besides colors and
    alphas, the function renders normals, the depth distortion term and the median depth; the
    latter two take depth from the last channel of ``colors``. Integer and boolean arguments
    are static.

    Args:
        means2d: Projected centers in pixels, ``(..., C, N, 2)``, or ``(nnz, 2)`` for packed
            inputs.
        ray_transforms: Ray-to-splat transforms from :func:`fully_fused_projection_2dgs`,
            ``(..., C, N, 3, 3)`` or ``(nnz, 3, 3)``.
        colors: Colors or features with ``D`` channels, ``(..., C, N, D)`` or ``(nnz, D)``.
        opacities: Opacities, ``(..., C, N)`` or ``(nnz,)``.
        normals: Camera-space normals, ``(..., C, N, 3)`` or ``(nnz, 3)``.
        densify: Array with the shape of ``means2d`` whose values are not read; its gradient
            receives, for each surfel, the accumulated screen-space positional gradient used
            for densification.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Tile edge length in pixels.
        isect_offsets: Per-tile start offsets from :func:`isect_offset_encode`,
            ``(..., C, tile_height, tile_width)``; their leading dimensions set the batch
            shape of the outputs.
        flatten_ids: Sorted intersections into the flattened surfel arrays, ``(n_isects,)``.
        backgrounds: Optional background colors, ``(..., C, D)``, weighted by the final
            transmittance; ``None`` means zero.
        masks: Optional boolean tile mask, ``(..., C, tile_height, tile_width)``; pixels of
            masked-out tiles receive only the background.
        packed: Accepted for API compatibility; it has no effect.
        absgrad: When ``True``, the gradient of ``densify`` accumulates absolute per-pixel
            values.
        distloss: When ``True``, compute the depth distortion term into ``render_distort``;
            otherwise that output is zero.
        _pair_count: Internal; see :func:`rasterize_to_pixels`.
        _compact_vis: Internal; see :func:`rasterize_to_pixels`.
        _radii: Internal; see :func:`rasterize_to_pixels`.
        _skip_invisible_zero: Internal; see :func:`rasterize_to_pixels`.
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
    if _use_pallas(colors.dtype) and tile_size <= 16 and cdim <= 64:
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
        )
    if _pack_sh3 is not None:
        raise ValueError("_pack_sh3 for 2DGS is only supported on the Pallas backend")
    if _mask_sh_grad:
        raise ValueError("_mask_sh_grad for 2DGS is only supported on the Pallas backend")
    if _use_cute(colors.dtype) and tile_size <= 16 and cdim <= 64:
        from ..kernels.rasterize_2dgs import rasterize_2dgs_cute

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
        packed=packed,
        absgrad=absgrad,
        distloss=distloss,
    )
