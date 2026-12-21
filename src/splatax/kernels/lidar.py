# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL GPU kernels for Spinning LiDAR tile intersection and Eval3D LiDAR rasterization."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import Array

from .._lidar import RowOffsetStructuredSpinningLidarModelParametersExt
from .._math import (
    _normalize_backgrounds,
    _normalize_tile_masks,
)
from ..pallas._vma import (
    vary_outputs,
    vma_bwd,
    vma_fwd,
)
from ._lidar_eval3d_kernels import (
    _eval3d_lidar_bwd_kernel as _eval3d_lidar_bwd_kernel,
    _eval3d_lidar_fwd_kernel as _eval3d_lidar_fwd_kernel,
    _init_lidar_fwd_kernel as _init_lidar_fwd_kernel,
    _launch_eval3d_lidar_bwd as _launch_eval3d_lidar_bwd,
    _launch_eval3d_lidar_fwd as _launch_eval3d_lidar_fwd,
    _zero_lidar_bwd_grads_kernel as _zero_lidar_bwd_grads_kernel,
)
from ._lidar_isect import (
    _TWO_PI as _TWO_PI,
    _get_lidar_count_call as _get_lidar_count_call,
    _get_lidar_emit_call as _get_lidar_emit_call,
    _launch_lidar_count as _launch_lidar_count,
    _launch_lidar_emit as _launch_lidar_emit,
    _lidar_isect_count_kernel as _lidar_isect_count_kernel,
    _lidar_isect_emit_kernel as _lidar_isect_emit_kernel,
    _pos_mod_f32 as _pos_mod_f32,
    _region_az_bins_cute as _region_az_bins_cute,
    isect_tiles_lidar_cute as isect_tiles_lidar_cute,
)


@functools.lru_cache(maxsize=128)
def _get_eval3d_lidar_fwd_call(
    n_images: int,
    n_cameras: int,
    n_gauss_per_batch: int,
    width: int,
    height: int,
    n_tiles_per_img: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    has_pair_count: bool,
):
    from cutlass.jax import cutlass_call

    n_pix = n_images * height * width
    return cutlass_call(
        _launch_eval3d_lidar_fwd,
        compile_key=_launch_eval3d_lidar_fwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((n_pix * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix * 3 if return_normals else 1,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.int32),
            jax.ShapeDtypeStruct((n_pix,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_images=n_images,
        n_cameras=n_cameras,
        n_gauss_per_batch=n_gauss_per_batch,
        width=width,
        height=height,
        n_tiles_per_img=n_tiles_per_img,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        has_pair_count=has_pair_count,
    )


@functools.lru_cache(maxsize=128)
def _get_eval3d_lidar_bwd_call(
    n_batches: int,
    n_images: int,
    n_cameras: int,
    n_gauss_per_batch: int,
    width: int,
    height: int,
    n_tiles_per_img: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    compute_ray_grad: bool,
):
    from cutlass.jax import cutlass_call

    bn = max(n_batches * n_gauss_per_batch, 1)
    in_c = max(n_images * n_gauss_per_batch, 1)
    n_pix = max(n_images * height * width, 1)
    return cutlass_call(
        _launch_eval3d_lidar_bwd,
        compile_key=_launch_eval3d_lidar_bwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((bn * 3,), jnp.float32),
            jax.ShapeDtypeStruct((bn * 4,), jnp.float32),
            jax.ShapeDtypeStruct((bn * 3,), jnp.float32),
            jax.ShapeDtypeStruct((in_c * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((in_c,), jnp.float32),
            jax.ShapeDtypeStruct((n_images * cdim if has_bg else 1,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix * 3 if compute_ray_grad else 1,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix * 3 if compute_ray_grad else 1,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_batches=n_batches,
        n_images=n_images,
        n_cameras=n_cameras,
        n_gauss_per_batch=n_gauss_per_batch,
        width=width,
        height=height,
        n_tiles_per_img=n_tiles_per_img,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        compute_ray_grad=compute_ray_grad,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29),
)
@vary_outputs
def _eval3d_lidar_cute_op(
    m_bn: Array,
    q_bn: Array,
    s_bn: Array,
    col_in: Array,
    opa_in: Array,
    bg: Array,
    ro_a: Array,
    rd_a: Array,
    rv_a: Array,
    tpack: Array,
    t2e: Array,
    off_a: Array,
    fid_a: Array,
    msk_a: Array,
    pc_a: Array,
    B: int,
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    n_tiles_per_img: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    has_pair_count: bool,
    compute_ray_grad: bool,
):
    del B, compute_ray_grad
    fwd = _get_eval3d_lidar_fwd_call(
        n_imgs,
        C,
        N,
        width,
        height,
        n_tiles_per_img,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        has_pair_count,
    )
    rgb, alpha, rnor, _, last_local, cnt = fwd(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        ro_a,
        rd_a,
        rv_a,
        tpack,
        t2e,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
    )
    return rgb, alpha, rnor, last_local, cnt


def _eval3d_lidar_cute_fwd(
    m_bn,
    q_bn,
    s_bn,
    col_in,
    opa_in,
    bg,
    ro_a,
    rd_a,
    rv_a,
    tpack,
    t2e,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    B,
    n_imgs,
    C,
    N,
    width,
    height,
    n_tiles_per_img,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    use_hit_distance,
    return_normals,
    has_pair_count,
    compute_ray_grad,
):
    del B, compute_ray_grad
    fwd = _get_eval3d_lidar_fwd_call(
        n_imgs,
        C,
        N,
        width,
        height,
        n_tiles_per_img,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        has_pair_count,
    )
    rgb, alpha, rnor, final_t, last_local, cnt = fwd(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        ro_a,
        rd_a,
        rv_a,
        tpack,
        t2e,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
    )
    return (rgb, alpha, rnor, last_local, cnt), (
        m_bn,
        q_bn,
        s_bn,
        col_in,
        opa_in,
        bg,
        ro_a,
        rd_a,
        rv_a,
        tpack,
        t2e,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
    )


def _eval3d_lidar_cute_bwd(
    B,
    n_imgs,
    C,
    N,
    width,
    height,
    n_tiles_per_img,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    use_hit_distance,
    return_normals,
    has_pair_count,
    compute_ray_grad,
    res,
    cotangents,
):
    del n_isects, has_pair_count
    (
        m_bn,
        q_bn,
        s_bn,
        col_in,
        opa_in,
        bg,
        ro_a,
        rd_a,
        rv_a,
        tpack,
        t2e,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
    ) = res
    v_rgb, v_alpha, v_rnor, _, _ = cotangents
    bwd = _get_eval3d_lidar_bwd_call(
        B,
        n_imgs,
        C,
        N,
        width,
        height,
        n_tiles_per_img,
        cdim,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        compute_ray_grad,
    )
    gm, gq, gs, gcol, gop, gbg, gro, grd = bwd(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        ro_a,
        rd_a,
        rv_a,
        tpack,
        t2e,
        off_a,
        fid_a,
        bg,
        msk_a,
        final_t,
        last_local,
        v_rgb.astype(jnp.float32).reshape(-1),
        v_alpha.astype(jnp.float32).reshape(-1),
        v_rnor.astype(jnp.float32).reshape(-1),
    )
    return (
        gm[: B * N * 3].reshape(B, N, 3),
        gq[: B * N * 4].reshape(B, N, 4),
        gs[: B * N * 3].reshape(B, N, 3),
        gcol[: n_imgs * N * cdim].reshape(n_imgs * N, cdim),
        gop[: n_imgs * N],
        gbg if has_bg else jnp.zeros_like(bg),
        gro[: ro_a.size].reshape(ro_a.shape) if compute_ray_grad else jnp.zeros_like(ro_a),
        grd[: rd_a.size].reshape(rd_a.shape) if compute_ray_grad else jnp.zeros_like(rd_a),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_eval3d_lidar_cute_op.defvjp(vma_fwd(_eval3d_lidar_cute_fwd), vma_bwd(_eval3d_lidar_cute_bwd))


def rasterize_eval3d_lidar_cute(
    means: Array,
    quats: Array,
    scales: Array,
    colors: Array,
    opacities: Array,
    ray_o: Array,
    ray_d: Array,
    ray_valid: Array,
    lidar: RowOffsetStructuredSpinningLidarModelParametersExt,
    image_width: int,
    image_height: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    use_hit_distance: bool = False,
    return_normals: bool = False,
    return_sample_counts: bool = False,
    return_last_ids: bool = True,
    *,
    pair_count: Array | None = None,
    compute_ray_grad: bool = True,
) -> tuple[Array, Array, Array | None, Array | None, Array | None]:
    """CuTe GPU Eval3D rasterizer for Spinning LiDAR packed angular tiles."""
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(isect_offsets.shape[-3])
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = B * C
    n_tiles_per_img = TH * TW
    D = int(colors.shape[-1])
    n_isects = int(flatten_ids.shape[0])
    out_shape = (*batch_shape, C, image_height, image_width)
    if n_imgs == 0 or image_width == 0 or image_height == 0 or n_tiles_per_img == 0:
        return (
            jnp.zeros((*out_shape, D), dtype=jnp.float32),
            jnp.zeros((*out_shape, 1), dtype=jnp.float32),
            jnp.full(out_shape, -1, dtype=jnp.int32) if return_last_ids else None,
            jnp.zeros(out_shape, dtype=jnp.int32) if return_sample_counts else None,
            jnp.zeros((*out_shape, 3), dtype=jnp.float32) if return_normals else None,
        )

    means_bn = means.astype(jnp.float32).reshape(B, N, 3)
    quats_bn = quats.astype(jnp.float32).reshape(B, N, 4)
    scales_bn = scales.astype(jnp.float32).reshape(B, N, 3)
    colors_in = colors.astype(jnp.float32).reshape(n_imgs * N, D)
    opas_in = opacities.astype(jnp.float32).reshape(n_imgs * N)

    ro_1d = (
        jnp.broadcast_to(ray_o, (n_imgs, image_height, image_width, 3))
        .astype(jnp.float32)
        .reshape(-1)
    )
    rd_1d = (
        jnp.broadcast_to(ray_d, (n_imgs, image_height, image_width, 3))
        .astype(jnp.float32)
        .reshape(-1)
    )
    rv_1d = jax.lax.stop_gradient(
        jnp.broadcast_to(ray_valid, (n_imgs, image_height, image_width))
        .astype(jnp.int8)
        .reshape(-1)
    )
    if not compute_ray_grad:
        ro_1d = jax.lax.stop_gradient(ro_1d)
        rd_1d = jax.lax.stop_gradient(rd_1d)

    tpack = jnp.asarray(lidar.tiling.tiles_pack_info, dtype=jnp.int32).reshape(-1)
    t2e = jnp.asarray(lidar.tiling.tiles_to_elements_map, dtype=jnp.int32).reshape(-1)
    offsets_1d = isect_offsets.astype(jnp.int32).reshape(-1)
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    has_bg = backgrounds is not None
    bg_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_bg
        else _normalize_backgrounds(backgrounds, (*batch_shape, C), n_imgs, D, jnp.float32).reshape(
            -1
        )
    )
    has_mask = masks is not None
    mask_arg = (
        jnp.zeros((1,), dtype=jnp.int8)
        if not has_mask
        else _normalize_tile_masks(masks, (*batch_shape, C), n_imgs, TH, TW, jnp.int8).reshape(-1)
    )
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )

    rgb, alpha, rnor, last_local, cnt = _eval3d_lidar_cute_op(
        means_bn,
        quats_bn,
        scales_bn,
        colors_in,
        opas_in,
        bg_arg,
        ro_1d,
        rd_1d,
        rv_1d,
        tpack,
        t2e,
        offsets_1d,
        fids_safe,
        mask_arg,
        pc_arg,
        B,
        n_imgs,
        C,
        N,
        image_width,
        image_height,
        n_tiles_per_img,
        n_isects,
        D,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        has_pc,
        compute_ray_grad,
    )
    out_shape = (*batch_shape, C, image_height, image_width)
    return (
        rgb.reshape(*out_shape, D),
        alpha.reshape(*out_shape, 1),
        last_local.reshape(*out_shape) if return_last_ids else None,
        cnt.reshape(*out_shape) if return_sample_counts else None,
        rnor.reshape(*out_shape, 3) if return_normals else None,
    )


__all__ = ["isect_tiles_lidar_cute", "rasterize_eval3d_lidar_cute"]
