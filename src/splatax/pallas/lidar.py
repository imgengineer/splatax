# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU kernels for Spinning LiDAR tile intersection and Eval3D LiDAR rasterization."""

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
from ._lidar_eval3d_bwd import (
    _eval3d_lidar_bwd_pallas as _eval3d_lidar_bwd_pallas,
    _mlir_bfly_reduce_11_and_atomic as _mlir_bfly_reduce_11_and_atomic,
)
from ._lidar_eval3d_fwd import (
    _NEG_HALF_LOG2E as _NEG_HALF_LOG2E,
    _eval3d_lidar_fwd_pallas as _eval3d_lidar_fwd_pallas,
    _init_lidar_fwd_pallas as _init_lidar_fwd_pallas,
)
from ._lidar_isect import (
    _TWO_PI as _TWO_PI,
    _count_lidar_tiles_pallas as _count_lidar_tiles_pallas,
    _emit_lidar_tiles_pallas as _emit_lidar_tiles_pallas,
    _mlir_clamp_i32 as _mlir_clamp_i32,
    _mlir_fmax_f32 as _mlir_fmax_f32,
    _mlir_fmin_f32 as _mlir_fmin_f32,
    _mlir_pos_mod_f32 as _mlir_pos_mod_f32,
    _mlir_region_az_bins as _mlir_region_az_bins,
    _sortable_depth_u32 as _sortable_depth_u32,
    isect_tiles_lidar_pallas as isect_tiles_lidar_pallas,
)
from ._vma import (
    vary_outputs,
    vma_bwd,
    vma_fwd,
)


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29),
)
@vary_outputs
def _eval3d_lidar_pallas_op(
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
    N_safe = max(N, 1)
    n_isects_eff = 0 if N == 0 else n_isects
    m_safe = jnp.zeros((3,), jnp.float32) if N == 0 else m_bn.reshape(-1)
    q_safe = jnp.zeros((4,), jnp.float32) if N == 0 else q_bn.reshape(-1)
    s_safe = jnp.zeros((3,), jnp.float32) if N == 0 else s_bn.reshape(-1)
    col_safe = jnp.zeros((cdim,), jnp.float32) if N == 0 else col_in.reshape(-1)
    opa_safe = jnp.zeros((1,), jnp.float32) if N == 0 else opa_in.reshape(-1)
    rgb, alpha, rnor, _, last_local, cnt = _eval3d_lidar_fwd_pallas(
        m_safe,
        q_safe,
        s_safe,
        col_safe,
        opa_safe,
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
        n_imgs=n_imgs,
        C=C,
        N_safe=N_safe,
        width=width,
        height=height,
        n_tiles_per_img=n_tiles_per_img,
        n_isects=n_isects_eff,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        has_pair_count=has_pair_count,
    )
    return rgb, alpha, rnor, last_local, cnt


def _eval3d_lidar_pallas_fwd(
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
    m_bn = m_bn.value
    q_bn = q_bn.value
    s_bn = s_bn.value
    col_in = col_in.value
    opa_in = opa_in.value
    bg = bg.value
    ro_a = ro_a.value
    rd_a = rd_a.value
    rv_a = rv_a.value
    tpack = tpack.value
    t2e = t2e.value
    off_a = off_a.value
    fid_a = fid_a.value
    msk_a = msk_a.value
    pc_a = pc_a.value

    N_safe = max(N, 1)
    n_isects_eff = 0 if N == 0 else n_isects
    m_safe = jnp.zeros((3,), jnp.float32) if N == 0 else m_bn.reshape(-1)
    q_safe = jnp.zeros((4,), jnp.float32) if N == 0 else q_bn.reshape(-1)
    s_safe = jnp.zeros((3,), jnp.float32) if N == 0 else s_bn.reshape(-1)
    col_safe = jnp.zeros((cdim,), jnp.float32) if N == 0 else col_in.reshape(-1)
    opa_safe = jnp.zeros((1,), jnp.float32) if N == 0 else opa_in.reshape(-1)
    rgb, alpha, rnor, final_t, last_local, cnt = _eval3d_lidar_fwd_pallas(
        m_safe,
        q_safe,
        s_safe,
        col_safe,
        opa_safe,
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
        n_imgs=n_imgs,
        C=C,
        N_safe=N_safe,
        width=width,
        height=height,
        n_tiles_per_img=n_tiles_per_img,
        n_isects=n_isects_eff,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        has_pair_count=has_pair_count,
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


def _eval3d_lidar_pallas_bwd(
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
    del has_pair_count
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
    SymZero = jax.custom_derivatives.SymbolicZero
    has_rgb_grad = not isinstance(v_rgb, SymZero)
    has_alpha_grad = not isinstance(v_alpha, SymZero)
    has_normal_grad = return_normals and (not isinstance(v_rnor, SymZero))
    v_rgb_f = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_rgb_grad
        else v_rgb.astype(jnp.float32).reshape(-1)
    )
    v_alpha_f = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_alpha_grad
        else v_alpha.astype(jnp.float32).reshape(-1)
    )
    v_rnor_f = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_normal_grad
        else v_rnor.astype(jnp.float32).reshape(-1)
    )

    N_safe = max(N, 1)
    n_isects_eff = 0 if N == 0 else n_isects
    m_safe = jnp.zeros((3,), jnp.float32) if N == 0 else m_bn.reshape(-1)
    q_safe = jnp.zeros((4,), jnp.float32) if N == 0 else q_bn.reshape(-1)
    s_safe = jnp.zeros((3,), jnp.float32) if N == 0 else s_bn.reshape(-1)
    col_safe = jnp.zeros((cdim,), jnp.float32) if N == 0 else col_in.reshape(-1)
    opa_safe = jnp.zeros((1,), jnp.float32) if N == 0 else opa_in.reshape(-1)

    gm, gq, gs, gcol, gop, gbg, gro, grd = _eval3d_lidar_bwd_pallas(
        m_safe,
        q_safe,
        s_safe,
        col_safe,
        opa_safe,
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
        v_rgb_f,
        v_alpha_f,
        v_rnor_f,
        B=B,
        n_imgs=n_imgs,
        C=C,
        N_safe=N_safe,
        width=width,
        height=height,
        n_tiles_per_img=n_tiles_per_img,
        n_isects=n_isects_eff,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        compute_ray_grad=compute_ray_grad,
        has_rgb_grad=has_rgb_grad,
        has_alpha_grad=has_alpha_grad,
        has_normal_grad=has_normal_grad,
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


_eval3d_lidar_pallas_op.defvjp(
    vma_fwd(_eval3d_lidar_pallas_fwd), vma_bwd(_eval3d_lidar_pallas_bwd), symbolic_zeros=True
)


def rasterize_eval3d_lidar_pallas(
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
    """Pallas Mosaic GPU Eval3D rasterizer for Spinning LiDAR packed angular tiles."""
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(isect_offsets.shape[-3])
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = B * C
    n_tiles_per_img = TH * TW
    D = int(colors.shape[-1])
    if D <= 0 or D > 64:
        raise ValueError(f"rasterize_eval3d_lidar_pallas supports 1 <= cdim <= 64, got {D}")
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

    ray_o_arr = jnp.asarray(ray_o, dtype=jnp.float32)
    ray_d_arr = jnp.asarray(ray_d, dtype=jnp.float32)
    ray_v_arr = jnp.asarray(ray_valid)
    if batch_shape and ray_o_arr.ndim == len(batch_shape) + 4:
        ray_o_arr = ray_o_arr.reshape(n_imgs, image_height, image_width, 3)
    if batch_shape and ray_d_arr.ndim == len(batch_shape) + 4:
        ray_d_arr = ray_d_arr.reshape(n_imgs, image_height, image_width, 3)
    if batch_shape and ray_v_arr.ndim == len(batch_shape) + 3:
        ray_v_arr = ray_v_arr.reshape(n_imgs, image_height, image_width)

    ro_1d = jnp.broadcast_to(ray_o_arr, (n_imgs, image_height, image_width, 3)).reshape(-1)
    rd_1d = jnp.broadcast_to(ray_d_arr, (n_imgs, image_height, image_width, 3)).reshape(-1)
    rv_1d = jax.lax.stop_gradient(
        jnp.broadcast_to(ray_v_arr, (n_imgs, image_height, image_width))
        .astype(jnp.int8)
        .reshape(-1)
    )
    if not compute_ray_grad:
        ro_1d = jax.lax.stop_gradient(ro_1d)
        rd_1d = jax.lax.stop_gradient(rd_1d)

    tpack = jnp.asarray(lidar.tiling.tiles_pack_info, dtype=jnp.int32).reshape(-1)
    t2e_raw = jnp.asarray(lidar.tiling.tiles_to_elements_map, dtype=jnp.int32).reshape(-1)
    t2e = jnp.zeros((2,), dtype=jnp.int32) if int(t2e_raw.size) == 0 else t2e_raw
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

    rgb, alpha, rnor, last_local, cnt = _eval3d_lidar_pallas_op(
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
    return (
        rgb.reshape(*out_shape, D),
        alpha.reshape(*out_shape, 1),
        last_local.reshape(*out_shape) if return_last_ids else None,
        cnt.reshape(*out_shape) if return_sample_counts else None,
        rnor.reshape(*out_shape, 3) if return_normals else None,
    )


__all__ = ["isect_tiles_lidar_pallas", "rasterize_eval3d_lidar_pallas"]
