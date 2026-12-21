# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU sparse rasterization, contributing-Gaussian queries, and index-range kernels."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import Array

from .._math import (
    _normalize_backgrounds,
    _normalize_tile_masks,
)
from ._sparse_common import (
    _NEG_LOG2E as _NEG_LOG2E,
    _mlir_decode_active_tile_pits as _mlir_decode_active_tile_pits,
    _tpm_to_u32 as _tpm_to_u32,
)
from ._sparse_contrib_dense import (
    _contrib_dense_pallas as _contrib_dense_pallas,
    _mlir_contrib_epilogue as _mlir_contrib_epilogue,
    _mlir_contrib_inner_step as _mlir_contrib_inner_step,
    rasterize_contributing_gaussian_ids_pallas as rasterize_contributing_gaussian_ids_pallas,
    rasterize_num_contributing_gaussians_pallas as rasterize_num_contributing_gaussians_pallas,
    rasterize_top_contributing_gaussian_ids_pallas as rasterize_top_contributing_gaussian_ids_pallas,
)
from ._sparse_contrib_sparse import (
    _contrib_sparse_pallas as _contrib_sparse_pallas,
    rasterize_contributing_gaussian_ids_sparse_pallas as rasterize_contributing_gaussian_ids_sparse_pallas,
    rasterize_num_contributing_gaussians_sparse_pallas as rasterize_num_contributing_gaussians_sparse_pallas,
    rasterize_top_contributing_gaussian_ids_sparse_pallas as rasterize_top_contributing_gaussian_ids_sparse_pallas,
)
from ._sparse_indices import (
    _indices_in_range_pass_pallas as _indices_in_range_pass_pallas,
    _rasterize_to_indices_in_range_pallas_impl as _rasterize_to_indices_in_range_pallas_impl,
    rasterize_to_indices_in_range_2dgs_pallas as rasterize_to_indices_in_range_2dgs_pallas,
    rasterize_to_indices_in_range_pallas as rasterize_to_indices_in_range_pallas,
)
from ._sparse_isect import (
    _isect_sparse_count_pallas as _isect_sparse_count_pallas,
    _isect_sparse_emit_pallas as _isect_sparse_emit_pallas,
    isect_tiles_sparse_pallas as isect_tiles_sparse_pallas,
)
from ._sparse_rast_kernels import (
    _sparse_rast_bwd_pallas as _sparse_rast_bwd_pallas,
    _sparse_rast_fwd_pallas as _sparse_rast_fwd_pallas,
)
from ._vma import (
    vary_outputs,
    vma_bwd,
    vma_fwd,
)


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(12, 26)))
@vary_outputs
def _sparse_rast_pallas_op(
    m2d,
    con,
    col,
    opa,
    bg,
    msk,
    active_tiles,
    tile_offsets,
    fids,
    tpm_u32,
    tpc,
    pmap,
    M: int,
    P: int,
    AT: int,
    bg_elems: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    bg_shared: bool,
    mask_shared: bool,
    n_words_u32: int,
):
    del M, bg_elems
    rgb, alpha, _, _ = _sparse_rast_fwd_pallas(
        m2d,
        con,
        col,
        opa,
        bg,
        msk,
        active_tiles,
        tile_offsets,
        fids,
        tpm_u32,
        tpc,
        pmap,
        n_pix=P,
        n_at=AT,
        tile_size=tile_size,
        tile_width=tw,
        tile_height=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        bg_shared=bg_shared,
        mask_shared=mask_shared,
        save_bwd=False,
        n_words_u32=n_words_u32,
    )
    return rgb[: P * cdim].reshape(P, cdim), alpha[:P].reshape(P, 1)


def _sparse_rast_pallas_fwd(
    m2d,
    con,
    col,
    opa,
    bg,
    msk,
    active_tiles,
    tile_offsets,
    fids,
    tpm_u32,
    tpc,
    pmap,
    M,
    P,
    AT,
    bg_elems,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    bg_shared,
    mask_shared,
    n_words_u32,
):
    del M, bg_elems
    rgb, alpha, fT, last_local = _sparse_rast_fwd_pallas(
        m2d,
        con,
        col,
        opa,
        bg,
        msk,
        active_tiles,
        tile_offsets,
        fids,
        tpm_u32,
        tpc,
        pmap,
        n_pix=P,
        n_at=AT,
        tile_size=tile_size,
        tile_width=tw,
        tile_height=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        bg_shared=bg_shared,
        mask_shared=mask_shared,
        save_bwd=True,
        n_words_u32=n_words_u32,
    )
    return (rgb[: P * cdim].reshape(P, cdim), alpha[:P].reshape(P, 1)), (
        m2d,
        con,
        col,
        opa,
        bg,
        msk,
        active_tiles,
        tile_offsets,
        fids,
        tpm_u32,
        tpc,
        pmap,
        fT,
        last_local,
    )


def _sparse_rast_pallas_bwd(
    M,
    P,
    AT,
    bg_elems,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    bg_shared,
    mask_shared,
    n_words_u32,
    res,
    cotangents,
):
    del P
    (
        m2d,
        con,
        col,
        opa,
        bg,
        msk,
        active_tiles,
        tile_offsets,
        fids,
        tpm_u32,
        tpc,
        pmap,
        fT,
        last_l,
    ) = res
    v_rgb, v_alpha = cotangents
    gm, gcon, gcol, gop, gbg = _sparse_rast_bwd_pallas(
        m2d,
        con,
        col,
        opa,
        bg,
        msk,
        active_tiles,
        tile_offsets,
        fids,
        tpm_u32,
        tpc,
        pmap,
        fT,
        last_l,
        v_rgb.astype(jnp.float32).reshape(-1),
        v_alpha.astype(jnp.float32).reshape(-1),
        m_count=M,
        bg_elems=bg_elems,
        n_at=AT,
        tile_size=tile_size,
        tile_width=tw,
        tile_height=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        bg_shared=bg_shared,
        mask_shared=mask_shared,
        n_words_u32=n_words_u32,
    )
    return (
        gm[: m2d.size],
        gcon[: con.size],
        gcol[: col.size],
        gop[: opa.size],
        gbg[: bg.size] if has_bg else jnp.zeros_like(bg),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_sparse_rast_pallas_op.defvjp(vma_fwd(_sparse_rast_pallas_fwd), vma_bwd(_sparse_rast_pallas_bwd))


def rasterize_to_pixels_sparse_pallas(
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
    """Pallas Mosaic GPU differentiable sparse-pixel 3DGS rasterizer returning ``([P, D], [P, 1])``."""
    del image_ids, image_width, image_height, absgrad
    ts = int(tile_size)
    if ts <= 0 or ts > 16:
        raise ValueError(
            f"rasterize_to_pixels_sparse_pallas requires 1 <= tile_size <= 16, got {ts}"
        )
    D = int(colors.shape[-1])
    if D > 64:
        raise ValueError(f"rasterize_to_pixels_sparse_pallas requires cdim <= 64, got {D}")
    P = int(pixel_map.shape[0])
    AT = int(active_tiles.shape[0])
    if P == 0 or AT == 0:
        return jnp.zeros((P, D), dtype=jnp.float32), jnp.zeros((P, 1), dtype=jnp.float32)

    m2d_f = means2d.astype(jnp.float32).reshape(-1)
    con_f = conics.astype(jnp.float32).reshape(-1)
    col_f = colors.astype(jnp.float32).reshape(-1)
    opa_f = opacities.astype(jnp.float32).reshape(-1)
    M = int(opa_f.shape[0])
    m_alloc = max(M, 1)
    m2d_safe = jnp.zeros((2,), dtype=jnp.float32) if M == 0 else m2d_f
    con_safe = jnp.zeros((3,), dtype=jnp.float32) if M == 0 else con_f
    col_safe = jnp.zeros((D,), dtype=jnp.float32) if M == 0 else col_f
    opa_safe = jnp.zeros((1,), dtype=jnp.float32) if M == 0 else opa_f
    n_isects = int(flatten_ids.shape[0])
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )

    has_bg = backgrounds is not None
    has_mask = masks is not None
    bg_shared = False
    mask_shared = False
    if not packed and means2d.ndim >= 3:
        batch_img_shape = means2d.shape[:-2]
        n_imgs = int(math.prod(batch_img_shape))
        bg_arg = (
            jnp.zeros((1,), dtype=jnp.float32)
            if not has_bg
            else _normalize_backgrounds(
                backgrounds, batch_img_shape, n_imgs, D, jnp.float32
            ).reshape(-1)
        )
        msk_arg = (
            jnp.zeros((1,), dtype=jnp.int8)
            if not has_mask
            else _normalize_tile_masks(
                masks, batch_img_shape, n_imgs, int(tile_height), int(tile_width), jnp.int8
            ).reshape(-1)
        )
    else:
        if not has_bg:
            bg_arg = jnp.zeros((1,), dtype=jnp.float32)
        elif backgrounds.ndim == 1 or int(math.prod(backgrounds.shape[:-1])) == 1:
            bg_shared = True
            bg_arg = backgrounds.astype(jnp.float32).reshape(D)
        else:
            bg_arg = backgrounds.astype(jnp.float32).reshape(-1)

        if not has_mask:
            msk_arg = jnp.zeros((1,), dtype=jnp.int8)
        elif masks.ndim == 2 or int(math.prod(masks.shape[:-2])) == 1:
            mask_shared = True
            msk_arg = masks.astype(jnp.int8).reshape(int(tile_height) * int(tile_width))
        else:
            msk_arg = masks.astype(jnp.int8).reshape(-1)

    bg_elems = int(bg_arg.size) if has_bg else 1
    tpm_u32, n_words_u32 = _tpm_to_u32(tile_pixel_mask)

    return _sparse_rast_pallas_op(
        m2d_safe,
        con_safe,
        col_safe,
        opa_safe,
        bg_arg,
        msk_arg,
        active_tiles.astype(jnp.int32).reshape(-1),
        tile_offsets.astype(jnp.int32).reshape(-1),
        fids_safe,
        tpm_u32,
        tile_pixel_cumsum.astype(jnp.int32).reshape(-1),
        pixel_map.astype(jnp.int32).reshape(-1),
        m_alloc,
        P,
        AT,
        bg_elems,
        ts,
        int(tile_width),
        int(tile_height),
        n_isects,
        D,
        has_bg,
        has_mask,
        bg_shared,
        mask_shared,
        n_words_u32,
    )


__all__ = [
    "isect_tiles_sparse_pallas",
    "rasterize_contributing_gaussian_ids_pallas",
    "rasterize_contributing_gaussian_ids_sparse_pallas",
    "rasterize_num_contributing_gaussians_pallas",
    "rasterize_num_contributing_gaussians_sparse_pallas",
    "rasterize_to_indices_in_range_2dgs_pallas",
    "rasterize_to_indices_in_range_pallas",
    "rasterize_to_pixels_sparse_pallas",
    "rasterize_top_contributing_gaussian_ids_pallas",
    "rasterize_top_contributing_gaussian_ids_sparse_pallas",
]
