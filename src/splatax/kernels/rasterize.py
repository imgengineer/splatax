# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL 3DGS tile-sorted forward & backward rasterizer with SMEM batching & warp-vote skip."""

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
from ..pallas._vma import (
    vary_outputs,
    vma_bwd,
    vma_fwd,
)
from ._rasterize_3dgs_bwd import (
    _backward_3dgs_fused_kernel as _backward_3dgs_fused_kernel,
    _backward_3dgs_kernel as _backward_3dgs_kernel,
    _flush_3dgs_wgrad_to_global as _flush_3dgs_wgrad_to_global,
    _flush_warp_wgrad_field as _flush_warp_wgrad_field,
    _store_rgb_warp_grads as _store_rgb_warp_grads,
    _sum_zero_4w as _sum_zero_4w,
    _zero_rast_grads_kernel as _zero_rast_grads_kernel,
    _zero_rast_grads_vis_kernel as _zero_rast_grads_vis_kernel,
    launch_backward_3dgs as launch_backward_3dgs,
)
from ._rasterize_3dgs_fwd import (
    _AOS_CULL_SLOT as _AOS_CULL_SLOT,
    _AOS_GID_SLOT as _AOS_GID_SLOT,
    _CULL_EXTENT_ABS as _CULL_EXTENT_ABS,
    _CULL_EXTENT_REL as _CULL_EXTENT_REL,
    _CULL_Q_MAX as _CULL_Q_MAX,
    _CULL_SIGMA_ABS as _CULL_SIGMA_ABS,
    _CULL_SIGMA_REL as _CULL_SIGMA_REL,
    _LPT_WARPS as _LPT_WARPS,
    _cull_limit as _cull_limit,
    _forward_3dgs_kernel as _forward_3dgs_kernel,
    _lpt_bucket as _lpt_bucket,
    _lpt_tile_order_kernel as _lpt_tile_order_kernel,
    _pack_aos_3dgs_compact_kernel as _pack_aos_3dgs_compact_kernel,
    _pack_aos_3dgs_kernel as _pack_aos_3dgs_kernel,
    _pack_aos_3dgs_sh3_kernel as _pack_aos_3dgs_sh3_kernel,
    _rect_min_sigma_le_pair_x as _rect_min_sigma_le_pair_x,
    _rect_min_sigma_le_pair_y as _rect_min_sigma_le_pair_y,
    _zero_i32_kernel as _zero_i32_kernel,
    launch_forward_3dgs as launch_forward_3dgs,
    launch_lpt_tile_order as launch_lpt_tile_order,
    launch_pack_aos_compact as launch_pack_aos_compact,
    launch_pack_aos_sh3 as launch_pack_aos_sh3,
)


def _should_use_aos(cdim: int, m_count: int, n_isects: int, save_bwd_state: bool) -> bool:
    """Gate AoS packing: always beneficial for fwd+bwd or denser (>=2x) forward passes."""
    return (
        cdim <= 4 and m_count > 0 and n_isects > 0 and (save_bwd_state or n_isects >= 2 * m_count)
    )


# Split-K backward (as in the Pallas backend): a checkpoint every _BWD_SPLIT_STRIDE entries of a
# tile, at most _BWD_MAX_CKPTS_CAP slots of (1 + D) x 256 floats.
_BWD_SPLIT_STRIDE = 128


_BWD_MAX_CKPTS_CAP = 16_384


def _bwd_split_ckpts(tile_size: int, cdim: int, use_aos: bool, n_isects: int) -> int:
    """Checkpoint slots for the Split-K backward of the fused 16x16 kernels (0 = off)."""
    if not use_aos or tile_size != 16 or cdim > 4 or n_isects < 64 * _BWD_SPLIT_STRIDE:
        return 0
    return min(n_isects // _BWD_SPLIT_STRIDE, _BWD_MAX_CKPTS_CAP)


def _should_use_lpt(tile_size: int, n_tiles: int, n_isects: int) -> bool:
    """Gate longest-first tile order on 16x16 grids with enough tiles and pairs per tile."""
    return tile_size == 16 and 256 <= n_tiles <= 32768 and n_isects >= 64 * n_tiles


@functools.lru_cache(maxsize=64)
def _get_lpt_tile_order_call(n_tiles: int, n_isects: int, has_pair_count: bool):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_lpt_tile_order,
        compile_key=launch_lpt_tile_order,
        output_shape_dtype=jax.ShapeDtypeStruct((n_tiles,), jnp.int32),
        use_static_tensors=True,
        vmap_method="sequential",
        n_tiles=n_tiles,
        n_isects=n_isects,
        steps=-(-n_tiles // (_LPT_WARPS * 32)),
        has_pair_count=has_pair_count,
    )


def _lpt_tile_order(off_a: Array, pc_a: Array, n_isects: int, has_pair_count: bool) -> Array:
    """Tile indices, longest tiles (most pairs) first, for the 16x16 kernels.

    Starting the longest tiles first keeps the last wave of blocks short.
    """
    return _get_lpt_tile_order_call(int(off_a.shape[0]), n_isects, has_pair_count)(off_a, pc_a)


def _tile_order_arg(
    off_a: Array, pc_a: Array, tile_size: int, n_tiles: int, n_isects: int, has_pair_count: bool
) -> Array:
    """`_lpt_tile_order` when `_should_use_lpt`, else a one-element placeholder."""
    if _should_use_lpt(tile_size, n_tiles, n_isects):
        return _lpt_tile_order(off_a, pc_a, n_isects, has_pair_count)
    return jnp.zeros((1,), dtype=jnp.int32)


@functools.lru_cache(maxsize=256)
def _get_pack_aos_compact_call(m_count: int, cdim: int):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_pack_aos_compact,
        compile_key=launch_pack_aos_compact,
        output_shape_dtype=jax.ShapeDtypeStruct((max(m_count, 1) * 12,), jnp.float32),
        use_static_tensors=True,
        vmap_method="sequential",
        n_gauss=m_count,
        cdim=cdim,
    )


@functools.lru_cache(maxsize=256)
def _get_pack_aos_sh3_call(m_count: int):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_pack_aos_sh3,
        compile_key=launch_pack_aos_sh3,
        output_shape_dtype=jax.ShapeDtypeStruct((max(m_count, 1) * 12,), jnp.float32),
        use_static_tensors=True,
        vmap_method="sequential",
        n_gauss=m_count,
    )


@functools.lru_cache(maxsize=256)
def _get_rast3d_fwd_call(
    m_count: int,
    n_imgs: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    has_pair_count: bool,
    save_bwd_state: bool,
    has_radii: bool = False,
    has_vis_words: bool = False,
    has_compact_vis: bool = False,
):
    from cutlass.jax import cutlass_call

    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    use_aos = has_compact_vis or _should_use_aos(cdim, m_count, n_isects, save_bwd_state)
    aos_stride = 8 if cdim <= 2 else 12
    packed_elems = max(m_count, 1) * aos_stride if (use_aos and not has_compact_vis) else 1
    use_lpt = _should_use_lpt(tile_size, n_imgs * tw * th, n_isects)
    split = _bwd_split_ckpts(tile_size, cdim, use_aos, n_isects) if save_bwd_state else 0
    return cutlass_call(
        launch_forward_3dgs,
        compile_key=launch_forward_3dgs,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.int32),
            jax.ShapeDtypeStruct((packed_elems,), jnp.float32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((max(2 * split, 1),), jnp.int32),
            jax.ShapeDtypeStruct((max(split * (1 + cdim) * 256, 1),), jnp.float32),
            jax.ShapeDtypeStruct((n_imgs * tw * th if split else 1,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_gauss=m_count,
        n_images=n_imgs,
        width=width,
        height=height,
        tile_size=tile_size,
        tiles_x=tw,
        tiles_y=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        has_pair_count=has_pair_count,
        save_bwd_state=save_bwd_state,
        use_aos=use_aos,
        aos_stride=aos_stride,
        use_lpt=use_lpt,
        has_radii=has_radii and use_aos and not has_compact_vis,
        has_vis_words=has_vis_words and use_aos and not has_compact_vis,
        has_compact_vis=has_compact_vis,
        split_ckpts=split,
        split_stride=_BWD_SPLIT_STRIDE,
    )


@functools.lru_cache(maxsize=256)
def _get_rast3d_bwd_call(
    m_count: int,
    n_imgs: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    has_carrier: bool,
    has_alpha_grad: bool,
    skip_zero: bool = False,
    has_vis_words: bool = False,
    mask_sh_grad: bool = False,
    has_compact_vis: bool = False,
):
    from cutlass.jax import cutlass_call

    m_alloc = max(m_count, 1)
    use_aos = has_compact_vis or _should_use_aos(cdim, m_count, n_isects, True)
    aos_stride = 8 if cdim <= 2 else 12
    use_lpt = _should_use_lpt(tile_size, n_imgs * tw * th, n_isects)
    split = _bwd_split_ckpts(tile_size, cdim, use_aos, n_isects)
    return cutlass_call(
        launch_backward_3dgs,
        compile_key=launch_backward_3dgs,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((m_alloc * 2,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 3,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc,), jnp.float32),
            jax.ShapeDtypeStruct((n_imgs * cdim if has_bg else 1,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 2 if has_carrier else 1,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_gauss=m_alloc,
        n_images=n_imgs,
        width=width,
        height=height,
        tile_size=tile_size,
        tiles_x=tw,
        tiles_y=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        compute_absgrad=has_carrier,
        use_aos=use_aos,
        aos_stride=aos_stride,
        has_alpha_grad=has_alpha_grad,
        use_lpt=use_lpt,
        skip_zero=skip_zero,
        has_vis_words=has_vis_words and skip_zero,
        split_ckpts=split,
        split_stride=_BWD_SPLIT_STRIDE,
        mask_sh_grad=mask_sh_grad and cdim == 3,
        has_compact_vis=has_compact_vis,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=tuple(range(12, 31)),
)
@vary_outputs
def _rast3d_cute_op(
    m2d,
    con,
    col,
    opa,
    bg,
    carrier,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    rad_a,
    compact_aos,
    m_count: int,
    n_imgs: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    has_carrier: bool,
    has_pair_count: bool,
    has_alpha_grad: bool,
    has_radii: bool,
    skip_zero: bool,
    has_vis_words: bool,
    mask_sh_grad: bool,
    has_compact_vis: bool,
):
    del carrier, has_carrier, has_alpha_grad, skip_zero, mask_sh_grad
    fwd = _get_rast3d_fwd_call(
        m_count,
        n_imgs,
        width,
        height,
        tile_size,
        tw,
        th,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        has_pair_count,
        False,
        has_radii,
        has_vis_words,
        has_compact_vis,
    )
    order = _tile_order_arg(off_a, pc_a, tile_size, n_imgs * tw * th, n_isects, has_pair_count)
    rgb, alpha, *_ = fwd(
        m2d.reshape(-1),
        con.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        order,
        rad_a,
        compact_aos,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
    )


def _rast3d_cute_fwd(
    m2d,
    con,
    col,
    opa,
    bg,
    carrier,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    rad_a,
    compact_aos,
    m_count,
    n_imgs,
    width,
    height,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    has_carrier,
    has_pair_count,
    has_alpha_grad,
    has_radii,
    skip_zero,
    has_vis_words,
    mask_sh_grad,
    has_compact_vis,
):
    del carrier, has_carrier, has_alpha_grad, mask_sh_grad
    rad_a = rad_a.value
    compact_aos = compact_aos.value
    m2d = m2d.value
    con = con.value
    col = col.value
    opa = opa.value
    bg = bg.value
    off_a = off_a.value
    fid_a = fid_a.value
    msk_a = msk_a.value
    pc_a = pc_a.value
    fwd = _get_rast3d_fwd_call(
        m_count,
        n_imgs,
        width,
        height,
        tile_size,
        tw,
        th,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        has_pair_count,
        True,
        has_radii,
        has_vis_words,
        has_compact_vis,
    )
    order = _tile_order_arg(off_a, pc_a, tile_size, n_imgs * tw * th, n_isects, has_pair_count)
    rgb, alpha, final_t, last_local, packed_attrs, ck_cnt, ck_meta, ck_buf, t_lseg = fwd(
        m2d.reshape(-1),
        con.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        order,
        rad_a,
        compact_aos,
    )
    use_aos = has_compact_vis or _should_use_aos(cdim, m_count, n_isects, True)
    # The Split-K backward starts checkpoint blocks from the rendered colour.
    split_on = _bwd_split_ckpts(tile_size, cdim, use_aos, n_isects) > 0
    dummy1 = jnp.zeros((1,), dtype=jnp.float32)
    if use_aos:
        saved_soa = (dummy1, dummy1, dummy1, dummy1)
        saved_aos = compact_aos if has_compact_vis else packed_attrs
    else:
        saved_soa = (m2d, con, col, opa)
        saved_aos = dummy1
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
    ), (
        *saved_soa,
        saved_aos,
        bg,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
        order,
        rad_a if skip_zero else jnp.zeros((1,), dtype=jnp.int32),
        (ck_cnt, ck_meta, ck_buf, t_lseg, rgb if split_on else dummy1),
    )


def _rast3d_cute_bwd(
    m_count,
    n_imgs,
    width,
    height,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    has_carrier,
    has_pair_count,
    has_alpha_grad,
    has_radii,
    skip_zero,
    has_vis_words,
    mask_sh_grad,
    has_compact_vis,
    res,
    cotangents,
):
    del has_pair_count, has_radii
    (
        m2d,
        con,
        col,
        opa,
        packed_attrs,
        bg,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
        order,
        rad_a,
        split_res,
    ) = res
    v_rgb, v_alpha = cotangents
    SymZero = jax.custom_derivatives.SymbolicZero
    eff_alpha_grad = bool(has_alpha_grad) and (not isinstance(v_alpha, SymZero))
    v_rgb_arr = (
        jnp.zeros((n_imgs * height * width * cdim,), dtype=jnp.float32)
        if isinstance(v_rgb, SymZero)
        else v_rgb.astype(jnp.float32).reshape(-1)
    )
    v_alpha_arg = (
        v_alpha.astype(jnp.float32).reshape(-1)
        if eff_alpha_grad
        else jnp.zeros((1,), dtype=jnp.float32)
    )
    m_alloc = max(m_count, 1)
    bwd = _get_rast3d_bwd_call(
        m_count,
        n_imgs,
        width,
        height,
        tile_size,
        tw,
        th,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        has_carrier,
        eff_alpha_grad,
        skip_zero,
        has_vis_words,
        mask_sh_grad,
        has_compact_vis,
    )
    gm, gc, gcol, gop, gbg, gabs = bwd(
        m2d.reshape(-1),
        con.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        packed_attrs,
        off_a,
        fid_a,
        bg,
        msk_a,
        final_t,
        last_local,
        v_rgb_arr,
        v_alpha_arg,
        order,
        rad_a,
        *split_res,
    )
    return (
        gm.reshape(m_alloc, 2),
        gc.reshape(m_alloc, 3),
        gcol.reshape(m_alloc, cdim),
        gop.reshape(m_alloc),
        gbg if has_bg else jnp.zeros_like(bg),
        gabs.reshape(m_alloc, 2) if has_carrier else jnp.zeros((1, 2), dtype=jnp.float32),
        None,
        None,
        None,
        None,
        None,
        None,
    )


_rast3d_cute_op.defvjp(vma_fwd(_rast3d_cute_fwd), vma_bwd(_rast3d_cute_bwd), symbolic_zeros=True)


def rasterize_3dgs_cute(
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
    absgrad_carrier: Array | None = None,
    *,
    pair_count: Array | None = None,
    has_alpha_grad: bool = True,
    compact_vis: tuple[Array, Array] | None = None,
    radii: Array | None = None,
    vis_words: Array | None = None,
    skip_invisible_zero: bool = False,
    mask_sh_grad: bool = False,
    sh3: tuple[Array, Array, Array, Array] | None = None,
) -> tuple[Array, Array]:
    """CuTe GPU 3DGS rasterizer with SMEM batching, warp-vote skip, and exact custom_vjp.

    ``radii`` (the projected radii of ``means2d``, ``int32 (..., 2)``) lets the AoS pack skip
    rows without a visible Gaussian. With ``skip_invisible_zero`` the backward zeroes the means2d,
    conic, colour and absgrad gradients only on 32-row groups with ``radii > 0``; only safe when
    every consumer reads those gradients only where ``radii > 0``, as in the trainer.
    """
    if tile_size > 16:
        raise ValueError(f"rasterize_3dgs_cute supports tile_size <= 16, got {tile_size}")
    batch_img_shape = isect_offsets.shape[:-2]
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    D = int(colors.shape[-1])
    M = int(opacities.size)
    n_isects = int(flatten_ids.shape[0])
    if n_imgs == 0 or image_width == 0 or image_height == 0 or TH == 0 or TW == 0:
        return (
            jnp.zeros((*batch_img_shape, image_height, image_width, D), dtype=jnp.float32),
            jnp.zeros((*batch_img_shape, image_height, image_width, 1), dtype=jnp.float32),
        )

    m2d_flat = means2d.astype(jnp.float32).reshape(-1, 2)
    con_flat = conics.astype(jnp.float32).reshape(-1, 3)
    col_flat = colors.astype(jnp.float32).reshape(-1, D)
    opa_flat = opacities.astype(jnp.float32).reshape(-1)

    m2d_safe = jnp.zeros((1, 2), dtype=jnp.float32) if M == 0 else m2d_flat
    con_safe = jnp.zeros((1, 3), dtype=jnp.float32) if M == 0 else con_flat
    col_safe = jnp.zeros((1, D), dtype=jnp.float32) if M == 0 else col_flat
    opa_safe = jnp.zeros((1,), dtype=jnp.float32) if M == 0 else opa_flat
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    offsets_1d = isect_offsets.astype(jnp.int32).reshape(-1)

    has_bg = backgrounds is not None
    bg_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_bg
        else _normalize_backgrounds(backgrounds, batch_img_shape, n_imgs, D, jnp.float32).reshape(
            -1
        )
    )
    has_mask = masks is not None
    mask_arg = (
        jnp.zeros((1,), dtype=jnp.int8)
        if not has_mask
        else _normalize_tile_masks(masks, batch_img_shape, n_imgs, TH, TW, jnp.int8).reshape(-1)
    )
    has_carrier = absgrad and absgrad_carrier is not None
    carrier_arg = (
        jnp.zeros((1, 2), dtype=jnp.float32)
        if (M == 0 or not has_carrier)
        else absgrad_carrier.astype(jnp.float32).reshape(-1, 2)
    )
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    has_compact_vis = compact_vis is not None and n_isects > 0 and M > 0
    if sh3 is not None and not (has_compact_vis and mask_sh_grad and n_imgs == 1 and D == 3):
        raise ValueError("SH3 packing requires compact single-camera RGB with deferred gradients")
    if has_compact_vis:
        if tile_size != 16 or D not in (3, 4):
            raise ValueError("compact_vis requires tile_size=16 and 3 or 4 channels")
        assert compact_vis is not None
        vis_order_1d = compact_vis[0].astype(jnp.int32).reshape(-1)
        vis_count_1d = jnp.asarray(compact_vis[1], dtype=jnp.int32).reshape(1)
        if sh3 is not None:
            compact_aos = _get_pack_aos_sh3_call(M)(
                jax.lax.stop_gradient(m2d_flat.reshape(-1)),
                jax.lax.stop_gradient(con_flat.reshape(-1)),
                jax.lax.stop_gradient(col_flat.reshape(-1)),
                jax.lax.stop_gradient(opa_flat),
                vis_order_1d,
                vis_count_1d,
                jax.lax.stop_gradient(sh3[0].astype(jnp.float32).reshape(-1)),
                jax.lax.stop_gradient(sh3[1].astype(jnp.float32).reshape(-1)),
                jax.lax.stop_gradient(sh3[2].astype(jnp.float32).reshape(-1)),
                sh3[3].astype(jnp.int32).reshape(1),
            )
        else:
            compact_aos = _get_pack_aos_compact_call(M, D)(
                jax.lax.stop_gradient(m2d_flat.reshape(-1)),
                jax.lax.stop_gradient(con_flat.reshape(-1)),
                jax.lax.stop_gradient(col_flat.reshape(-1)),
                jax.lax.stop_gradient(opa_flat),
                vis_order_1d,
                vis_count_1d,
            )
    else:
        compact_aos = jnp.zeros((1,), dtype=jnp.float32)

    has_vis_words = (
        vis_words is not None
        and M > 0
        and vis_words.ndim >= 1
        and (
            int(vis_words.size) * 32 == M
            or int(vis_words.size) == int(vis_words.shape[-1]) == (M + 31) // 32
        )
    )
    has_radii = (not has_vis_words) and radii is not None and M > 0 and int(radii.size) == 2 * M
    if has_vis_words:
        assert vis_words is not None
        rad_arg = jnp.asarray(vis_words, dtype=jnp.int32).reshape(-1)
    elif has_radii:
        rad_arg = jnp.asarray(radii, dtype=jnp.int32).reshape(-1)
    else:
        rad_arg = jnp.zeros((1,), dtype=jnp.int32)
    skip_zero = bool(skip_invisible_zero) and (has_radii or has_vis_words)

    rgb, alpha = _rast3d_cute_op(
        m2d_safe,
        con_safe,
        col_safe,
        opa_safe,
        bg_arg,
        carrier_arg,
        offsets_1d,
        fids_safe,
        mask_arg,
        pc_arg,
        rad_arg,
        compact_aos,
        M,
        n_imgs,
        image_width,
        image_height,
        tile_size,
        TW,
        TH,
        n_isects,
        D,
        has_bg,
        has_mask,
        has_carrier,
        has_pc,
        bool(has_alpha_grad),
        has_radii,
        skip_zero,
        has_vis_words,
        bool(mask_sh_grad and D == 3),
        has_compact_vis,
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, D),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
    )
