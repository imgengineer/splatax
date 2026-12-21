# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU 3DGS tile-sorted forward & analytical backward rasterizer."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import (
    Array,
    lax,
)

from .._math import (
    _normalize_backgrounds,
    _normalize_tile_masks,
)
from ._mgpu import (
    _is_blackwell,
    mgpu_build_tile_order_lpt,
)
from ._rasterize_3dgs_aux import (
    _BWD_CHUNK as _BWD_CHUNK,
    _BWD_SPLIT_STRIDE as _BWD_SPLIT_STRIDE,
    _CULL_EXTENT_ABS as _CULL_EXTENT_ABS,
    _CULL_EXTENT_REL as _CULL_EXTENT_REL,
    _CULL_SIGMA_ABS as _CULL_SIGMA_ABS,
    _CULL_SIGMA_REL as _CULL_SIGMA_REL,
    _DET_GROUP as _DET_GROUP,
    _FWD_CHUNK as _FWD_CHUNK,
    _FWD_FUSED_AOS_CHUNK as _FWD_FUSED_AOS_CHUNK,
    _FWD_FUSED_SOA_CHUNK as _FWD_FUSED_SOA_CHUNK,
    _FWD_SPLIT_MAX_TASKS_3DGS as _FWD_SPLIT_MAX_TASKS_3DGS,
    _FWD_SPLIT_MAX_TILES_3DGS as _FWD_SPLIT_MAX_TILES_3DGS,
    _FWD_SPLIT_MIN_LEN_3DGS as _FWD_SPLIT_MIN_LEN_3DGS,
    _L2_RADII_SKIP_MAX_BYTES as _L2_RADII_SKIP_MAX_BYTES,
    _L2_RADII_SKIP_MAX_BYTES_BLACKWELL as _L2_RADII_SKIP_MAX_BYTES_BLACKWELL,
    _NEG_2LN2 as _NEG_2LN2,
    _NEG_HALF_LOG2E as _NEG_HALF_LOG2E,
    _NEG_LN2 as _NEG_LN2,
    _NEG_LOG2E as _NEG_LOG2E,
    DetPerm as DetPerm,
    _aos_cull_slot_3dgs as _aos_cull_slot_3dgs,
    _aos_gid_slot_3dgs as _aos_gid_slot_3dgs,
    _aos_stride_3dgs as _aos_stride_3dgs,
    _combine_fwd_split_3dgs as _combine_fwd_split_3dgs,
    _det_perm_from_ids as _det_perm_from_ids,
    _det_reduce_rows_pallas as _det_reduce_rows_pallas,
    _mlir_cull_extents as _mlir_cull_extents,
    _mlir_cull_limit as _mlir_cull_limit,
    _mlir_cull_terms as _mlir_cull_terms,
    _mlir_ellipse_min_sigma_le as _mlir_ellipse_min_sigma_le,
    _mlir_reaches_rect as _mlir_reaches_rect,
    _mlir_reaches_rect_ext as _mlir_reaches_rect_ext,
    _mlir_rect_reach as _mlir_rect_reach,
    _mlir_subtile_hits as _mlir_subtile_hits,
    _pack_aos_3dgs_pallas as _pack_aos_3dgs_pallas,
    _plan_fwd_split_3dgs as _plan_fwd_split_3dgs,
    _should_use_aos_3dgs as _should_use_aos_3dgs,
    _should_use_lpt_3dgs as _should_use_lpt_3dgs,
    _store_rgb_warp_grads as _store_rgb_warp_grads,
)
from ._rasterize_3dgs_fused_bwd import _backward_3dgs_pallas_fused as _backward_3dgs_pallas_fused
from ._rasterize_3dgs_fused_fwd import _forward_3dgs_pallas_fused as _forward_3dgs_pallas_fused
from ._rasterize_3dgs_generic import (
    _backward_3dgs_pallas as _backward_3dgs_pallas,
    _forward_3dgs_pallas as _forward_3dgs_pallas,
)
from ._rasterize_3dgs_t8 import (
    _backward_3dgs_pallas_t8 as _backward_3dgs_pallas_t8,
    _forward_3dgs_pallas_t8 as _forward_3dgs_pallas_t8,
    _mlir_load_3dgs_t8_lane as _mlir_load_3dgs_t8_lane,
    _mlir_shfl_idx_f32 as _mlir_shfl_idx_f32,
    _t8_group_id_arg as _t8_group_id_arg,
)
from ._splitk import _compute_bwd_split_max_ckpts
from ._vma import (
    vary_outputs,
    vma_bwd,
    vma_fwd,
)

# Margins keeping `_mlir_reaches_rect` strictly conservative in float32 (matching CuTe).
_CULL_Q_MAX: float = 1.0e4


_BWD_MAX_CKPTS_CAP: int = 16_384


def _bwd_split_max_ckpts(
    tile_size: int, cdim: int, use_aos: bool, deterministic: bool, n_isects: int
) -> int:
    """Return bounded interior checkpoint slot capacity for Split-K 3DGS backward (0 = disabled)."""
    return _compute_bwd_split_max_ckpts(
        stride=_BWD_SPLIT_STRIDE,
        max_ckpts_cap=_BWD_MAX_CKPTS_CAP,
        min_pairs_mult=64,
        tile_size=tile_size,
        cdim=cdim,
        use_aos=use_aos,
        n_isects=n_isects,
        disabled=deterministic,
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(16, 37)))
@vary_outputs
def _rast3d_pallas_op(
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
    dp_rows,
    dp_ends,
    dp_seg,
    dp_lim,
    compact_aos,
    rad_a,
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
    deterministic: bool,
    has_det_perm: bool,
    has_compact_vis: bool,
    has_radii: bool,
    has_zero_radii: bool,
    mask_sh_grad: bool,
    zero_words: bool,
):
    del carrier, has_carrier, has_alpha_grad, deterministic, has_det_perm, has_zero_radii
    del dp_rows, dp_ends, dp_seg, dp_lim, mask_sh_grad, zero_words
    m2d_1d = m2d.reshape(-1)
    con_1d = con.reshape(-1)
    col_1d = col.reshape(-1)
    opa_1d = opa.reshape(-1)
    aos_stride = _aos_stride_3dgs(cdim)
    use_aos = has_compact_vis or _should_use_aos_3dgs(tile_size, cdim, m_count, n_isects, False)
    packed_1d = compact_aos
    if use_aos and not has_compact_vis:
        packed_1d = _pack_aos_3dgs_pallas(
            m2d_1d,
            con_1d,
            col_1d,
            opa_1d,
            m_count=m_count,
            cdim=cdim,
            aos_stride=aos_stride,
            tile_size=tile_size,
            radii_1d=rad_a if has_radii else None,
        )
    total_tiles = n_imgs * tw * th
    use_lpt_fwd = _should_use_lpt_3dgs(tile_size, cdim, total_tiles, n_isects)
    tile_order_1d = (
        mgpu_build_tile_order_lpt(
            off_a,
            pc_a,
            n_imgs=n_imgs,
            th=th,
            tw=tw,
            n_isects=n_isects,
            has_pair_count=has_pair_count,
        )
        if use_lpt_fwd
        else None
    )
    rgb, alpha, _, _ = _forward_3dgs_pallas(
        m2d_1d,
        con_1d,
        col_1d,
        opa_1d,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        packed_1d=packed_1d,
        use_aos=use_aos,
        aos_stride=aos_stride,
        n_imgs=n_imgs,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        has_pair_count=has_pair_count,
        save_bwd_state=False,
        tile_order_1d=tile_order_1d,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
    )


def _rast3d_pallas_fwd(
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
    dp_rows,
    dp_ends,
    dp_seg,
    dp_lim,
    compact_aos,
    rad_a,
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
    deterministic,
    has_det_perm,
    has_compact_vis,
    has_radii,
    has_zero_radii,
    mask_sh_grad,
    zero_words,
):
    del has_det_perm, zero_words
    m2d = m2d.value
    con = con.value
    col = col.value
    opa = opa.value
    bg = bg.value
    carrier = carrier.value
    off_a = off_a.value
    fid_a = fid_a.value
    msk_a = msk_a.value
    pc_a = pc_a.value
    dp = (dp_rows.value, dp_ends.value, dp_seg.value, dp_lim.value)
    rad_v = rad_a.value
    m2d_1d = m2d.reshape(-1)
    con_1d = con.reshape(-1)
    col_1d = col.reshape(-1)
    opa_1d = opa.reshape(-1)
    aos_stride = _aos_stride_3dgs(cdim)
    use_aos = (
        has_compact_vis
        or mask_sh_grad
        or _should_use_aos_3dgs(tile_size, cdim, m_count, n_isects, True)
    )
    packed_1d = compact_aos.value
    if use_aos and not has_compact_vis:
        packed_1d = _pack_aos_3dgs_pallas(
            m2d_1d,
            con_1d,
            col_1d,
            opa_1d,
            m_count=m_count,
            cdim=cdim,
            aos_stride=aos_stride,
            tile_size=tile_size,
            radii_1d=rad_v if has_radii else None,
        )
    total_tiles = n_imgs * tw * th
    use_lpt = _should_use_lpt_3dgs(tile_size, cdim, total_tiles, n_isects)
    tile_order_1d = (
        mgpu_build_tile_order_lpt(
            off_a,
            pc_a,
            n_imgs=n_imgs,
            th=th,
            tw=tw,
            n_isects=n_isects,
            has_pair_count=has_pair_count,
        )
        if use_lpt
        else None
    )
    split_max_ckpts = _bwd_split_max_ckpts(tile_size, cdim, use_aos, deterministic, n_isects)
    fwd_out = _forward_3dgs_pallas(
        m2d_1d,
        con_1d,
        col_1d,
        opa_1d,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        packed_1d=packed_1d,
        use_aos=use_aos,
        aos_stride=aos_stride,
        n_imgs=n_imgs,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        has_pair_count=has_pair_count,
        save_bwd_state=True,
        tile_order_1d=tile_order_1d,
        split_max_ckpts=split_max_ckpts,
        split_stride=_BWD_SPLIT_STRIDE,
        adaptive_split=(
            has_zero_radii
            and use_lpt
            and has_pair_count
            and n_imgs == 1
            and cdim == 3
            and not (has_bg or has_mask or has_alpha_grad)
        ),
    )
    rgb, alpha, final_t, last_local = fwd_out[:4]
    placeholder = jnp.zeros((1,), dtype=jnp.float32)
    i32_dummy = jnp.zeros((1,), dtype=jnp.int32)
    to_res = tile_order_1d if tile_order_1d is not None else i32_dummy
    if split_max_ckpts > 0:
        ckpt_cnt, ckpt_meta, ckpt_buf, tile_lseg = fwd_out[4:8]
        split_res = (rgb, ckpt_cnt, ckpt_meta, ckpt_buf, tile_lseg)
    else:
        split_res = (placeholder, i32_dummy, i32_dummy, placeholder, i32_dummy)
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
    ), (
        placeholder if use_aos else m2d,
        placeholder if use_aos else con,
        placeholder if use_aos else col,
        placeholder if use_aos else opa,
        packed_1d,
        bg,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
        pc_a,
        *dp,
        to_res,
        *split_res,
        rad_v if has_zero_radii else i32_dummy,
    )


def _rast3d_pallas_bwd(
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
    deterministic,
    has_det_perm,
    has_compact_vis,
    has_radii,
    has_zero_radii,
    mask_sh_grad,
    zero_words,
    res,
    cotangents,
):
    del has_radii
    m2d, con, col, opa, packed_1d, bg, off_a, fid_a, msk_a, final_t, last_local, pc_a = res[:12]
    dp_rows, dp_ends, dp_seg, dp_lim, to_v = res[12:17]
    split_res = res[17:22]
    zero_rad_v = res[22]
    use_lpt = _should_use_lpt_3dgs(tile_size, cdim, n_imgs * tw * th, n_isects)
    aos_stride = _aos_stride_3dgs(cdim)
    gid_slot = _aos_gid_slot_3dgs(cdim, aos_stride) if has_compact_vis else None
    use_aos = (
        has_compact_vis
        or mask_sh_grad
        or _should_use_aos_3dgs(tile_size, cdim, m_count, n_isects, True)
    )
    split_max_ckpts = _bwd_split_max_ckpts(tile_size, cdim, use_aos, deterministic, n_isects)
    v_rgb, v_alpha = cotangents
    SymZero = jax.custom_derivatives.SymbolicZero
    eff_alpha_grad = bool(has_alpha_grad) and (not isinstance(v_alpha, SymZero))
    v_rgb_arg = (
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
    det_perm: DetPerm | None = None
    if deterministic and use_aos:  # ``use_aos`` implies pairs and Gaussians to sum over
        det_perm = (
            DetPerm(rows=dp_rows, ends=dp_ends, seg=dp_seg, limits=dp_lim)
            if has_det_perm
            else _det_perm_from_ids(
                fid_a, pc_a if has_pair_count else None, n_isects=n_isects, m_count=m_count
            )
        )
    gm, gc, gcol, gop, gbg, gabs = _backward_3dgs_pallas(
        m2d.reshape(-1),
        con.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        final_t,
        last_local,
        v_rgb_arg,
        v_alpha_arg,
        packed_1d=packed_1d,
        use_aos=use_aos,
        aos_stride=aos_stride,
        m_count=m_count,
        n_imgs=n_imgs,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        compute_absgrad=has_carrier,
        has_alpha_grad=eff_alpha_grad,
        deterministic=deterministic,
        det_perm=det_perm,
        gid_slot=gid_slot,
        tile_order_1d=to_v if use_lpt else None,
        split_state=split_res if split_max_ckpts > 0 else None,
        split_max_ckpts=split_max_ckpts,
        split_stride=_BWD_SPLIT_STRIDE,
        zero_radii_1d=zero_rad_v if has_zero_radii else None,
        mask_sh_grad=mask_sh_grad and use_aos,
        zero_words=zero_words,
    )
    return (
        gm.reshape(m_alloc, 2),
        gc.reshape(m_alloc, 3),
        gcol.reshape(m_alloc, cdim),
        gop.reshape(m_alloc),
        gbg if has_bg else jnp.zeros_like(bg),
        gabs.reshape(m_alloc, 2) if has_carrier else jnp.zeros((m_alloc, 2), dtype=jnp.float32),
        *((None,) * 10),
    )


_rast3d_pallas_op.defvjp(
    vma_fwd(_rast3d_pallas_fwd), vma_bwd(_rast3d_pallas_bwd), symbolic_zeros=True
)


def rasterize_3dgs_pallas(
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
    deterministic: bool = False,
    det_perm: DetPerm | None = None,
    compact_vis: tuple[Array, Array] | None = None,
    radii: Array | None = None,
    vis_words: Array | None = None,
    skip_invisible_zero: bool = False,
    mask_sh_grad: bool = False,
    sh3: tuple[Array, Array, Array, Array] | None = None,
) -> tuple[Array, Array]:
    """Pallas Mosaic GPU 3DGS tile-sorted rasterizer with exact custom_vjp.

    ``deterministic=True`` makes the backward bitwise reproducible: it sums each Gaussian's
    per-tile gradients in a fixed order instead of adding them atomically. ``det_perm``, the
    layout returned by ``isect_tiles_pallas(..., return_det_perm=True)`` for these
    ``flatten_ids``, saves building it here. ``vis_words`` (one bit per row of ``radii``, as
    returned by the projection with a tile-count spec) lets the backward zero fill skip
    reading ``radii``.
    """
    batch_img_shape = isect_offsets.shape[:-2]
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    D = int(colors.shape[-1])
    M = int(opacities.size)
    n_isects = int(flatten_ids.shape[0])
    if mask_sh_grad and (tile_size != 16 or D != 3 or deterministic):
        raise ValueError("mask_sh_grad requires non-deterministic 16x16 RGB tiles")
    if deterministic and (tile_size != 16 or D > 8):
        raise NotImplementedError(
            "rasterize_to_pixels(deterministic=True) on the Pallas backend supports "
            f"tile_size=16 and at most 8 channels; got tile_size={tile_size}, channels={D}"
        )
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
        if M == 0
        else (
            jnp.zeros_like(m2d_safe)
            if not has_carrier
            else absgrad_carrier.astype(jnp.float32).reshape(-1, 2)
        )
    )
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    has_det_perm = deterministic and det_perm is not None and n_isects > 0 and M > 0
    if has_det_perm:
        assert det_perm is not None and det_perm.seg is not None
        dp_args = (det_perm.rows, det_perm.ends, det_perm.seg, det_perm.limits)
    else:
        dp_args = (jnp.zeros((1,), dtype=jnp.int32),) * 4

    has_compact_vis = compact_vis is not None and n_isects > 0 and M > 0
    aos_stride_req = _aos_stride_3dgs(D)
    if sh3 is not None and not (has_compact_vis and mask_sh_grad and n_imgs == 1):
        raise ValueError("SH3 packing requires compact single-camera RGB with deferred gradients")
    if has_compact_vis:
        if (
            tile_size != 16
            or D > 8
            or deterministic
            or _aos_gid_slot_3dgs(D, aos_stride_req) is None
        ):
            raise ValueError(
                "compact_vis requires non-deterministic tile_size=16 with a free "
                "AoS index slot (channels in {1, 3, 5, 6, 7})"
            )
        assert compact_vis is not None
        # Compact IDs always require AoS. Pack once, keeping AD on the original inputs:
        # the raster VJP scatters by gid, and the trainer's SH0 carries dL/dRGB.
        compact_aos = _pack_aos_3dgs_pallas(
            lax.stop_gradient(m2d_flat.reshape(-1)),
            lax.stop_gradient(con_flat.reshape(-1)),
            lax.stop_gradient(col_flat.reshape(-1)),
            lax.stop_gradient(opa_flat),
            m_count=M,
            cdim=D,
            aos_stride=aos_stride_req,
            tile_size=tile_size,
            vis_order_1d=compact_vis[0].astype(jnp.int32).reshape(-1),
            vis_count_1d=jnp.asarray(compact_vis[1], dtype=jnp.int32).reshape(1),
            gid_slot=_aos_gid_slot_3dgs(D, aos_stride_req),
            sh3=lax.stop_gradient(sh3),
        )
    else:
        compact_aos = jnp.zeros((1,), dtype=jnp.float32)
    l2_radii_max = (
        _L2_RADII_SKIP_MAX_BYTES_BLACKWELL if _is_blackwell() else _L2_RADII_SKIP_MAX_BYTES
    )
    has_radii = (
        (not has_compact_vis)
        and radii is not None
        and M > 0
        and M * aos_stride_req * 4 <= l2_radii_max
    )
    has_zero_radii = bool(
        skip_invisible_zero
        and (not deterministic)
        and radii is not None
        and M >= 65_536
        and int(radii.size) == 2 * M
    )
    # The zero fill reads one visibility word per 32 rows when the words follow the flat row
    # order: one camera, or whole words per camera.
    zero_words = bool(
        has_zero_radii
        and (not has_radii)
        and vis_words is not None
        and vis_words.ndim >= 1
        and (
            int(vis_words.size) * 32 == M
            or int(vis_words.size) == int(vis_words.shape[-1]) == -(-M // 32)
        )
    )
    if zero_words:
        assert vis_words is not None
        rad_arg = vis_words.astype(jnp.int32).reshape(-1)
    elif has_radii or has_zero_radii:
        assert radii is not None
        rad_arg = radii.astype(jnp.int32).reshape(-1)
    else:
        rad_arg = jnp.zeros((1,), dtype=jnp.int32)

    rgb, alpha = _rast3d_pallas_op(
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
        *dp_args,
        compact_aos,
        rad_arg,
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
        bool(deterministic),
        has_det_perm,
        has_compact_vis,
        has_radii,
        has_zero_radii,
        mask_sh_grad,
        zero_words,
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, D),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
    )


__all__ = ["rasterize_3dgs_pallas"]
