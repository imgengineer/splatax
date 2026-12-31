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

from ..constants import TRANSMITTANCE_THRESHOLD
from ..numerics import _normalize_backgrounds, _normalize_tile_masks
from ..vma import vary_outputs, vma_bwd, vma_fwd
from ._mgpu import _is_blackwell
from ._rasterize_3dgs_aux import (
    _BWD_SPLIT_STRIDE,
    _L2_RADII_SKIP_MAX_BYTES,
    _L2_RADII_SKIP_MAX_BYTES_BLACKWELL,
    _aos_gid_slot_3dgs,
    _aos_stride_3dgs,
    _pack_aos_3dgs_pallas,
    _should_use_aos_3dgs,
    _should_use_lpt_3dgs,
)
from ._rasterize_3dgs_generic import (
    _backward_3dgs_pallas,
    _forward_3dgs_pallas,
)
from ._splitk import _compute_bwd_split_max_ckpts
from ._worklist import mgpu_build_tile_order_lpt

_BWD_MAX_CKPTS_CAP: int = 16_384


def _bwd_split_max_ckpts(tile_size: int, cdim: int, use_aos: bool, n_isects: int) -> int:
    """Return bounded interior checkpoint slot capacity for Split-K 3DGS backward (0 = disabled)."""
    return _compute_bwd_split_max_ckpts(
        stride=_BWD_SPLIT_STRIDE,
        max_ckpts_cap=_BWD_MAX_CKPTS_CAP,
        min_pairs_mult=32,
        tile_size=tile_size,
        cdim=cdim,
        use_aos=use_aos,
        n_isects=n_isects,
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(13, 37)))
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
    rows,
    rad_a,
    grad_rows,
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
    has_colors: bool,
    has_rows: bool,
    gid_slot: int | None,
    has_radii: bool,
    has_zero_radii: bool,
    mask_sh_grad: bool,
    zero_words: bool,
    has_grad_rows: bool,
    min_transmittance: float,
):
    del carrier, has_carrier, has_alpha_grad, deterministic, has_colors, has_zero_radii
    del gid_slot, mask_sh_grad, zero_words, grad_rows, has_grad_rows
    m2d_1d = m2d.reshape(-1)
    con_1d = con.reshape(-1)
    col_1d = col.reshape(-1)
    opa_1d = opa.reshape(-1)
    aos_stride = _aos_stride_3dgs(cdim)
    use_aos = has_rows or _should_use_aos_3dgs(tile_size, cdim, m_count, n_isects, False)
    packed_1d = rows
    if has_rows:
        # The kernel only reads the rows. If the other arrays only take gradients, they are zeros,
        # which XLA would write to the memory first.
        m2d_1d = con_1d = col_1d = opa_1d = jnp.zeros((1,), dtype=jnp.float32)
    elif use_aos:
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
        min_transmittance=min_transmittance,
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
    rows,
    rad_a,
    grad_rows,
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
    has_colors,
    has_rows,
    gid_slot,
    has_radii,
    has_zero_radii,
    mask_sh_grad,
    zero_words,
    has_grad_rows,
    min_transmittance,
):
    del gid_slot, zero_words, grad_rows, has_grad_rows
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
    rad_v = rad_a.value
    m2d_1d = m2d.reshape(-1)
    con_1d = con.reshape(-1)
    col_1d = col.reshape(-1)
    opa_1d = opa.reshape(-1)
    aos_stride = _aos_stride_3dgs(cdim)
    use_aos = (
        has_rows or mask_sh_grad or _should_use_aos_3dgs(tile_size, cdim, m_count, n_isects, True)
    )
    packed_1d = rows.value
    if has_rows:
        # The kernel only reads the rows. If the other arrays only take gradients, they are zeros,
        # which XLA would write to the memory first.
        m2d_1d = con_1d = col_1d = opa_1d = jnp.zeros((1,), dtype=jnp.float32)
    elif use_aos:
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
    split_max_ckpts = _bwd_split_max_ckpts(tile_size, cdim, use_aos, n_isects)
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
        min_transmittance=min_transmittance,
    )
    rgb, alpha, final_t, last_local = fwd_out[:4]
    placeholder = jnp.zeros((1,), dtype=jnp.float32)
    i32_dummy = jnp.zeros((1,), dtype=jnp.int32)
    tails = groups = i32_dummy
    if use_aos and len(fwd_out) > 4:
        # The fused kernel for tiles of 16 pixels also returns the ends of the tile lists, and which
        # pixels the Gaussian of each pair reaches.
        tails, (fid_a, groups) = fwd_out[4], fwd_out[-2:]
    split_res = (placeholder, i32_dummy, i32_dummy, placeholder)
    if split_max_ckpts > 0:
        split_res = (rgb, *fwd_out[5:8])
    brightest = placeholder
    if deterministic:
        # The colors of other rows are not known here, but they are not negative.
        limits = [jnp.max(jnp.abs(x)) for x in ((col, bg) if has_colors else (rgb,))]
        brightest = functools.reduce(jnp.maximum, limits)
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
        tails,
        groups,
        brightest,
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
    has_colors,
    has_rows,
    gid_slot,
    has_radii,
    has_zero_radii,
    mask_sh_grad,
    zero_words,
    has_grad_rows,
    min_transmittance,
    res,
    cotangents,
):
    del has_radii, has_colors, has_pair_count, min_transmittance
    m2d, con, col, opa, packed_1d, bg, off_a, fid_a, msk_a, final_t, last_local = res[:11]
    tails, groups, brightest = res[11:14]
    split_res = res[14:18]
    zero_rad_v = res[18]
    aos_stride = _aos_stride_3dgs(cdim)
    use_aos = (
        has_rows or mask_sh_grad or _should_use_aos_3dgs(tile_size, cdim, m_count, n_isects, True)
    )
    split_max_ckpts = _bwd_split_max_ckpts(tile_size, cdim, use_aos, n_isects)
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
    grads, gbg = _backward_3dgs_pallas(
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
        brightest=brightest,
        gid_slot=gid_slot,
        split_state=split_res if split_max_ckpts > 0 else None,
        split_max_ckpts=split_max_ckpts,
        split_stride=_BWD_SPLIT_STRIDE,
        zero_radii_1d=zero_rad_v if has_zero_radii else None,
        mask_sh_grad=mask_sh_grad and use_aos,
        zero_words=zero_words,
        tails_1d=tails,
        groups_1d=groups,
        as_rows=has_grad_rows,
    )
    gbg = gbg if has_bg else jnp.zeros_like(bg)
    if has_grad_rows:
        assert grads.rows is not None
        return *((None,) * 4), gbg, *((None,) * 7), grads.rows
    assert grads.means2d is not None and grads.conics is not None
    assert grads.colors is not None and grads.opacities is not None
    g_abs = jnp.zeros((m_alloc, 2), dtype=jnp.float32)
    if has_carrier:
        assert grads.screen is not None
        g_abs = grads.screen.reshape(m_alloc, 2)
    return (
        grads.means2d.reshape(m_alloc, 2),
        grads.conics.reshape(m_alloc, 3),
        grads.colors.reshape(m_alloc, cdim),
        grads.opacities.reshape(m_alloc),
        gbg,
        g_abs,
        *((None,) * 7),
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
    compact_vis: tuple[Array, Array] | None = None,
    radii: Array | None = None,
    vis_words: Array | None = None,
    skip_invisible_zero: bool = False,
    mask_sh_grad: bool = False,
    sh3: tuple[Array, Array, Array, Array] | None = None,
    rows: Array | None = None,
    grad_rows: Array | None = None,
    min_transmittance: float = TRANSMITTANCE_THRESHOLD,
) -> tuple[Array, Array]:
    """Pallas Mosaic GPU 3DGS tile-sorted rasterizer with exact custom_vjp.

    ``deterministic=True`` makes the backward bitwise reproducible: it adds up integers, whose
    sum does not depend on their order. ``vis_words`` (one bit per row of ``radii``, as
    returned by the projection with a tile-count spec) lets the backward zero fill skip
    reading ``radii``, which can be ``None`` then. ``rows`` are those of
    ``project_rows_pallas``. The first four arguments then only take the gradients. ``grad_rows``,
    zeros for each Gaussian, take the gradients of these arguments instead, as
    ``GaussianGradients.rows``. Their size is that of ``gradient_row``. With tiles of 16 pixels and
    up to 8 channels, a pixel stops at the transmittance ``min_transmittance``.
    """
    batch_img_shape = isect_offsets.shape[:-2]
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    D = int(colors.shape[-1])
    M = int(opacities.size)
    n_isects = int(flatten_ids.shape[0])
    if mask_sh_grad and (tile_size != 16 or D != 3):
        raise ValueError("mask_sh_grad requires 16x16 RGB tiles")
    if deterministic and (tile_size != 16 or D > 8):
        raise NotImplementedError(
            "rasterize_3dgs(deterministic=True) on the Pallas backend supports "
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
    has_grad_rows = grad_rows is not None
    if has_grad_rows and (tile_size != 16 or D > 8):
        raise ValueError("grad_rows for 3DGS require tile_size=16 and at most 8 channels")
    has_carrier = absgrad and (absgrad_carrier is not None or has_grad_rows)
    carrier_arg = (
        jnp.zeros((1, 2), dtype=jnp.float32)
        if M == 0
        else (
            jnp.zeros_like(m2d_safe)
            if absgrad_carrier is None or not has_carrier
            else absgrad_carrier.astype(jnp.float32).reshape(-1, 2)
        )
    )
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    has_colors = rows is None and sh3 is None
    has_compact_vis = compact_vis is not None and n_isects > 0 and M > 0
    gid_slot = None
    aos_stride_req = _aos_stride_3dgs(D)
    if sh3 is not None and not (has_compact_vis and mask_sh_grad and n_imgs == 1):
        raise ValueError("SH3 packing requires compact single-camera RGB with deferred gradients")
    if has_compact_vis:
        if tile_size != 16 or D > 8 or _aos_gid_slot_3dgs(D, aos_stride_req) is None:
            raise ValueError(
                "compact_vis requires tile_size=16 with a free AoS index slot "
                "(channels in {1, 3, 5, 6, 7})"
            )
        assert compact_vis is not None
        # Compact IDs always require AoS. Pack once, keeping AD on the original inputs:
        # the raster VJP scatters by gid, and the trainer's SH0 carries dL/dRGB.
        gid_slot = _aos_gid_slot_3dgs(D, aos_stride_req)
        rows = _pack_aos_3dgs_pallas(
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
            gid_slot=gid_slot,
            sh3=lax.stop_gradient(sh3),
        )
    has_rows = rows is not None
    l2_radii_max = (
        _L2_RADII_SKIP_MAX_BYTES_BLACKWELL if _is_blackwell() else _L2_RADII_SKIP_MAX_BYTES
    )
    has_radii = (
        (not has_rows) and radii is not None and M > 0 and M * aos_stride_req * 4 <= l2_radii_max
    )
    # The zero fill reads one visibility word per 32 rows when the words follow the flat row
    # order: one camera, or whole words per camera.
    has_words = (
        vis_words is not None
        and vis_words.ndim >= 1
        and (
            int(vis_words.size) * 32 == M
            or int(vis_words.size) == int(vis_words.shape[-1]) == -(-M // 32)
        )
    )
    has_zero_radii = bool(
        skip_invisible_zero
        and M >= 65_536
        and (has_words if radii is None else int(radii.size) == 2 * M)
    )
    zero_words = has_zero_radii and (not has_radii) and has_words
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
        jnp.zeros((1,), dtype=jnp.float32) if rows is None else rows.reshape(-1),
        rad_arg,
        jnp.zeros((1,), dtype=jnp.float32) if grad_rows is None else grad_rows.reshape(-1),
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
        has_colors,
        has_rows,
        gid_slot,
        has_radii,
        has_zero_radii,
        mask_sh_grad,
        zero_words,
        has_grad_rows,
        min_transmittance,
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, D),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
    )
