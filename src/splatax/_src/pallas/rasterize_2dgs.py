# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU 2DGS surfel tile-sorted forward & analytical backward rasterizer."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import (
    Array,
    lax,
)

from ..constants import REFERENCE_MARGIN_2DGS
from ..kernel_utils import _should_use_aos_2dgs
from ..numerics import _normalize_backgrounds, _normalize_tile_masks
from ..vma import vary_outputs, vma_bwd, vma_fwd
from ._mgpu import _is_blackwell
from ._rasterize_2dgs_aux import (
    _BWD_SPLIT_STRIDE,
    _L2_RADII_SKIP_MAX_BYTES,
    _L2_RADII_SKIP_MAX_BYTES_BLACKWELL,
    _aos_gid_slot_2dgs,
    _aos_stride_2dgs,
    _pack_aos_2dgs_pallas,
)
from ._rasterize_2dgs_fused_bwd import _backward_2dgs_pallas_fused
from ._rasterize_2dgs_generic import (
    _backward_2dgs_pallas,
    _forward_2dgs_pallas,
)
from ._splitk import _compute_bwd_split_max_ckpts
from ._worklist import mgpu_build_tile_order_lpt

_BWD_MAX_CKPTS_CAP: int = 16_384


def _bwd_split_max_ckpts(tile_size: int, cdim: int, use_aos: bool, n_isects: int) -> int:
    """Return bounded interior checkpoint slot capacity for Split-K 2DGS backward (0 = disabled)."""
    return _compute_bwd_split_max_ckpts(
        stride=_BWD_SPLIT_STRIDE,
        max_ckpts_cap=_BWD_MAX_CKPTS_CAP,
        min_pairs_mult=16,
        tile_size=tile_size,
        cdim=cdim,
        use_aos=use_aos,
        n_isects=n_isects,
    )


def _from_gradient_rows(
    rows: Array, transforms: Array, means2d: Array, width: int, height: int
) -> tuple[Array, Array]:
    """Gradients of the ray transforms ``(N, 3, 3)`` and of the positions on the screen ``(N, 2)``.

    ``rows`` are those of ``SurfelGradients``, with the gradients ``g0``, ``g1``, and ``g2`` of
    ``c0 = a x b``, ``c1 = b x m2``, and ``c2 = a x m2``. Here, ``m0`` to ``m2`` are the rows of the
    transform, ``a = mx m2 - m0`` and ``b = my m2 - m1``, and ``(mx, my)`` is the reference point of
    the kernel, see ``REFERENCE_MARGIN_2DGS``.
    """
    g0, g1, g2 = rows[:, 0:3], rows[:, 3:6], rows[:, 6:9]
    m0, m1, m2 = transforms[:, 0], transforms[:, 1], transforms[:, 2]
    mx, my = (
        jnp.clip(means2d[:, i : i + 1], -REFERENCE_MARGIN_2DGS, size + REFERENCE_MARGIN_2DGS)
        for i, size in enumerate((width, height))
    )
    a, b = mx * m2 - m0, my * m2 - m1
    g_a = jnp.cross(b, g0) + jnp.cross(m2, g2)
    g_b = jnp.cross(g0, a) + jnp.cross(m2, g1)
    g_m2 = jnp.cross(g1, b) + jnp.cross(g2, a) + mx * g_a + my * g_b
    screen = -jnp.stack([g_a[:, 2], g_b[:, 2]], axis=1) * m2[:, 2:3]
    # A surfel without a gradient can have a transform that is not finite.
    has_grad = jnp.any(rows[:, :9] != 0.0, axis=1)
    transforms = jnp.stack([-g_a, -g_b, g_m2], axis=1)
    return (
        jnp.where(has_grad[:, None, None], transforms, 0.0),
        jnp.where(has_grad[:, None], screen, 0.0),
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=tuple(range(17, 41)),
)
@vary_outputs
def _rast2d_pallas_op(
    m2d,
    rt,
    col,
    dep,
    opa,
    nor,
    den,
    grad_rows,
    bg,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    vis_ord,
    vis_cnt,
    rad_a,
    rows_1d,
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
    distloss: bool,
    absgrad: bool,
    has_pair_count: bool,
    has_compact_vis: bool,
    has_radii: bool,
    has_zero_radii: bool,
    compute_aux: bool,
    skip_median: bool,
    has_rows: bool,
    mask_sh_grad: bool,
    dep_split: bool,
    zero_words: bool,
    has_grad_rows: bool,
):
    del den, grad_rows, absgrad, has_zero_radii, zero_words, mask_sh_grad, has_grad_rows
    if has_rows:
        # The kernel only reads the rows. If the other arrays only take gradients, they are zeros,
        # which XLA would write to the memory first.
        m2d = rt = col = opa = nor = jnp.zeros((1,), dtype=jnp.float32)
    m2d_1d = m2d.reshape(-1)
    rt_1d = rt.reshape(-1)
    col_1d = col.reshape(-1)
    opa_1d = opa.reshape(-1)
    nor_1d = nor.reshape(-1)
    aos_stride = _aos_stride_2dgs(cdim)
    use_aos = (
        has_compact_vis
        or has_rows
        or _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, False)
    )
    packed_1d = (
        rows_1d
        if has_rows
        else (
            _pack_aos_2dgs_pallas(
                m2d_1d,
                rt_1d,
                col_1d,
                opa_1d,
                nor_1d,
                m_count=m_count,
                cdim=cdim,
                aos_stride=aos_stride,
                vis_order_1d=vis_ord if has_compact_vis else None,
                vis_count_1d=vis_cnt if has_compact_vis else None,
                radii_1d=rad_a if has_radii else None,
                dep_1d=dep.reshape(-1) if dep_split else None,
            )
            if use_aos
            else jnp.zeros((1,), dtype=jnp.float32)
        )
    )
    total_tiles = n_imgs * tw * th
    use_lpt_fwd = (
        tile_size == 16
        and cdim <= 4
        and 256 <= total_tiles <= 32768
        and n_isects >= total_tiles * 64
    )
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
    rgb, alpha, rnor, distort, med, _, _, _ = _forward_2dgs_pallas(
        m2d_1d,
        rt_1d,
        col_1d,
        opa_1d,
        nor_1d,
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
        distloss=distloss,
        has_pair_count=has_pair_count,
        save_bwd_state=False,
        tile_order_1d=tile_order_1d,
        compute_aux=compute_aux,
        skip_median=skip_median,
    )
    eff_aux = compute_aux or not (tile_size == 16 and cdim <= 4)
    eff_med = (compute_aux and not skip_median) or not (tile_size == 16 and cdim <= 4)
    z0_f32 = jnp.zeros((), dtype=jnp.float32)
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3)
        if eff_aux
        else jnp.broadcast_to(z0_f32, (n_imgs, height, width, 3)),
        distort.reshape(n_imgs, height, width, 1),
        med.reshape(n_imgs, height, width, 1)
        if eff_med
        else jnp.broadcast_to(z0_f32, (n_imgs, height, width, 1)),
    )


def _rast2d_pallas_fwd(
    m2d,
    rt,
    col,
    dep,
    opa,
    nor,
    den,
    grad_rows,
    bg,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    vis_ord,
    vis_cnt,
    rad_a,
    rows_1d,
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
    distloss,
    absgrad,
    has_pair_count,
    has_compact_vis,
    has_radii,
    has_zero_radii,
    compute_aux,
    skip_median,
    has_rows,
    mask_sh_grad,
    dep_split,
    zero_words,
    has_grad_rows,
):
    del den, grad_rows, absgrad, zero_words
    m2d = m2d.value
    rt = rt.value
    col = col.value
    dep = dep.value
    opa = opa.value
    nor = nor.value
    bg = bg.value
    off_a = off_a.value
    fid_a = fid_a.value
    msk_a = msk_a.value
    pc_a = pc_a.value
    vis_ord_v = vis_ord.value
    vis_cnt_v = vis_cnt.value
    rad_v = rad_a.value
    fused_16 = tile_size == 16 and cdim <= 4
    placeholder = jnp.zeros((1,), dtype=jnp.float32)
    # The kernel for these tiles only reads the rows, but its gradients still lack the derivatives
    # of the cofactors.
    needs_transforms = fused_16 and not has_grad_rows
    kept = (m2d, rt) if needs_transforms else (placeholder, placeholder)
    if has_rows:
        # The kernel only reads the rows. If the other arrays only take gradients, they are zeros,
        # which XLA would write to the memory first.
        m2d = rt = col = opa = nor = jnp.zeros((1,), dtype=jnp.float32)
    m2d_1d = m2d.reshape(-1)
    rt_1d = rt.reshape(-1)
    col_1d = col.reshape(-1)
    opa_1d = opa.reshape(-1)
    nor_1d = nor.reshape(-1)
    aos_stride = _aos_stride_2dgs(cdim)
    use_aos = (
        has_compact_vis
        or has_rows
        or mask_sh_grad
        or _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, True)
    )
    gid_slot = _aos_gid_slot_2dgs(cdim, aos_stride) if has_compact_vis else None
    packed_1d = (
        rows_1d.value
        if has_rows
        else (
            _pack_aos_2dgs_pallas(
                m2d_1d,
                rt_1d,
                col_1d,
                opa_1d,
                nor_1d,
                m_count=m_count,
                cdim=cdim,
                aos_stride=aos_stride,
                vis_order_1d=vis_ord_v if has_compact_vis else None,
                vis_count_1d=vis_cnt_v if has_compact_vis else None,
                radii_1d=rad_v if has_radii else None,
                gid_slot=gid_slot,
                dep_1d=dep.reshape(-1) if dep_split else None,
            )
            if use_aos
            else jnp.zeros((1,), dtype=jnp.float32)
        )
    )
    total_tiles = n_imgs * tw * th
    use_lpt = (
        tile_size == 16
        and cdim <= 4
        and 256 <= total_tiles <= 32768
        and n_isects >= total_tiles * 64
    )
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
    fwd_out = _forward_2dgs_pallas(
        m2d_1d,
        rt_1d,
        col_1d,
        opa_1d,
        nor_1d,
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
        distloss=distloss,
        has_pair_count=has_pair_count,
        save_bwd_state=True,
        tile_order_1d=tile_order_1d,
        split_max_ckpts=split_max_ckpts,
        split_stride=_BWD_SPLIT_STRIDE,
        compute_aux=compute_aux,
        skip_median=skip_median,
    )
    rgb, alpha, rnor, distort, med, final_t, accum_wz, last_local = fwd_out[:8]
    eff_aux = compute_aux or not (tile_size == 16 and cdim <= 4)
    eff_med = (compute_aux and not skip_median) or not (tile_size == 16 and cdim <= 4)
    z0_f32 = jnp.zeros((), dtype=jnp.float32)
    i32_dummy = jnp.zeros((1,), dtype=jnp.int32)
    to_res = tile_order_1d if tile_order_1d is not None else i32_dummy
    groups = i32_dummy
    if fused_16 and use_aos and n_isects > 0:
        # The pairs, and which pixels the surfel of each pair reaches
        fid_a, groups = fwd_out[-2:]
    if split_max_ckpts > 0:
        ckpt_cnt, ckpt_meta, ckpt_buf, tile_lseg = fwd_out[8:12]
        split_res = (
            rgb,
            rnor,
            distort if distloss else placeholder,
            ckpt_cnt,
            ckpt_meta,
            ckpt_buf,
            tile_lseg,
        )
    else:
        split_res = (
            placeholder,
            placeholder,
            placeholder,
            i32_dummy,
            i32_dummy,
            placeholder,
            i32_dummy,
        )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3)
        if eff_aux
        else jnp.broadcast_to(z0_f32, (n_imgs, height, width, 3)),
        distort.reshape(n_imgs, height, width, 1),
        med.reshape(n_imgs, height, width, 1)
        if eff_med
        else jnp.broadcast_to(z0_f32, (n_imgs, height, width, 1)),
    ), (
        *(kept if use_aos else (m2d, rt)),
        placeholder if use_aos else col,
        placeholder if use_aos else opa,
        placeholder if use_aos else nor,
        packed_1d,
        bg,
        off_a,
        fid_a,
        groups,
        msk_a,
        final_t,
        accum_wz,
        last_local,
        vis_ord_v,
        vis_cnt_v,
        to_res,
        *split_res,
        rad_v if has_zero_radii else i32_dummy,
    )


def _rast2d_pallas_bwd(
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
    distloss,
    absgrad,
    has_pair_count,
    has_compact_vis,
    has_radii,
    has_zero_radii,
    compute_aux,
    skip_median,
    has_rows,
    mask_sh_grad,
    dep_split,
    zero_words,
    has_grad_rows,
    res,
    cotangents,
):
    del has_pair_count, has_radii, skip_median
    (
        m2d,
        rt,
        col,
        opa,
        nor,
        packed_1d,
        bg,
        off_a,
        fid_a,
        groups,
        msk_a,
        final_t,
        accum_wz,
        last_local,
        vis_ord_v,
        vis_cnt_v,
        to_v,
    ) = res[:17]
    split_res = res[17:24]
    zero_rad_v = res[24]
    del vis_ord_v, vis_cnt_v
    total_tiles = n_imgs * tw * th
    use_lpt = (
        tile_size == 16
        and cdim <= 4
        and 256 <= total_tiles <= 32768
        and n_isects >= total_tiles * 64
    )
    aos_stride = _aos_stride_2dgs(cdim)
    gid_slot = _aos_gid_slot_2dgs(cdim, aos_stride) if has_compact_vis else None
    use_aos = (
        has_compact_vis
        or has_rows
        or mask_sh_grad
        or _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, True)
    )
    fused_16 = tile_size == 16 and cdim <= 4
    v_rgb, v_alpha, v_rnor, v_dist, _v_med = cotangents
    SymZero = jax.custom_derivatives.SymbolicZero
    has_normal_grad = not isinstance(v_rnor, SymZero)
    if fused_16 and (not compute_aux) and has_normal_grad:
        raise ValueError("skip_aux_outputs=True requires zero cotangent for rendered normals")
    has_alpha_grad = not isinstance(v_alpha, SymZero)
    eff_distloss = distloss and (not isinstance(v_dist, SymZero))
    n_pix = n_imgs * height * width
    v_rgb_arr = (
        jnp.zeros((n_pix * cdim,), dtype=jnp.float32)
        if isinstance(v_rgb, SymZero)
        else v_rgb.astype(jnp.float32).reshape(-1)
    )
    v_alpha_arr = (
        jnp.zeros((1 if fused_16 else n_pix,), dtype=jnp.float32)
        if not has_alpha_grad
        else v_alpha.astype(jnp.float32).reshape(-1)
    )
    v_rnor_arr = (
        jnp.zeros((1 if fused_16 else n_pix * 3,), dtype=jnp.float32)
        if not has_normal_grad
        else v_rnor.astype(jnp.float32).reshape(-1)
    )
    v_dist_arr = (
        jnp.zeros((1 if (fused_16 or not eff_distloss) else n_pix,), dtype=jnp.float32)
        if not eff_distloss
        else v_dist.astype(jnp.float32).reshape(-1)
    )
    m_alloc = max(m_count, 1)
    col_dim = cdim - 1 if dep_split else cdim
    max_ckpts = _bwd_split_max_ckpts(tile_size, cdim, use_aos, n_isects)
    options = dict(
        n_imgs=n_imgs,
        width=width,
        height=height,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        distloss=eff_distloss,
        absgrad=absgrad,
    )
    if fused_16:
        assert use_aos or m_count * n_isects == 0
        grads = _backward_2dgs_pallas_fused(
            packed_1d,
            off_a,
            fid_a,
            groups,
            bg,
            msk_a,
            final_t,
            accum_wz,
            last_local,
            v_rgb_arr,
            v_alpha_arr,
            v_rnor_arr,
            v_dist_arr,
            m_count=m_alloc,
            aos_stride=aos_stride,
            has_normal_grad=has_normal_grad,
            has_alpha_grad=has_alpha_grad,
            gid_slot=gid_slot,
            tile_order_1d=to_v if use_lpt else None,
            split_state=split_res if max_ckpts > 0 else None,
            split_max_ckpts=max_ckpts,
            split_stride=_BWD_SPLIT_STRIDE,
            ckpt_has_dist=distloss,
            ckpt_has_nor=compute_aux,
            zero_radii_1d=zero_rad_v if has_zero_radii else None,
            zero_words=zero_words,
            mask_sh_grad=mask_sh_grad and use_aos,
            **options,
        )
        rows = grads.rows.reshape(m_alloc, -1)
        gcol = grads.colors.reshape(m_alloc, 3)
        gdep = None
        if dep_split:
            gdep = gcol[:, cdim - 1] if cdim < 4 else rows[:, 11]
        elif cdim == 4:
            gcol = jnp.concatenate([gcol, rows[:, 11:12]], axis=1)
        gcol = gcol[:, :col_dim]
        gden = None if grads.screen is None else grads.screen.reshape(m_alloc, 2)
        if has_grad_rows:
            gm = grt = gnor = gdep = None
        else:
            grt, screen = _from_gradient_rows(
                rows, rt.reshape(-1, 3, 3), m2d.reshape(-1, 2), width, height
            )
            gden = screen if gden is None else gden
            gm, gnor = rows[:, 9:11], rows[:, 12:15] if has_normal_grad else None
        return (
            gm,
            grt,
            gcol,
            gdep,
            grads.opacities.reshape(m_alloc),
            gnor,
            gden,
            rows.reshape(-1) if has_grad_rows else None,
            grads.background,
            *((None,) * 8),
        )
    gm, grt, gcol, gop, gnor, gden, gbg = _backward_2dgs_pallas(
        m2d.reshape(-1),
        rt.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        nor.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        final_t,
        accum_wz,
        last_local,
        v_rgb_arr,
        v_alpha_arr,
        v_rnor_arr,
        v_dist_arr,
        m_count=m_count,
        tile_size=tile_size,
        zero_radii_1d=zero_rad_v if has_zero_radii else None,
        zero_words=zero_words,
        **options,
    )
    return (
        gm.reshape(m_alloc, 2),
        grt.reshape(m_alloc, 3, 3),
        gcol.reshape(m_alloc, col_dim),
        None,
        gop.reshape(m_alloc),
        gnor.reshape(m_alloc, 3),
        gden.reshape(m_alloc, 2),
        None,
        gbg if has_bg else None,
        *((None,) * 8),
    )


_rast2d_pallas_op.defvjp(
    vma_fwd(_rast2d_pallas_fwd), vma_bwd(_rast2d_pallas_bwd), symbolic_zeros=True
)


def rasterize_2dgs_pallas(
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
    pair_count: Array | None = None,
    compact_vis: tuple[Array, Array] | None = None,
    radii: Array | None = None,
    skip_invisible_zero: bool = False,
    skip_aux_outputs: bool = False,
    skip_median: bool = False,
    depth_feature: Array | None = None,
    vis_words: Array | None = None,
    mask_sh_grad: bool = False,
    sh3: tuple[Array, Array, Array, Array] | None = None,
    rows: Array | None = None,
    grad_rows: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Pallas Mosaic GPU 2DGS surfel rasterizer with exact custom_vjp.

    ``depth_feature`` (one value per Gaussian) is rendered as one more channel after
    ``colors``, like ``concatenate([colors, depth_feature[..., None]], -1)``. On the compact
    16x16 AoS path it is packed from its own array and gets its own gradient buffer, which
    avoids materializing the concatenated features and slicing their gradient apart.
    ``vis_words`` (one bit per row of ``radii``, as returned by the projection) lets the
    backward zero fill read one word per 32 rows instead of the radii, which can be ``None`` then.
    ``rows`` are those of ``project_rows_2dgs_pallas``. The first five arguments and
    ``depth_feature`` then only take the gradients.
    ``grad_rows``, zeros for each surfel, take the gradients of all arguments but the colors and
    opacities instead, as ``SurfelGradients.rows``.
    """
    batch_img_shape = isect_offsets.shape[:-2]
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    D = int(colors.shape[-1])
    M = int(opacities.size)
    n_isects = int(flatten_ids.shape[0])
    dep_split = bool(
        depth_feature is not None
        and (compact_vis is not None or rows is not None)
        and n_isects > 0
        and M > 0
        and tile_size == 16
        and 2 <= D + 1 <= 4
    )
    if depth_feature is not None and not dep_split:
        colors = jnp.concatenate([colors, depth_feature[..., None].astype(colors.dtype)], axis=-1)
        D = int(colors.shape[-1])
    D_tot = D + 1 if dep_split else D
    if n_imgs == 0 or image_width == 0 or image_height == 0 or TH == 0 or TW == 0:
        out_hw = (*batch_img_shape, image_height, image_width)
        return (
            jnp.zeros((*out_hw, D_tot), dtype=jnp.float32),
            jnp.zeros((*out_hw, 1), dtype=jnp.float32),
            jnp.zeros((*out_hw, 3), dtype=jnp.float32),
            jnp.zeros((*out_hw, 1), dtype=jnp.float32),
            jnp.zeros((*out_hw, 1), dtype=jnp.float32),
        )

    m2d_flat = means2d.astype(jnp.float32).reshape(-1, 2)
    rt_flat = ray_transforms.astype(jnp.float32).reshape(-1, 3, 3)
    col_flat = colors.astype(jnp.float32).reshape(-1, D)
    opa_flat = opacities.astype(jnp.float32).reshape(-1)
    nor_flat = normals.astype(jnp.float32).reshape(-1, 3)
    den_flat = densify.astype(jnp.float32).reshape(-1, 2)

    m2d_safe = jnp.zeros((1, 2), dtype=jnp.float32) if M == 0 else m2d_flat
    rt_safe = jnp.zeros((1, 3, 3), dtype=jnp.float32) if M == 0 else rt_flat
    col_safe = jnp.zeros((1, D), dtype=jnp.float32) if M == 0 else col_flat
    dep_arg = (
        depth_feature.astype(jnp.float32).reshape(-1)
        if dep_split and depth_feature is not None
        else jnp.zeros((1,), dtype=jnp.float32)
    )
    opa_safe = jnp.zeros((1,), dtype=jnp.float32) if M == 0 else opa_flat
    nor_safe = jnp.zeros((1, 3), dtype=jnp.float32) if M == 0 else nor_flat
    den_safe = jnp.zeros((1, 2), dtype=jnp.float32) if M == 0 else den_flat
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
        else _normalize_backgrounds(
            backgrounds, batch_img_shape, n_imgs, D_tot, jnp.float32
        ).reshape(-1)
    )
    has_mask = masks is not None
    mask_arg = (
        jnp.zeros((1,), dtype=jnp.int8)
        if not has_mask
        else _normalize_tile_masks(masks, batch_img_shape, n_imgs, TH, TW, jnp.int8).reshape(-1)
    )
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )

    has_compact_vis = compact_vis is not None and n_isects > 0 and M > 0
    aos_stride_req = _aos_stride_2dgs(D_tot)
    if mask_sh_grad and (tile_size != 16 or D != 3):
        raise ValueError("mask_sh_grad for 2DGS requires tile_size=16 and 3 color channels")
    if sh3 is not None and not (has_compact_vis and mask_sh_grad and n_imgs == 1 and D == 3):
        raise ValueError(
            "SH3 packing for 2DGS requires compact single-camera RGB with mask_sh_grad"
        )
    if has_compact_vis:
        if tile_size != 16 or D_tot > 4 or _aos_gid_slot_2dgs(D_tot, aos_stride_req) is None:
            raise ValueError("compact_vis for 2DGS requires tile_size=16 and channels in {2, 3, 4}")
        assert compact_vis is not None
        vis_ord_arg = compact_vis[0].astype(jnp.int32).reshape(-1)
        vis_cnt_arg = jnp.asarray(compact_vis[1], dtype=jnp.int32).reshape(1)
    else:
        vis_ord_arg = jnp.zeros((1,), dtype=jnp.int32)
        vis_cnt_arg = jnp.zeros((1,), dtype=jnp.int32)
    if sh3 is not None:
        rows = _pack_aos_2dgs_pallas(
            lax.stop_gradient(m2d_flat.reshape(-1)),
            lax.stop_gradient(rt_flat.reshape(-1)),
            lax.stop_gradient(col_flat.reshape(-1)),
            lax.stop_gradient(opa_flat),
            lax.stop_gradient(nor_flat.reshape(-1)),
            m_count=M,
            cdim=D_tot,
            aos_stride=aos_stride_req,
            vis_order_1d=vis_ord_arg,
            vis_count_1d=vis_cnt_arg,
            gid_slot=_aos_gid_slot_2dgs(D_tot, aos_stride_req),
            dep_1d=lax.stop_gradient(dep_arg) if dep_split else None,
            sh3=lax.stop_gradient(sh3),
        )
    has_rows, has_grad_rows = rows is not None, grad_rows is not None
    if has_grad_rows and (tile_size != 16 or D != 3 or D_tot > 4):
        raise ValueError("grad_rows for 2DGS require tile_size=16 and 3 color channels")
    l2_radii_max = (
        _L2_RADII_SKIP_MAX_BYTES_BLACKWELL if _is_blackwell() else _L2_RADII_SKIP_MAX_BYTES
    )
    has_radii = (
        (not has_compact_vis)
        and (not has_rows)
        and radii is not None
        and M > 0
        and M * aos_stride_req * 4 <= l2_radii_max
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

    rgb, alpha, rnor, distort, med = _rast2d_pallas_op(
        m2d_safe,
        rt_safe,
        col_safe,
        dep_arg,
        opa_safe,
        nor_safe,
        den_safe,
        jnp.zeros((1,), dtype=jnp.float32) if grad_rows is None else grad_rows.reshape(-1),
        bg_arg,
        offsets_1d,
        fids_safe,
        mask_arg,
        pc_arg,
        vis_ord_arg,
        vis_cnt_arg,
        rad_arg,
        jnp.zeros((1,), dtype=jnp.float32) if rows is None else rows.reshape(-1),
        M,
        n_imgs,
        image_width,
        image_height,
        tile_size,
        TW,
        TH,
        n_isects,
        D_tot,
        has_bg,
        has_mask,
        distloss,
        absgrad,
        has_pc,
        has_compact_vis,
        has_radii,
        has_zero_radii,
        not skip_aux_outputs,
        skip_median,
        has_rows,
        mask_sh_grad,
        dep_split,
        zero_words,
        has_grad_rows,
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, D_tot),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
        rnor.reshape(*batch_img_shape, image_height, image_width, 3),
        distort.reshape(*batch_img_shape, image_height, image_width, 1),
        med.reshape(*batch_img_shape, image_height, image_width, 1),
    )
