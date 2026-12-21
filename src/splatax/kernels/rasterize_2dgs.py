# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL 2DGS tile-sorted forward & backward surfel rasterizer with AoS cp.async."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import Array

from .._backend_utils import _should_use_aos_2dgs
from .._math import (
    _normalize_backgrounds,
    _normalize_tile_masks,
)
from ..pallas._vma import (
    vary_outputs,
    vma_bwd,
    vma_fwd,
)
from ._rasterize_2dgs_bwd import (
    _backward_2dgs_fused_kernel as _backward_2dgs_fused_kernel,
    _backward_2dgs_kernel as _backward_2dgs_kernel,
    _zero_2dgs_grads_kernel as _zero_2dgs_grads_kernel,
    _zero_2dgs_grads_vis_kernel as _zero_2dgs_grads_vis_kernel,
    launch_backward_2dgs as launch_backward_2dgs,
)
from ._rasterize_2dgs_fwd import (
    _BWD_SPLIT_STRIDE_2DGS as _BWD_SPLIT_STRIDE_2DGS,
    _CULL2D_S2_ABS as _CULL2D_S2_ABS,
    _CULL2D_S2_REL as _CULL2D_S2_REL,
    _CULL2D_Z_REL as _CULL2D_Z_REL,
    _2dgs_edge_misses as _2dgs_edge_misses,
    _2dgs_plane_bound as _2dgs_plane_bound,
    _2dgs_reaches_rect_vals as _2dgs_reaches_rect_vals,
    _aos_m_to_cofactors_inplace_v4 as _aos_m_to_cofactors_inplace_v4,
    _clamp0 as _clamp0,
    _compute_cofactors_to_smem_v4 as _compute_cofactors_to_smem_v4,
    _forward_2dgs_fused_256_kernel as _forward_2dgs_fused_256_kernel,
    _forward_2dgs_kernel as _forward_2dgs_kernel,
    _pack_aos_2dgs_kernel as _pack_aos_2dgs_kernel,
    _zero_i32_one_kernel as _zero_i32_one_kernel,
    launch_forward_2dgs as launch_forward_2dgs,
)
from .rasterize import (
    _lpt_tile_order,
    _should_use_lpt,
)

_BWD_MAX_CKPTS_CAP_2DGS = 16_384


_BWD_SPLIT_MIN_ISECTS_2DGS = 16 * _BWD_SPLIT_STRIDE_2DGS


def _bwd_split_ckpts_2dgs(tile_size: int, cdim: int, use_aos: bool, n_isects: int) -> int:
    """Checkpoint slots for Split-K 2DGS backward (0 = disabled)."""
    stride = _BWD_SPLIT_STRIDE_2DGS
    if (
        stride <= 0
        or (not use_aos)
        or tile_size != 16
        or cdim > 4
        or n_isects < _BWD_SPLIT_MIN_ISECTS_2DGS
    ):
        return 0
    return min(n_isects // stride, _BWD_MAX_CKPTS_CAP_2DGS)


def _aos_gid_slot_2dgs(cdim: int, aos_stride: int) -> int:
    """Free padding slot inside a 2DGS AoS record used to store the original surfel index."""
    return aos_stride - 1 if 15 + cdim < aos_stride else -1


def _use_lpt_2dgs(
    tile_size: int, n_tiles: int, cdim: int, m_count: int, n_isects: int, save_bwd_state: bool
) -> bool:
    """Longest-first tile order for the fused AoS kernels (see `_should_use_lpt`)."""
    return _should_use_aos_2dgs(
        tile_size, cdim, m_count, n_isects, save_bwd_state
    ) and _should_use_lpt(tile_size, n_tiles, n_isects)


# Test hook: False makes the fused kernels walk every staged surfel, as before culling.
_CULL_2DGS = True


@functools.lru_cache(maxsize=256)
def _get_rast2d_fwd_call(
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
    has_pair_count: bool,
    save_bwd_state: bool,
    has_dep_split: bool = False,
    has_compact_vis: bool = False,
    has_radii: bool = False,
    compute_aux: bool = True,
    skip_median: bool = False,
    split_ckpts: int = 0,
):
    from cutlass.jax import cutlass_call

    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    use_aos = (
        has_compact_vis
        or has_dep_split
        or _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, save_bwd_state)
    )
    eff_aux = compute_aux or (not use_aos)
    eff_med = (compute_aux and not skip_median) or (not use_aos)
    aos_stride = 16 if cdim == 1 else 20
    gid_slot = _aos_gid_slot_2dgs(cdim, aos_stride) if has_compact_vis else -1
    packed_elems = max(m_count, 1) * aos_stride if use_aos else 1
    use_lpt = use_aos and _should_use_lpt(tile_size, n_imgs * tw * th, n_isects)
    eff_split = split_ckpts if (use_aos and save_bwd_state) else 0
    n_ck_ch = 1 + cdim + (3 if eff_aux else 0) + (1 if distloss else 0)
    ck_buf_elems = eff_split * n_ck_ch * 256 if eff_split > 0 else 1
    lseg_elems = n_imgs * tw * th if eff_split > 0 else 1
    return cutlass_call(
        launch_forward_2dgs,
        compile_key=launch_forward_2dgs,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels * 3 if eff_aux else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels if eff_med else 1,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.int32),
            jax.ShapeDtypeStruct((packed_elems,), jnp.float32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((max(eff_split, 1) * 2,), jnp.int32),
            jax.ShapeDtypeStruct((ck_buf_elems,), jnp.float32),
            jax.ShapeDtypeStruct((lseg_elems,), jnp.int32),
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
        distloss=distloss,
        has_pair_count=has_pair_count,
        save_bwd_state=save_bwd_state,
        use_aos=use_aos,
        aos_stride=aos_stride,
        use_lpt=use_lpt,
        cull=_CULL_2DGS,
        has_dep_split=has_dep_split,
        has_compact_vis=has_compact_vis,
        has_radii=has_radii,
        gid_slot=gid_slot,
        compute_aux=eff_aux,
        compute_median=eff_med,
        split_ckpts=eff_split,
        split_stride=_BWD_SPLIT_STRIDE_2DGS,
    )


@functools.lru_cache(maxsize=256)
def _get_rast2d_bwd_call(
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
    has_normal_grad: bool = True,
    has_alpha_grad: bool = True,
    has_dep_split: bool = False,
    has_compact_vis: bool = False,
    skip_invisible_zero: bool = False,
    has_vis_words: bool = False,
    split_ckpts: int = 0,
    ckpt_has_nor: bool = True,
    ckpt_has_dist: bool = False,
):
    from cutlass.jax import cutlass_call

    m_alloc = max(m_count, 1)
    col_dim = cdim - 1 if has_dep_split else cdim
    use_aos = (
        has_compact_vis
        or has_dep_split
        or _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, True)
    )
    aos_stride = 16 if cdim == 1 else 20
    gid_slot = _aos_gid_slot_2dgs(cdim, aos_stride) if has_compact_vis else -1
    use_lpt = use_aos and _should_use_lpt(tile_size, n_imgs * tw * th, n_isects)
    eff_split = split_ckpts if use_aos else 0
    return cutlass_call(
        launch_backward_2dgs,
        compile_key=launch_backward_2dgs,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((m_alloc * 2,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 9,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * col_dim,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 3,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 2,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc if has_dep_split else 1,), jnp.float32),
            jax.ShapeDtypeStruct((n_imgs * cdim if has_bg else 1,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_gauss=m_alloc if m_count > 0 else 0,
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
        distloss=distloss,
        absgrad=absgrad,
        use_aos=use_aos,
        aos_stride=aos_stride,
        has_normal_grad=has_normal_grad,
        has_alpha_grad=has_alpha_grad,
        use_lpt=use_lpt,
        cull=_CULL_2DGS,
        has_compact_vis=has_compact_vis,
        gid_slot=gid_slot,
        has_dep_split=has_dep_split,
        skip_invisible_zero=skip_invisible_zero,
        has_vis_words=has_vis_words,
        split_ckpts=eff_split,
        split_stride=_BWD_SPLIT_STRIDE_2DGS,
        ckpt_has_nor=ckpt_has_nor,
        ckpt_has_dist=ckpt_has_dist,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=tuple(range(15, 36)),
)
@vary_outputs
def _rast2d_cute_op(
    m2d,
    rt,
    col,
    opa,
    nor,
    den,
    dep_f,
    bg,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    vis_ids_a,
    vis_cnt_a,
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
    distloss: bool,
    absgrad: bool,
    has_pair_count: bool,
    has_dep_split: bool,
    has_compact_vis: bool,
    has_radii: bool,
    skip_invisible_zero: bool,
    has_vis_words: bool,
    compute_aux: bool,
    skip_median: bool,
):
    del den, absgrad, skip_invisible_zero, has_vis_words
    fwd = _get_rast2d_fwd_call(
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
        has_pair_count,
        False,
        has_dep_split,
        has_compact_vis,
        has_radii,
        compute_aux,
        skip_median,
        0,
    )
    use_aos = (
        has_compact_vis
        or has_dep_split
        or _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, False)
    )
    eff_aux = compute_aux or (not use_aos)
    eff_med = (compute_aux and not skip_median) or (not use_aos)
    order = (
        _lpt_tile_order(off_a, pc_a, n_isects, has_pair_count)
        if (use_aos and _should_use_lpt(tile_size, n_imgs * tw * th, n_isects))
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    rgb, alpha, rnor, distort, med, *_ = fwd(
        m2d.reshape(-1),
        rt.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        nor.reshape(-1),
        dep_f.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        order,
        vis_ids_a,
        vis_cnt_a,
        rad_a,
    )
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


def _rast2d_cute_fwd(
    m2d,
    rt,
    col,
    opa,
    nor,
    den,
    dep_f,
    bg,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    vis_ids_a,
    vis_cnt_a,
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
    distloss,
    absgrad,
    has_pair_count,
    has_dep_split,
    has_compact_vis,
    has_radii,
    skip_invisible_zero,
    has_vis_words,
    compute_aux,
    skip_median,
):
    del den, absgrad, skip_invisible_zero, has_vis_words
    m2d = m2d.value
    rt = rt.value
    col = col.value
    opa = opa.value
    nor = nor.value
    dep_f = dep_f.value
    bg = bg.value
    off_a = off_a.value
    fid_a = fid_a.value
    msk_a = msk_a.value
    pc_a = pc_a.value
    vis_ids_a = vis_ids_a.value
    vis_cnt_a = vis_cnt_a.value
    rad_a = rad_a.value
    use_aos = (
        has_compact_vis
        or has_dep_split
        or _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, True)
    )
    eff_aux = compute_aux or (not use_aos)
    eff_med = (compute_aux and not skip_median) or (not use_aos)
    split_ckpts = _bwd_split_ckpts_2dgs(tile_size, cdim, use_aos, n_isects)
    fwd = _get_rast2d_fwd_call(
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
        has_pair_count,
        True,
        has_dep_split,
        has_compact_vis,
        has_radii,
        compute_aux,
        skip_median,
        split_ckpts,
    )
    order = (
        _lpt_tile_order(off_a, pc_a, n_isects, has_pair_count)
        if (use_aos and _should_use_lpt(tile_size, n_imgs * tw * th, n_isects))
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    (
        rgb,
        alpha,
        rnor,
        distort,
        med,
        final_t,
        accum_wz,
        last_local,
        packed_attrs,
        ckpt_cnt,
        ckpt_meta,
        ckpt_buf,
        tile_lseg,
    ) = fwd(
        m2d.reshape(-1),
        rt.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        nor.reshape(-1),
        dep_f.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        order,
        vis_ids_a,
        vis_cnt_a,
        rad_a,
    )
    dummy1 = jnp.zeros((1,), dtype=jnp.float32)
    dummy_i = jnp.zeros((1,), dtype=jnp.int32)
    if use_aos:
        saved_soa = (dummy1, dummy1, dummy1, dummy1, dummy1)
    else:
        saved_soa = (m2d, rt, col, opa, nor)
        packed_attrs = dummy1
    if split_ckpts > 0:
        split_res = (
            rgb,
            rnor,
            distort if distloss else dummy1,
            ckpt_cnt,
            ckpt_meta,
            ckpt_buf,
            tile_lseg,
        )
    else:
        split_res = (dummy1, dummy1, dummy1, dummy_i, dummy_i, dummy1, dummy_i)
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
    ), (
        *saved_soa,
        packed_attrs,
        bg,
        off_a,
        fid_a,
        msk_a,
        final_t,
        accum_wz,
        last_local,
        order,
        rad_a,
        *split_res,
    )


def _rast2d_cute_bwd(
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
    has_dep_split,
    has_compact_vis,
    has_radii,
    skip_invisible_zero,
    has_vis_words,
    compute_aux,
    skip_median,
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
        packed_attrs,
        bg,
        off_a,
        fid_a,
        msk_a,
        final_t,
        accum_wz,
        last_local,
        order,
        rad_a,
        rgb_out,
        nor_out,
        dist_out,
        ckpt_cnt,
        ckpt_meta,
        ckpt_buf,
        tile_lseg,
    ) = res
    v_rgb, v_alpha, v_rnor, v_dist, _v_med = cotangents
    SymZero = jax.custom_derivatives.SymbolicZero
    use_aos = (
        has_compact_vis
        or has_dep_split
        or _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, True)
    )
    eff_aux = compute_aux or (not use_aos)
    has_normal_grad = eff_aux and (not isinstance(v_rnor, SymZero))
    has_alpha_grad = not isinstance(v_alpha, SymZero)
    eff_distloss = distloss and (not isinstance(v_dist, SymZero))
    n_pix = n_imgs * height * width
    v_rgb_arr = (
        jnp.zeros((n_pix * cdim,), dtype=jnp.float32)
        if isinstance(v_rgb, SymZero)
        else v_rgb.astype(jnp.float32).reshape(-1)
    )
    v_alpha_arr = (
        jnp.zeros((1 if use_aos else n_pix,), dtype=jnp.float32)
        if not has_alpha_grad
        else v_alpha.astype(jnp.float32).reshape(-1)
    )
    v_rnor_arr = (
        jnp.zeros((1 if use_aos else n_pix * 3,), dtype=jnp.float32)
        if not has_normal_grad
        else v_rnor.astype(jnp.float32).reshape(-1)
    )
    v_dist_arr = (
        jnp.zeros((1 if (use_aos or not eff_distloss) else n_pix,), dtype=jnp.float32)
        if not eff_distloss
        else v_dist.astype(jnp.float32).reshape(-1)
    )
    m_alloc = max(m_count, 1)
    col_dim = cdim - 1 if has_dep_split else cdim
    split_ckpts = _bwd_split_ckpts_2dgs(tile_size, cdim, use_aos, n_isects)
    bwd = _get_rast2d_bwd_call(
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
        eff_distloss,
        absgrad,
        has_normal_grad,
        has_alpha_grad,
        has_dep_split,
        has_compact_vis,
        skip_invisible_zero,
        has_vis_words,
        split_ckpts,
        eff_aux,
        distloss,
    )
    gm, grt, gcol, gop, gnor, gden, gdep, gbg = bwd(
        m2d.reshape(-1),
        rt.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        nor.reshape(-1),
        packed_attrs,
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
        order,
        rad_a,
        ckpt_cnt,
        ckpt_meta,
        ckpt_buf,
        tile_lseg,
        rgb_out,
        nor_out,
        dist_out,
    )
    return (
        gm.reshape(m_alloc, 2),
        grt.reshape(m_alloc, 3, 3),
        gcol.reshape(m_alloc, col_dim),
        gop.reshape(m_alloc),
        gnor.reshape(m_alloc, 3),
        gden.reshape(m_alloc, 2),
        gdep.reshape(m_alloc) if has_dep_split else jnp.zeros((1,), dtype=jnp.float32),
        gbg if has_bg else jnp.zeros_like(bg),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_rast2d_cute_op.defvjp(vma_fwd(_rast2d_cute_fwd), vma_bwd(_rast2d_cute_bwd), symbolic_zeros=True)


def rasterize_2dgs_cute(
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
) -> tuple[Array, Array, Array, Array, Array]:
    """CuTe GPU 2DGS rasterizer with SMEM batching, compact AoS, Split-K bwd, and exact VJP."""
    batch_img_shape = isect_offsets.shape[:-2]
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    M = int(opacities.size)
    n_isects = int(flatten_ids.shape[0])
    D_in = int(colors.shape[-1])
    D = D_in + (0 if depth_feature is None else 1)
    if n_imgs == 0 or image_width == 0 or image_height == 0 or TH == 0 or TW == 0:
        out_hw = (*batch_img_shape, image_height, image_width)
        return (
            jnp.zeros((*out_hw, D), dtype=jnp.float32),
            jnp.zeros((*out_hw, 1), dtype=jnp.float32),
            jnp.zeros((*out_hw, 3), dtype=jnp.float32),
            jnp.zeros((*out_hw, 1), dtype=jnp.float32),
            jnp.zeros((*out_hw, 1), dtype=jnp.float32),
        )

    can_dep_split = (
        depth_feature is not None and tile_size == 16 and D <= 4 and M > 0 and n_isects > 0
    )
    if depth_feature is not None and not can_dep_split:
        colors = jnp.concatenate(
            [colors, jnp.asarray(depth_feature)[..., None].astype(colors.dtype)], axis=-1
        )
        depth_feature = None
        D_in = D

    m2d_flat = means2d.astype(jnp.float32).reshape(-1, 2)
    rt_flat = ray_transforms.astype(jnp.float32).reshape(-1, 3, 3)
    col_flat = colors.astype(jnp.float32).reshape(-1, D_in)
    opa_flat = opacities.astype(jnp.float32).reshape(-1)
    nor_flat = normals.astype(jnp.float32).reshape(-1, 3)
    den_flat = densify.astype(jnp.float32).reshape(-1, 2)

    m2d_safe = jnp.zeros((1, 2), dtype=jnp.float32) if M == 0 else m2d_flat
    rt_safe = jnp.zeros((1, 3, 3), dtype=jnp.float32) if M == 0 else rt_flat
    col_safe = jnp.zeros((1, D_in), dtype=jnp.float32) if M == 0 else col_flat
    opa_safe = jnp.zeros((1,), dtype=jnp.float32) if M == 0 else opa_flat
    nor_safe = jnp.zeros((1, 3), dtype=jnp.float32) if M == 0 else nor_flat
    den_safe = jnp.zeros((1, 2), dtype=jnp.float32) if M == 0 else den_flat
    dep_safe = (
        depth_feature.astype(jnp.float32).reshape(-1)
        if (can_dep_split and depth_feature is not None)
        else jnp.zeros((1,), dtype=jnp.float32)
    )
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
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )

    aos_stride = 16 if D == 1 else 20
    has_compact_vis = (
        compact_vis is not None
        and tile_size == 16
        and _aos_gid_slot_2dgs(D, aos_stride) >= 0
        and M > 0
        and n_isects > 0
    )
    if has_compact_vis:
        assert compact_vis is not None
        vis_ids_arg = compact_vis[0].astype(jnp.int32).reshape(-1)
        vis_cnt_arg = jnp.asarray(compact_vis[1], dtype=jnp.int32).reshape(1)
    else:
        vis_ids_arg = jnp.zeros((1,), dtype=jnp.int32)
        vis_cnt_arg = jnp.zeros((1,), dtype=jnp.int32)

    has_vis_words = (
        skip_invisible_zero
        and vis_words is not None
        and M > 0
        and int(vis_words.size) == (M + 31) // 32
    )
    has_radii_arr = radii is not None and M > 0 and int(radii.size) == M * 2
    eff_skip_inv_zero = bool(skip_invisible_zero and (has_vis_words or has_radii_arr))
    if has_vis_words:
        assert vis_words is not None
        rad_arg = vis_words.astype(jnp.int32).reshape(-1)
        has_radii_pack = False
    elif has_radii_arr:
        assert radii is not None
        rad_arg = radii.astype(jnp.int32).reshape(-1)
        has_radii_pack = not has_compact_vis
    else:
        rad_arg = jnp.zeros((1,), dtype=jnp.int32)
        has_radii_pack = False

    rgb, alpha, rnor, distort, med = _rast2d_cute_op(
        m2d_safe,
        rt_safe,
        col_safe,
        opa_safe,
        nor_safe,
        den_safe,
        dep_safe,
        bg_arg,
        offsets_1d,
        fids_safe,
        mask_arg,
        pc_arg,
        vis_ids_arg,
        vis_cnt_arg,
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
        distloss,
        absgrad,
        has_pc,
        can_dep_split,
        has_compact_vis,
        has_radii_pack,
        eff_skip_inv_zero,
        has_vis_words,
        not skip_aux_outputs,
        skip_median,
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, D),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
        rnor.reshape(*batch_img_shape, image_height, image_width, 3),
        distort.reshape(*batch_img_shape, image_height, image_width, 1),
        med.reshape(*batch_img_shape, image_height, image_width, 1),
    )


__all__ = ["rasterize_2dgs_cute"]
