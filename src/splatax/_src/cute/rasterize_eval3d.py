# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL Eval3D world-space ray-Gaussian rasterizer with AoS cp.async & Split-K bwd."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import Array

from ..kernel_utils import _eval3d_fwd_stride, _should_use_aos_eval3d
from ..numerics import _normalize_backgrounds, _normalize_tile_masks
from ..vma import vary_outputs, vma_bwd, vma_fwd
from ._common import _is_blackwell, _is_hopper_or_newer
from ._rasterize_eval3d_bwd import (
    launch_backward_eval3d,
)
from ._rasterize_eval3d_fwd import (
    _BWD_SPLIT_STRIDE_EVAL3D,
    launch_forward_eval3d,
)
from .rasterize import _lpt_tile_order, _should_use_lpt

_BWD_MAX_CKPTS_CAP_EVAL3D = 16_384
_BWD_SPLIT_MIN_ISECTS_EVAL3D = 16 * _BWD_SPLIT_STRIDE_EVAL3D

# Test hook: False makes the fused kernels walk every staged Gaussian, as before culling.
_CULL_EVAL3D = True


def _bwd_split_ckpts_eval3d(
    tile_size: int,
    cdim: int,
    use_aos: bool,
    pinhole_inline: bool,
    eff_ray_grad: bool,
    n_isects: int,
) -> int:
    """Checkpoint slots for Split-K Eval3D backward (0 = disabled)."""
    stride = _BWD_SPLIT_STRIDE_EVAL3D
    if (
        stride <= 0
        or (not use_aos)
        or tile_size != 16
        or cdim > 4
        or (eff_ray_grad and not pinhole_inline)
        or n_isects < _BWD_SPLIT_MIN_ISECTS_EVAL3D
    ):
        return 0
    return min(n_isects // stride, _BWD_MAX_CKPTS_CAP_EVAL3D)


@functools.lru_cache(maxsize=256)
def _get_eval3d_fwd_call(
    B: int,
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    pinhole_inline: bool,
    has_pair_count: bool,
    save_bwd_state: bool,
    split_ckpts: int = 0,
):
    from cutlass.jax import cutlass_call

    pixels = n_imgs * height * width
    bn_count = B * N
    in_count = n_imgs * N
    use_aos = _should_use_aos_eval3d(tile_size, cdim, bn_count, in_count, n_isects, save_bwd_state)
    fwd_stride = _eval3d_fwd_stride(cdim, use_hit_distance, return_normals) if use_aos else 16
    packed_fwd_elems = in_count * fwd_stride if use_aos else 1
    packed_bwd_elems = bn_count * 16 if (use_aos and save_bwd_state) else 1
    use_lpt = use_aos and _should_use_lpt(tile_size, n_imgs * tw * th, n_isects)
    eff_split = split_ckpts if (use_aos and save_bwd_state) else 0
    n_ck_ch = 1 + cdim + (3 if return_normals else 0)
    ck_buf_elems = eff_split * n_ck_ch * 256 if eff_split > 0 else 1
    lseg_elems = n_imgs * tw * th if eff_split > 0 else 1
    return cutlass_call(
        launch_forward_eval3d,
        compile_key=launch_forward_eval3d,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels * 3 if return_normals else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels if save_bwd_state else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.int32),
            jax.ShapeDtypeStruct((pixels,), jnp.int32),
            jax.ShapeDtypeStruct((packed_fwd_elems,), jnp.float32),
            jax.ShapeDtypeStruct((packed_bwd_elems,), jnp.float32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((max(eff_split, 1) * 2,), jnp.int32),
            jax.ShapeDtypeStruct((ck_buf_elems,), jnp.float32),
            jax.ShapeDtypeStruct((lseg_elems,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_images=n_imgs,
        n_cameras=C,
        n_gauss_per_batch=N,
        width=width,
        height=height,
        tile_size=tile_size,
        tiles_x=tw,
        tiles_y=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        pinhole_inline=pinhole_inline,
        has_pair_count=has_pair_count,
        save_bwd_state=save_bwd_state,
        use_aos=use_aos,
        fwd_stride=fwd_stride,
        use_lpt=use_lpt,
        cull=_CULL_EVAL3D,
        split_ckpts=eff_split,
        split_stride=_BWD_SPLIT_STRIDE_EVAL3D,
    )


@functools.lru_cache(maxsize=256)
def _get_eval3d_bwd_call(
    B: int,
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    pinhole_inline: bool,
    compute_ray_grad: bool,
    has_alpha_grad: bool,
    has_normal_grad: bool,
    split_ckpts: int = 0,
):
    from cutlass.jax import cutlass_call

    bn_alloc = max(B * N, 1)
    in_alloc = max(n_imgs * N, 1)
    pixels = n_imgs * height * width
    ro_alloc = (
        (max(n_imgs * 16, 1) if pinhole_inline else max(pixels * 3, 1)) if compute_ray_grad else 1
    )
    rd_alloc = max(pixels * 3, 1) if (compute_ray_grad and not pinhole_inline) else 1
    use_aos = _should_use_aos_eval3d(tile_size, cdim, B * N, n_imgs * N, n_isects, True)
    fwd_stride = _eval3d_fwd_stride(cdim, use_hit_distance, return_normals) if use_aos else 16
    use_lpt = use_aos and _should_use_lpt(tile_size, n_imgs * tw * th, n_isects)
    eff_split = split_ckpts if use_aos else 0
    return cutlass_call(
        launch_backward_eval3d,
        compile_key=launch_backward_eval3d,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((bn_alloc * 3,), jnp.float32),
            jax.ShapeDtypeStruct((bn_alloc * 4,), jnp.float32),
            jax.ShapeDtypeStruct((bn_alloc * 3,), jnp.float32),
            jax.ShapeDtypeStruct((in_alloc * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((in_alloc,), jnp.float32),
            jax.ShapeDtypeStruct((n_imgs * cdim if has_bg else 1,), jnp.float32),
            jax.ShapeDtypeStruct((ro_alloc,), jnp.float32),
            jax.ShapeDtypeStruct((rd_alloc,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        bn_count=bn_alloc,
        in_count=in_alloc,
        n_images=n_imgs,
        n_cameras=C,
        n_gauss_per_batch=N,
        width=width,
        height=height,
        tile_size=tile_size,
        tiles_x=tw,
        tiles_y=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        pinhole_inline=pinhole_inline,
        use_aos=use_aos,
        fwd_stride=fwd_stride,
        compute_ray_grad=compute_ray_grad,
        has_alpha_grad=has_alpha_grad,
        has_normal_grad=has_normal_grad,
        use_lpt=use_lpt,
        cull=_CULL_EVAL3D,
        split_ckpts=eff_split,
        split_stride=_BWD_SPLIT_STRIDE_EVAL3D,
        use_bw_v8=_is_blackwell(),
        use_red_v4=_is_hopper_or_newer(),
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=tuple(range(13, 31)),
)
@vary_outputs
def _eval3d_cute_op(
    m_bn,
    q_bn,
    s_bn,
    col_in,
    opa_in,
    bg,
    ro_a,
    rd_a,
    rv_a,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    B: int,
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    pinhole_inline: bool,
    has_pair_count: bool,
    compute_ray_grad: bool,
):
    del compute_ray_grad
    use_aos = _should_use_aos_eval3d(tile_size, cdim, B * N, n_imgs * N, n_isects, False)
    order = (
        _lpt_tile_order(off_a, pc_a, n_isects, has_pair_count)
        if (use_aos and _should_use_lpt(tile_size, n_imgs * tw * th, n_isects))
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    fwd = _get_eval3d_fwd_call(
        B,
        n_imgs,
        C,
        N,
        width,
        height,
        tile_size,
        tw,
        th,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        pinhole_inline,
        has_pair_count,
        False,
        0,
    )
    rgb, alpha, rnor, _, last_local, cnt, *_ = fwd(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        order,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3) if return_normals else rnor,
        last_local,
        cnt,
    )


def _eval3d_cute_fwd(
    m_bn,
    q_bn,
    s_bn,
    col_in,
    opa_in,
    bg,
    ro_a,
    rd_a,
    rv_a,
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
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    use_hit_distance,
    return_normals,
    pinhole_inline,
    has_pair_count,
    compute_ray_grad,
):
    ro_pert = bool(ro_a.perturbed)
    rd_pert = bool(rd_a.perturbed)
    eff_ray_grad = bool(compute_ray_grad) and (ro_pert or rd_pert)
    m_bn = m_bn.value
    q_bn = q_bn.value
    s_bn = s_bn.value
    col_in = col_in.value
    opa_in = opa_in.value
    bg = bg.value
    ro_a = ro_a.value
    rd_a = rd_a.value
    rv_a = rv_a.value
    off_a = off_a.value
    fid_a = fid_a.value
    msk_a = msk_a.value
    pc_a = pc_a.value
    use_aos = _should_use_aos_eval3d(tile_size, cdim, B * N, n_imgs * N, n_isects, True)
    split_ckpts = _bwd_split_ckpts_eval3d(
        tile_size, cdim, use_aos, pinhole_inline, eff_ray_grad, n_isects
    )
    order = (
        _lpt_tile_order(off_a, pc_a, n_isects, has_pair_count)
        if (use_aos and _should_use_lpt(tile_size, n_imgs * tw * th, n_isects))
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    fwd = _get_eval3d_fwd_call(
        B,
        n_imgs,
        C,
        N,
        width,
        height,
        tile_size,
        tw,
        th,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        pinhole_inline,
        has_pair_count,
        True,
        split_ckpts,
    )
    (
        rgb,
        alpha,
        rnor,
        final_t,
        last_local,
        cnt,
        packed_fwd,
        packed_bwd,
        ckpt_cnt,
        ckpt_meta,
        ckpt_buf,
        tile_lseg,
    ) = fwd(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        order,
    )
    dummy1 = jnp.zeros((1,), dtype=jnp.float32)
    dummy_i = jnp.zeros((1,), dtype=jnp.int32)
    if use_aos:
        saved_soa = (dummy1, dummy1, dummy1, dummy1, dummy1)
    else:
        saved_soa = (m_bn, q_bn, s_bn, col_in, opa_in)
        packed_fwd = dummy1
        packed_bwd = dummy1
    if split_ckpts > 0:
        split_res = (
            rgb,
            rnor if return_normals else dummy1,
            ckpt_cnt,
            ckpt_meta,
            ckpt_buf,
            tile_lseg,
        )
    else:
        split_res = (dummy1, dummy1, dummy_i, dummy_i, dummy1, dummy_i)
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3) if return_normals else rnor,
        last_local,
        cnt,
    ), (
        *saved_soa,
        packed_fwd,
        packed_bwd,
        bg,
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
        order,
        *split_res,
        () if ro_pert else None,
        () if rd_pert else None,
    )


def _eval3d_cute_bwd(
    B,
    n_imgs,
    C,
    N,
    width,
    height,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    use_hit_distance,
    return_normals,
    pinhole_inline,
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
        packed_fwd,
        packed_bwd,
        bg,
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
        order,
        rgb_out,
        nor_out,
        ckpt_cnt,
        ckpt_meta,
        ckpt_buf,
        tile_lseg,
        ro_pert_flag,
        rd_pert_flag,
    ) = res
    ro_pert = ro_pert_flag is not None
    rd_pert = rd_pert_flag is not None
    eff_ray_grad = bool(compute_ray_grad) and (ro_pert or rd_pert)
    v_rgb, v_alpha, v_rnor, _, _ = cotangents
    SymZero = jax.custom_derivatives.SymbolicZero
    has_alpha_grad = not isinstance(v_alpha, SymZero)
    has_normal_grad = return_normals and (not isinstance(v_rnor, SymZero))
    pixels = n_imgs * height * width
    use_aos = _should_use_aos_eval3d(tile_size, cdim, B * N, n_imgs * N, n_isects, True)
    split_ckpts = _bwd_split_ckpts_eval3d(
        tile_size, cdim, use_aos, pinhole_inline, eff_ray_grad, n_isects
    )
    v_rgb_arr = (
        jnp.zeros((pixels * cdim,), dtype=jnp.float32)
        if isinstance(v_rgb, SymZero)
        else v_rgb.astype(jnp.float32).reshape(-1)
    )
    v_alpha_arr = (
        jnp.zeros((1 if use_aos else pixels,), dtype=jnp.float32)
        if not has_alpha_grad
        else v_alpha.astype(jnp.float32).reshape(-1)
    )
    v_rnor_arr = (
        jnp.zeros((1 if (use_aos or not return_normals) else pixels * 3,), dtype=jnp.float32)
        if not has_normal_grad
        else v_rnor.astype(jnp.float32).reshape(-1)
    )
    bwd = _get_eval3d_bwd_call(
        B,
        n_imgs,
        C,
        N,
        width,
        height,
        tile_size,
        tw,
        th,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        pinhole_inline,
        eff_ray_grad,
        has_alpha_grad,
        has_normal_grad,
        split_ckpts,
    )
    gm, gq, gs, gcol, gop, gbg, gro, grd = bwd(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        packed_fwd,
        packed_bwd,
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        bg,
        msk_a,
        final_t,
        last_local,
        v_rgb_arr,
        v_alpha_arr,
        v_rnor_arr,
        order,
        ckpt_cnt,
        ckpt_meta,
        ckpt_buf,
        tile_lseg,
        rgb_out,
        nor_out,
    )
    if eff_ray_grad:
        g_ro_out = gro[: ro_a.size] if ro_pert else None
        g_rd_out = (
            (jnp.zeros_like(rd_a) if pinhole_inline else grd[: rd_a.size]) if rd_pert else None
        )
    else:
        g_ro_out = jnp.zeros_like(ro_a) if ro_pert else None
        g_rd_out = jnp.zeros_like(rd_a) if rd_pert else None
    return (
        gm[: B * N * 3].reshape(B, N, 3),
        gq[: B * N * 4].reshape(B, N, 4),
        gs[: B * N * 3].reshape(B, N, 3),
        gcol[: n_imgs * N * cdim].reshape(n_imgs * N, cdim),
        gop[: n_imgs * N],
        gbg if has_bg else jnp.zeros_like(bg),
        g_ro_out,
        g_rd_out,
        None,
        None,
        None,
        None,
        None,
    )


_eval3d_cute_op.defvjp(vma_fwd(_eval3d_cute_fwd), vma_bwd(_eval3d_cute_bwd), symbolic_zeros=True)


def rasterize_eval3d_cute(
    means: Array,
    quats: Array,
    scales: Array,
    colors: Array,
    opacities: Array,
    ray_o: Array | None,
    ray_d: Array | None,
    ray_valid: Array | None,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    use_hit_distance: bool = False,
    return_normals: bool = False,
    return_sample_counts: bool = False,
    return_last_ids: bool = True,
    pinhole_cam: Array | None = None,
    *,
    pair_count: Array | None = None,
    compute_ray_grad: bool = True,
) -> tuple[Array, Array, Array | None, Array | None, Array | None]:
    """CuTe GPU Eval3D rasterizer with AoS cp.async, ray-box cull, Split-K bwd, and exact VJP."""
    if tile_size > 16:
        raise ValueError(f"rasterize_eval3d_cute supports tile_size <= 16, got {tile_size}")
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(isect_offsets.shape[-3])
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = B * C
    D = int(colors.shape[-1])
    n_isects = int(flatten_ids.shape[0])
    out_shape = (*batch_shape, C, image_height, image_width)
    if n_imgs == 0 or image_width == 0 or image_height == 0 or TH == 0 or TW == 0:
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
    pinhole_inline = pinhole_cam is not None
    if pinhole_inline:
        ro_raw = pinhole_cam.astype(jnp.float32).reshape(-1)
        ro_1d = ro_raw if compute_ray_grad else jax.lax.stop_gradient(ro_raw)
        rd_1d = jnp.zeros((1,), dtype=jnp.float32)
        rv_1d = jnp.zeros((1,), dtype=jnp.int8)
    else:
        assert ray_o is not None and ray_d is not None and ray_valid is not None
        ro_raw = (
            jnp.broadcast_to(ray_o, (n_imgs, image_height, image_width, 3))
            .astype(jnp.float32)
            .reshape(-1)
        )
        rd_raw = (
            jnp.broadcast_to(ray_d, (n_imgs, image_height, image_width, 3))
            .astype(jnp.float32)
            .reshape(-1)
        )
        ro_1d = ro_raw if compute_ray_grad else jax.lax.stop_gradient(ro_raw)
        rd_1d = rd_raw if compute_ray_grad else jax.lax.stop_gradient(rd_raw)
        rv_1d = jax.lax.stop_gradient(
            jnp.broadcast_to(ray_valid, (n_imgs, image_height, image_width))
            .astype(jnp.int8)
            .reshape(-1)
        )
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

    rgb, alpha, rnor, last_local, cnt = _eval3d_cute_op(
        means_bn,
        quats_bn,
        scales_bn,
        colors_in,
        opas_in,
        bg_arg,
        ro_1d,
        rd_1d,
        rv_1d,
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
        tile_size,
        TW,
        TH,
        n_isects,
        D,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        pinhole_inline,
        has_pc,
        bool(compute_ray_grad),
    )
    out_shape = (*batch_shape, C, image_height, image_width)
    return (
        rgb.reshape(*out_shape, D),
        alpha.reshape(*out_shape, 1),
        last_local.reshape(*out_shape) if return_last_ids else None,
        cnt.reshape(*out_shape) if return_sample_counts else None,
        rnor.reshape(*out_shape, 3) if return_normals else None,
    )
