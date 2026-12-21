# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU Eval3D world-space ray-Gaussian forward & analytical backward rasterizer."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import (
    Array,
)

from .._backend_utils import (
    _eval3d_fwd_stride,
    _should_use_aos_eval3d,
)
from .._math import (
    _normalize_backgrounds,
    _normalize_tile_masks,
)
from ._mgpu import mgpu_build_tile_order_lpt
from ._rasterize_eval3d_aux import (
    _BWD_CHUNK_EVAL3D as _BWD_CHUNK_EVAL3D,
    _BWD_SPLIT_STRIDE as _BWD_SPLIT_STRIDE,
    _CULL3D_REL as _CULL3D_REL,
    _CULL3D_S2_ABS as _CULL3D_S2_ABS,
    _CULL3D_S2_REL as _CULL3D_S2_REL,
    _FWD_CHUNK_EVAL3D as _FWD_CHUNK_EVAL3D,
    _FWD_FUSED_SOA_CHUNK_EVAL3D as _FWD_FUSED_SOA_CHUNK_EVAL3D,
    _NEG_HALF_LOG2E as _NEG_HALF_LOG2E,
    _load_rays as _load_rays,
    _mlir_eval3d_reaches_box as _mlir_eval3d_reaches_box,
    _mlir_warp_box as _mlir_warp_box,
    _pack_aos_eval3d_pallas as _pack_aos_eval3d_pallas,
    _quat_to_rot as _quat_to_rot,
)
from ._rasterize_eval3d_fused_bwd import (
    _backward_eval3d_pallas_fused as _backward_eval3d_pallas_fused,
)
from ._rasterize_eval3d_fused_fwd import (
    _forward_eval3d_pallas_fused as _forward_eval3d_pallas_fused,
)
from ._rasterize_eval3d_generic_bwd import (
    _backward_eval3d_pallas as _backward_eval3d_pallas,
    _backward_eval3d_ray_grads_pallas as _backward_eval3d_ray_grads_pallas,
)
from ._rasterize_eval3d_generic_fwd import (
    _forward_eval3d_pallas as _forward_eval3d_pallas,
)
from ._splitk import _compute_bwd_split_max_ckpts
from ._vma import (
    vary_outputs,
    vma_bwd,
    vma_fwd,
)

# Test hook: False makes the fused kernels visit every Gaussian of each chunk, as before culling.
_CULL_EVAL3D: bool = True


_BWD_MAX_CKPTS_CAP: int = 16_384


def _bwd_split_max_ckpts(
    tile_size: int,
    cdim: int,
    use_aos: bool,
    pinhole_inline: bool,
    compute_ray_grad: bool,
    n_isects: int,
) -> int:
    """Return bounded interior checkpoint capacity for Split-K Eval3D backward (0 = disabled)."""
    return _compute_bwd_split_max_ckpts(
        stride=_BWD_SPLIT_STRIDE,
        max_ckpts_cap=_BWD_MAX_CKPTS_CAP,
        min_pairs_mult=32,
        tile_size=tile_size,
        cdim=cdim,
        use_aos=use_aos,
        n_isects=n_isects,
        disabled=compute_ray_grad and not pinhole_inline,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30),
)
@vary_outputs
def _eval3d_pallas_op(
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
    fwd_stride = _eval3d_fwd_stride(cdim, use_hit_distance, return_normals)
    use_aos = _should_use_aos_eval3d(tile_size, cdim, B * N, n_imgs * N, n_isects, False)
    if use_aos:
        packed_fwd, _ = _pack_aos_eval3d_pallas(
            m_bn.reshape(-1),
            q_bn.reshape(-1),
            s_bn.reshape(-1),
            col_in.reshape(-1),
            opa_in.reshape(-1),
            ro_a,
            bn_count=B * N,
            in_count=n_imgs * N,
            C=C,
            N=N,
            cdim=cdim,
            use_hit_distance=use_hit_distance,
            return_normals=return_normals,
            pinhole_inline=pinhole_inline,
            save_bwd_state=False,
            fwd_stride=fwd_stride,
        )
    else:
        packed_fwd = jnp.zeros((1,), dtype=jnp.float32)
    total_tiles = n_imgs * tw * th
    use_lpt_fwd = (
        tile_size == 16
        and cdim <= 4
        and 4096 <= total_tiles <= 32768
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
    rgb, alpha, rnor, _, last_local, cnt = _forward_eval3d_pallas(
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
        n_imgs=n_imgs,
        C=C,
        N=N,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        pinhole_inline=pinhole_inline,
        has_pair_count=has_pair_count,
        save_bwd_state=False,
        packed_fwd_1d=packed_fwd,
        use_aos=use_aos,
        fwd_stride=fwd_stride,
        tile_order_1d=tile_order_1d,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3) if return_normals else rnor,
        last_local,
        cnt,
    )


def _eval3d_pallas_fwd(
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
    fwd_stride = _eval3d_fwd_stride(cdim, use_hit_distance, return_normals)
    use_aos = _should_use_aos_eval3d(tile_size, cdim, B * N, n_imgs * N, n_isects, True)
    placeholder = jnp.zeros((1,), dtype=jnp.float32)
    if use_aos:
        packed_fwd, packed_bwd = _pack_aos_eval3d_pallas(
            m_bn.reshape(-1),
            q_bn.reshape(-1),
            s_bn.reshape(-1),
            col_in.reshape(-1),
            opa_in.reshape(-1),
            ro_a,
            bn_count=B * N,
            in_count=n_imgs * N,
            C=C,
            N=N,
            cdim=cdim,
            use_hit_distance=use_hit_distance,
            return_normals=return_normals,
            pinhole_inline=pinhole_inline,
            save_bwd_state=True,
            fwd_stride=fwd_stride,
        )
    else:
        packed_fwd = placeholder
        packed_bwd = placeholder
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
    i32_dummy = jnp.zeros((1,), dtype=jnp.int32)
    to_res = tile_order_1d if tile_order_1d is not None else i32_dummy
    split_max_ckpts = _bwd_split_max_ckpts(
        tile_size, cdim, use_aos, pinhole_inline, compute_ray_grad, n_isects
    )
    fwd_out = _forward_eval3d_pallas(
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
        n_imgs=n_imgs,
        C=C,
        N=N,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        pinhole_inline=pinhole_inline,
        has_pair_count=has_pair_count,
        save_bwd_state=True,
        packed_fwd_1d=packed_fwd,
        use_aos=use_aos,
        fwd_stride=fwd_stride,
        tile_order_1d=tile_order_1d if total_tiles >= 4096 else None,
        split_max_ckpts=split_max_ckpts,
        split_stride=_BWD_SPLIT_STRIDE,
    )
    rgb, alpha, rnor, final_t, last_local, cnt = fwd_out[:6]
    if split_max_ckpts > 0:
        ckpt_cnt, ckpt_meta, ckpt_buf, tile_lseg = fwd_out[6:10]
        split_res = (
            rgb,
            rnor if return_normals else placeholder,
            ckpt_cnt,
            ckpt_meta,
            ckpt_buf,
            tile_lseg,
        )
    else:
        split_res = (placeholder, placeholder, i32_dummy, i32_dummy, placeholder, i32_dummy)
    saved_m = placeholder if use_aos else m_bn
    saved_q = placeholder if use_aos else q_bn
    saved_s = placeholder if use_aos else s_bn
    saved_col = placeholder if use_aos else col_in
    saved_opa = placeholder if use_aos else opa_in
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3) if return_normals else rnor,
        last_local,
        cnt,
    ), (
        saved_m,
        saved_q,
        saved_s,
        saved_col,
        saved_opa,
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
        to_res,
        *split_res,
    )


def _eval3d_pallas_bwd(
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
        to_v,
    ) = res[:17]
    split_res = res[17:23]
    total_tiles = n_imgs * tw * th
    use_lpt = (
        tile_size == 16
        and cdim <= 4
        and 256 <= total_tiles <= 32768
        and n_isects >= total_tiles * 64
    )
    v_rgb, v_alpha, v_rnor, _, _ = cotangents
    SymZero = jax.custom_derivatives.SymbolicZero
    has_alpha_grad = not isinstance(v_alpha, SymZero)
    has_normal_grad = return_normals and (not isinstance(v_rnor, SymZero))
    fused_ok = tile_size in (8, 16) and cdim <= 4
    n_pix = n_imgs * height * width
    v_rgb_f = (
        jnp.zeros((n_pix * cdim,), dtype=jnp.float32)
        if isinstance(v_rgb, SymZero)
        else v_rgb.astype(jnp.float32).reshape(-1)
    )
    v_alpha_f = (
        jnp.zeros((1 if fused_ok else n_pix,), dtype=jnp.float32)
        if not has_alpha_grad
        else v_alpha.astype(jnp.float32).reshape(-1)
    )
    v_rnor_f = (
        jnp.zeros((1 if (fused_ok or not return_normals) else n_pix * 3,), dtype=jnp.float32)
        if not has_normal_grad
        else v_rnor.astype(jnp.float32).reshape(-1)
    )
    fwd_stride = _eval3d_fwd_stride(cdim, use_hit_distance, return_normals)
    use_aos = _should_use_aos_eval3d(tile_size, cdim, B * N, n_imgs * N, n_isects, True)
    split_max_ckpts = _bwd_split_max_ckpts(
        tile_size, cdim, use_aos, pinhole_inline, compute_ray_grad, n_isects
    )
    gm, gq, gs, gcol, gop, gbg, g_ro, g_rd = _backward_eval3d_pallas(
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
        final_t,
        last_local,
        v_rgb_f,
        v_alpha_f,
        v_rnor_f,
        B=B,
        n_imgs=n_imgs,
        C=C,
        N=N,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        pinhole_inline=pinhole_inline,
        packed_fwd_1d=packed_fwd if use_aos else None,
        packed_bwd_1d=packed_bwd if use_aos else None,
        fwd_stride=fwd_stride,
        compute_ray_grad=compute_ray_grad,
        has_alpha_grad=has_alpha_grad,
        has_normal_grad=has_normal_grad,
        tile_order_1d=to_v if use_lpt else None,
        split_state=split_res if split_max_ckpts > 0 else None,
        split_max_ckpts=split_max_ckpts,
        split_stride=_BWD_SPLIT_STRIDE,
    )
    if compute_ray_grad and g_ro is None:
        g_ro, g_rd = _backward_eval3d_ray_grads_pallas(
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
            final_t,
            last_local,
            v_rgb_f,
            v_alpha_f,
            v_rnor_f,
            n_imgs=n_imgs,
            C=C,
            N=N,
            width=width,
            height=height,
            tile_size=tile_size,
            tw=tw,
            th=th,
            n_isects=n_isects,
            cdim=cdim,
            has_bg=has_bg,
            has_mask=has_mask,
            use_hit_distance=use_hit_distance,
            return_normals=return_normals,
            pinhole_inline=pinhole_inline,
        )
    assert g_ro is not None and g_rd is not None
    return (
        gm[: B * N * 3].reshape(B, N, 3),
        gq[: B * N * 4].reshape(B, N, 4),
        gs[: B * N * 3].reshape(B, N, 3),
        gcol[: n_imgs * N * cdim].reshape(n_imgs * N, cdim),
        gop[: n_imgs * N],
        gbg if has_bg else jnp.zeros_like(bg),
        g_ro,
        g_rd,
        None,
        None,
        None,
        None,
        None,
    )


_eval3d_pallas_op.defvjp(
    vma_fwd(_eval3d_pallas_fwd), vma_bwd(_eval3d_pallas_bwd), symbolic_zeros=True
)


def rasterize_eval3d_pallas(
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
    compute_ray_grad: bool = False,
) -> tuple[Array, Array, Array | None, Array | None, Array | None]:
    """Pallas Mosaic GPU Eval3D ray-Gaussian rasterizer with exact custom_vjp."""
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
            jnp.zeros((*out_shape, 3), dtype=jnp.float32) if return_normals else None,
            jnp.zeros((n_imgs * image_height * image_width,), dtype=jnp.int32)
            if return_last_ids
            else None,
            jnp.zeros(out_shape, dtype=jnp.int32) if return_sample_counts else None,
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

    rgb, alpha, rnor, last_local, cnt = _eval3d_pallas_op(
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


__all__ = ["rasterize_eval3d_pallas"]
