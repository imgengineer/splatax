# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pure-JAX implementations of gsplat 2DGS (surfel) projection and rasterization."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._constants import (
    ALPHA_THRESHOLD,
    FILTER_INV_SQUARE_2DGS,
    GAUSSIAN_EXTEND,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from .._math import _normalize_backgrounds, _normalize_tile_masks, _quat_to_rotmat
from ..pallas._vma import vary_like, vary_outputs, vma_bwd, vma_fwd


def _fully_fused_projection_2dgs(
    means: Array,  # [..., N, 3]
    quats: Array,  # [..., N, 4]
    scales: Array,  # [..., N, 3]
    viewmats: Array,  # [..., C, 4, 4]
    Ks: Array,  # [..., C, 3, 3]
    width: int,
    height: int,
    eps2d: float = 0.3,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    packed: bool = False,
    sparse_grad: bool = False,
):
    """Differentiable 2DGS projection returning ray_transforms [..., 3, 3] and cam normals."""
    del eps2d, sparse_grad
    R_cw = viewmats[..., :3, :3]  # [..., C, 3, 3]
    t_cw = viewmats[..., :3, 3]  # [..., C, 3]

    p = jax.lax.Precision.HIGHEST
    means_c = jnp.einsum("...cij,...nj->...cni", R_cw, means, precision=p) + t_cw[..., None, :]
    depths = means_c[..., 2]

    R_q = _quat_to_rotmat(quats)  # [..., N, 3, 3]
    # Scale x, y; set z-scale = 1 so column 2 is unit normal
    s_xy1 = jnp.concatenate([scales[..., :2], jnp.ones_like(scales[..., :1])], axis=-1)
    RS_w = R_q * s_xy1[..., None, :]  # [..., N, 3, 3]
    RS_c = jnp.einsum("...cij,...njk->...cnik", R_cw, RS_w, precision=p)  # [..., C, N, 3, 3]

    # Dual-visible camera-space normal (col 2 of RS_c)
    normals = RS_c[..., :, 2]  # [..., C, N, 3]
    dot_view = jnp.sum(-normals * means_c, axis=-1, keepdims=True)
    normals = jnp.where(dot_view <= 0.0, -normals, normals)

    # Ray transform T_sl = K @ [RS_c[:, 0], RS_c[:, 1], means_c]
    WH = jnp.stack([RS_c[..., :, 0], RS_c[..., :, 1], means_c], axis=-1)  # [..., C, N, 3, 3]
    ray_transforms = jnp.einsum("...cij,...cnjk->...cnik", Ks, WH, precision=p)  # [..., C, N, 3, 3]

    M0 = ray_transforms[..., 0, :]
    M1 = ray_transforms[..., 1, :]
    M2 = ray_transforms[..., 2, :]

    t_vec = jnp.array([1.0, 1.0, -1.0], dtype=means.dtype)
    d = jnp.sum(t_vec * M2 * M2, axis=-1)
    valid_d = jnp.abs(d) > 1e-12
    safe_d = jnp.where(valid_d, d, 1.0)
    f = t_vec / safe_d[..., None]

    mean_x = jnp.sum(f * M0 * M2, axis=-1)
    mean_y = jnp.sum(f * M1 * M2, axis=-1)
    means2d = jnp.stack([mean_x, mean_y], axis=-1)

    half_ext_x = mean_x * mean_x - jnp.sum(f * M0 * M0, axis=-1)
    half_ext_y = mean_y * mean_y - jnp.sum(f * M1 * M1, axis=-1)
    rx = jnp.ceil(GAUSSIAN_EXTEND * jnp.sqrt(jnp.maximum(1e-4, half_ext_x)))
    ry = jnp.ceil(GAUSSIAN_EXTEND * jnp.sqrt(jnp.maximum(1e-4, half_ext_y)))

    valid = (
        valid_d
        & (depths > near_plane)
        & (depths < far_plane)
        & ~((rx <= radius_clip) & (ry <= radius_clip))
        & (mean_x + rx > 0.0)
        & (mean_x - rx < float(width))
        & (mean_y + ry > 0.0)
        & (mean_y - ry < float(height))
    )

    radii = jnp.where(valid[..., None], jnp.stack([rx, ry], axis=-1), 0.0).astype(jnp.int32)
    means2d = jnp.where(valid[..., None], means2d, 0.0)
    depths = jnp.where(valid, depths, 0.0)
    ray_transforms = jnp.where(valid[..., None, None], ray_transforms, 0.0)
    normals = jnp.where(valid[..., None], normals, 0.0)

    if not packed:
        return radii, means2d, depths, ray_transforms, normals

    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    C = viewmats.shape[-3]
    N = means.shape[-2]
    valid_3d = valid.reshape(B, C, N)
    if isinstance(valid_3d, jax.core.Tracer):
        raise ValueError(
            "fully_fused_projection_2dgs(..., packed=True) has data-dependent output length "
            "and cannot be traced under jax.jit/vmap; pass packed=False inside @jax.jit."
        )
    b_idx, c_idx, g_idx = jnp.where(valid_3d)
    b_idx = b_idx.astype(jnp.int32)
    c_idx = c_idx.astype(jnp.int32)
    g_idx = g_idx.astype(jnp.int32)
    counts = jnp.sum(valid_3d.reshape(B * C, N), axis=-1, dtype=jnp.int32)
    indptr = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), jnp.cumsum(counts)])
    return (
        b_idx,
        c_idx,
        g_idx,
        indptr,
        radii.reshape(B, C, N, 2)[b_idx, c_idx, g_idx],
        means2d.reshape(B, C, N, 2)[b_idx, c_idx, g_idx],
        depths.reshape(B, C, N)[b_idx, c_idx, g_idx],
        ray_transforms.reshape(B, C, N, 3, 3)[b_idx, c_idx, g_idx],
        normals.reshape(B, C, N, 3)[b_idx, c_idx, g_idx],
    )


def _eval_2dgs_splat(
    m2d: Array,  # [..., 2]
    M: Array,  # [..., 3, 3]
    opa: Array,  # [...]
    px_f: Array,  # [...]
    py_f: Array,  # [...]
):
    """Evaluate single 2DGS ray-splat alpha & validity mask."""
    M0, M1, M2 = M[..., 0, :], M[..., 1, :], M[..., 2, :]
    h_u = px_f[..., None] * M2 - M0
    h_v = py_f[..., None] * M2 - M1
    zeta = jnp.cross(h_u, h_v, axis=-1)
    z_ok = jnp.abs(zeta[..., 2]) > 1e-12
    safe_z = jnp.where(z_ok, zeta[..., 2], 1.0)
    u = zeta[..., 0] / safe_z
    v = zeta[..., 1] / safe_z
    gw_3d = u * u + v * v
    dx = m2d[..., 0] - px_f
    dy = m2d[..., 1] - py_f
    gw_2d = FILTER_INV_SQUARE_2DGS * (dx * dx + dy * dy)
    sigma = 0.5 * jnp.minimum(gw_3d, gw_2d)
    raw_alpha = opa * jnp.exp(-jnp.maximum(sigma, 0.0))
    alpha = jnp.minimum(MAX_ALPHA, raw_alpha)
    valid = z_ok & (sigma >= 0.0) & (alpha >= ALPHA_THRESHOLD)
    return alpha, valid, raw_alpha


def _rasterize_2dgs_fwd_core(
    means2d: Array,  # [M, 2]
    ray_transforms: Array,  # [M, 3, 3]
    colors: Array,  # [M, D]
    opacities: Array,  # [M]
    normals: Array,  # [M, 3]
    isect_offsets: Array,  # [I, TH, TW] int64
    flatten_ids: Array,  # [n_isects] int32
    backgrounds: Array | None,
    masks: Array | None,
    image_width: int,
    image_height: int,
    tile_size: int,
    distloss: bool,
):
    n_imgs, TH, TW = isect_offsets.shape
    D = colors.shape[-1]
    dtype = colors.dtype
    n_isects = flatten_ids.shape[0]
    M_cnt = means2d.shape[0]

    offsets_flat = isect_offsets.reshape(n_imgs * TH * TW)
    ends_flat = jnp.concatenate([offsets_flat[1:], jnp.array([n_isects], dtype=jnp.int32)])

    safe_m2d = jnp.concatenate([means2d, jnp.zeros((1, 2), dtype=dtype)], axis=0)
    safe_rt = jnp.concatenate([ray_transforms, jnp.zeros((1, 3, 3), dtype=dtype)], axis=0)
    safe_col = jnp.concatenate([colors, jnp.zeros((1, D), dtype=dtype)], axis=0)
    safe_opa = jnp.concatenate([opacities, jnp.zeros((1,), dtype=dtype)], axis=0)
    safe_nor = jnp.concatenate([normals, jnp.zeros((1, 3), dtype=dtype)], axis=0)
    safe_fids = jnp.concatenate([flatten_ids, jnp.array([M_cnt], dtype=jnp.int32)])

    def render_pixel(img_id, py, px):
        ty = py // tile_size
        tx = px // tile_size
        tile_idx = img_id * (TH * TW) + ty * TW + tx
        enabled = True if masks is None else masks[img_id, ty, tx]
        start = offsets_flat[tile_idx]
        end = jnp.where(enabled, ends_flat[tile_idx], start)
        px_f = px.astype(dtype) + 0.5
        py_f = py.astype(dtype) + 0.5

        def cond_fn(c):
            return (c[0] < end) & (c[2] > TRANSMITTANCE_THRESHOLD)

        def body_fn(c):
            idx, pix_out, T, norm_out, distort, accum_wz, med_d, last_id = c
            raw_g = safe_fids[idx]
            is_pad = raw_g < 0
            g = jnp.where(is_pad, M_cnt, raw_g)
            alpha, valid_s, _ = _eval_2dgs_splat(safe_m2d[g], safe_rt[g], safe_opa[g], px_f, py_f)
            valid = (~is_pad) & valid_s
            next_T = T * (1.0 - alpha)
            stop = is_pad | (valid & (next_T <= TRANSMITTANCE_THRESHOLD))
            take = valid & (~stop)
            fac = jnp.where(take, alpha * T, 0.0)
            col_g = safe_col[g]
            pix_out = pix_out + fac * col_g
            norm_out = norm_out + fac * safe_nor[g]
            z_g = col_g[D - 1]
            if distloss:
                distort = distort + 2.0 * (fac * z_g * (1.0 - T) - fac * accum_wz)
                accum_wz = accum_wz + fac * z_g
            med_d = jnp.where(take & (T > 0.5), z_g, med_d)
            out_T = jnp.where(take, next_T, T)
            out_last = jnp.where(take, idx, last_id)
            next_idx = jnp.where(stop, end, idx + 1)
            return next_idx, pix_out, out_T, norm_out, distort, accum_wz, med_d, out_last

        init = (
            start,
            jnp.zeros((D,), dtype=dtype),
            jnp.asarray(1.0, dtype=dtype),
            jnp.zeros((3,), dtype=dtype),
            jnp.asarray(0.0, dtype=dtype),
            jnp.asarray(0.0, dtype=dtype),
            jnp.asarray(0.0, dtype=dtype),
            jnp.asarray(-1, dtype=start.dtype),
        )
        init = vary_like(
            init, end, px_f, py_f, safe_m2d, safe_rt, safe_col, safe_opa, safe_nor, safe_fids
        )
        _, pix_out, final_T, norm_out, distort, accum_wz, med_d, last_id = jax.lax.while_loop(
            cond_fn, body_fn, init
        )
        if backgrounds is not None:
            pix_out = pix_out + final_T * backgrounds[img_id]
        return pix_out, 1.0 - final_T, norm_out, distort, med_d, final_T, accum_wz, last_id

    img_ids = jnp.arange(n_imgs, dtype=jnp.int32)
    ys = jnp.arange(image_height, dtype=jnp.int32)
    xs = jnp.arange(image_width, dtype=jnp.int32)
    res = jax.vmap(
        jax.vmap(jax.vmap(render_pixel, in_axes=(None, None, 0)), in_axes=(None, 0, None)),
        in_axes=(0, None, None),
    )(img_ids, ys, xs)
    rgb, alpha, norm, distort, med, final_T, accum_wz, last_id = res
    return (
        rgb,
        alpha[..., None],
        norm,
        distort[..., None],
        med[..., None],
        final_T,
        accum_wz,
        last_id,
    )


def _rasterize_to_pixels_2dgs(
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
    packed: bool = False,
    absgrad: bool = False,
    distloss: bool = False,
) -> tuple[Array, Array, Array, Array, Array]:
    """Differentiable 2DGS surfel rasterizer returning (colors, alphas, normals, distort, median)."""
    del packed
    offsets_shape = isect_offsets.shape
    TH, TW = offsets_shape[-2], offsets_shape[-1]
    batch_img_shape = offsets_shape[:-2]
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    D = colors.shape[-1]
    dtype = jnp.result_type(
        colors.dtype, means2d.dtype, ray_transforms.dtype, opacities.dtype, normals.dtype
    )

    m2d_flat = means2d.astype(dtype).reshape(-1, 2)
    rt_flat = ray_transforms.astype(dtype).reshape(-1, 3, 3)
    col_flat = colors.astype(dtype).reshape(-1, D)
    opa_flat = opacities.astype(dtype).reshape(-1)
    nor_flat = normals.astype(dtype).reshape(-1, 3)
    den_flat = densify.astype(dtype).reshape(-1, 2)
    M_cnt = m2d_flat.shape[0]
    offsets_3d = isect_offsets.reshape(n_imgs, TH, TW)
    has_bg = backgrounds is not None
    bg_arg = (
        jnp.zeros((n_imgs, D), dtype=dtype)
        if not has_bg
        else _normalize_backgrounds(backgrounds, batch_img_shape, n_imgs, D, dtype).reshape(
            n_imgs, D
        )
    )
    masks_3d = (
        None
        if masks is None
        else _normalize_tile_masks(masks, batch_img_shape, n_imgs, TH, TW, jnp.bool_).reshape(
            n_imgs, TH, TW
        )
    )
    n_isects = flatten_ids.shape[0]

    masks_arg = jnp.zeros((1,), dtype=jnp.bool_) if masks_3d is None else masks_3d
    has_mask = masks_3d is not None

    @jax.custom_vjp
    @vary_outputs
    def _rast_2dgs(m2d, rt, col, opa, nor, den, bg, off_a, fid_a, msk_a):
        del den
        rgb, alpha, r_nor, distort, med, _, _, _ = _rasterize_2dgs_fwd_core(
            m2d,
            rt,
            col,
            opa,
            nor,
            off_a,
            fid_a,
            bg if has_bg else None,
            msk_a if has_mask else None,
            image_width,
            image_height,
            tile_size,
            distloss,
        )
        return rgb, alpha, r_nor, distort, med

    def _fwd(m2d, rt, col, opa, nor, den, bg, off_a, fid_a, msk_a):
        del den
        rgb, alpha, r_nor, distort, med, final_T, accum_wz, last_id = _rasterize_2dgs_fwd_core(
            m2d,
            rt,
            col,
            opa,
            nor,
            off_a,
            fid_a,
            bg if has_bg else None,
            msk_a if has_mask else None,
            image_width,
            image_height,
            tile_size,
            distloss,
        )
        return (rgb, alpha, r_nor, distort, med), (
            m2d,
            rt,
            col,
            opa,
            nor,
            bg,
            off_a,
            fid_a,
            msk_a,
            final_T,
            accum_wz,
            last_id,
        )

    def _bwd(res, cotangents):
        m2d, rt, col, opa, nor, bg, off_a, fid_a, msk_a, final_T, accum_wz, last_id = res
        v_rgb, v_alpha, v_rnor, v_dist, _v_med = cotangents
        if n_isects == 0:
            return (
                jnp.zeros_like(m2d),
                jnp.zeros_like(rt),
                jnp.zeros_like(col),
                jnp.zeros_like(opa),
                jnp.zeros_like(nor),
                jnp.zeros_like(m2d),
                jnp.sum(v_rgb, axis=(1, 2)) if has_bg else jnp.zeros_like(bg),
                None,
                None,
                None,
            )

        safe_m2d = jnp.concatenate([m2d, jnp.zeros((1, 2), dtype=dtype)], axis=0)
        safe_rt = jnp.concatenate([rt, jnp.zeros((1, 3, 3), dtype=dtype)], axis=0)
        safe_col = jnp.concatenate([col, jnp.zeros((1, D), dtype=dtype)], axis=0)
        safe_opa = jnp.concatenate([opa, jnp.zeros((1,), dtype=dtype)], axis=0)
        safe_nor = jnp.concatenate([nor, jnp.zeros((1, 3), dtype=dtype)], axis=0)
        safe_fids = jnp.concatenate([fid_a, jnp.array([M_cnt], dtype=jnp.int32)])

        ys = jnp.arange(image_height, dtype=jnp.int32)
        xs = jnp.arange(image_width, dtype=jnp.int32)
        py_grid, px_grid = jnp.meshgrid(ys, xs, indexing="ij")
        ty_grid = py_grid // tile_size
        tx_grid = px_grid // tile_size
        pix_starts = off_a[:, ty_grid, tx_grid]
        pix_enabled = (
            jnp.ones((n_imgs, image_height, image_width), dtype=jnp.bool_)
            if not has_mask
            else msk_a[:, ty_grid, tx_grid]
        )
        pix_last = jnp.where(pix_enabled, last_id, -1)
        rem = jnp.where(pix_last >= pix_starts, pix_last - pix_starts + 1, 0)
        max_steps = jnp.max(rem)

        px_f = jnp.broadcast_to(
            px_grid.astype(dtype)[None, :, :] + 0.5, (n_imgs, image_height, image_width)
        )
        py_f = jnp.broadcast_to(
            py_grid.astype(dtype)[None, :, :] + 0.5, (n_imgs, image_height, image_width)
        )
        v_a_2d = v_alpha[..., 0]
        v_dist_2d = v_dist[..., 0]
        if has_bg:
            v_bg = jnp.sum(final_T[..., None] * v_rgb, axis=(1, 2))
            bg_dot = jnp.sum(bg[:, None, None, :] * v_rgb, axis=-1)
        else:
            v_bg = jnp.zeros_like(bg)
            bg_dot = jnp.zeros((n_imgs, image_height, image_width), dtype=dtype)

        def _alpha_fn(m2d_g, rt_g, opa_g, pxf, pyf):
            a, _, _ = _eval_2dgs_splat(m2d_g, rt_g, opa_g, pxf, pyf)
            return a

        init = (
            jnp.asarray(0, dtype=jnp.int32),
            final_T,
            jnp.zeros((n_imgs, image_height, image_width, D), dtype=dtype),
            jnp.zeros((n_imgs, image_height, image_width, 3), dtype=dtype),
            jnp.zeros((n_imgs, image_height, image_width), dtype=dtype),  # suffix_w
            jnp.zeros((n_imgs, image_height, image_width), dtype=dtype),  # suffix_wz
            jnp.zeros((n_imgs, image_height, image_width), dtype=dtype),  # buf_dist
            jnp.zeros((M_cnt + 1, 2), dtype=dtype),
            jnp.zeros((M_cnt + 1, 3, 3), dtype=dtype),
            jnp.zeros((M_cnt + 1, D), dtype=dtype),
            jnp.zeros((M_cnt + 1,), dtype=dtype),
            jnp.zeros((M_cnt + 1, 3), dtype=dtype),
            jnp.zeros((M_cnt + 1, 2), dtype=dtype),  # v_densify
        )
        init = vary_like(init, *res, *cotangents)

        def cond(c):
            return c[0] < max_steps

        def body(c):
            (
                step,
                T,
                buf_c,
                buf_n,
                suf_w,
                suf_wz,
                buf_dist,
                vm,
                vrt,
                vcol,
                vop,
                vnor,
                vden,
            ) = c
            idx = pix_last - step
            in_r = (pix_last >= pix_starts) & (idx >= pix_starts)
            raw_g = safe_fids[jnp.where(in_r, idx, n_isects)]
            is_pad = raw_g < 0
            g = jnp.where(is_pad, M_cnt, raw_g)

            m2d_g = safe_m2d[g]
            rt_g = safe_rt[g]
            opa_g = safe_opa[g]
            col_g = safe_col[g]
            nor_g = safe_nor[g]

            alpha, valid_s, _ = _eval_2dgs_splat(m2d_g, rt_g, opa_g, px_f, py_f)
            valid = in_r & (~is_pad) & valid_s
            ra = 1.0 / jnp.maximum(MIN_ONE_MINUS_ALPHA, 1.0 - alpha)
            T_b = jnp.where(valid, T * ra, T)
            fac = jnp.where(valid, alpha * T_b, 0.0)

            va_term = (
                jnp.sum((col_g * T_b[..., None] - buf_c * ra[..., None]) * v_rgb, axis=-1)
                + jnp.sum((nor_g * T_b[..., None] - buf_n * ra[..., None]) * v_rnor, axis=-1)
                + final_T * ra * (v_a_2d - bg_dot)
            )
            g_col = fac[..., None] * v_rgb
            if distloss:
                z_g = col_g[..., D - 1]
                pref_w = 1.0 - T_b
                pref_wz = accum_wz - suf_wz - fac * z_g
                dD_dw = 2.0 * (z_g * pref_w - pref_wz + suf_wz - z_g * suf_w)
                dD_dz = 2.0 * fac * (pref_w - suf_w)
                va_term = va_term + v_dist_2d * (T_b * dD_dw - ra * buf_dist)
                g_col = g_col.at[..., D - 1].add(v_dist_2d * dD_dz)
                new_suf_w = suf_w + fac
                new_suf_wz = suf_wz + fac * z_g
                new_buf_dist = buf_dist + fac * dD_dw
            else:
                new_suf_w = suf_w
                new_suf_wz = suf_wz
                new_buf_dist = buf_dist

            va_term = jnp.where(valid, va_term, 0.0)
            _, vjp_fn = jax.vjp(_alpha_fn, m2d_g, rt_g, opa_g, px_f, py_f)
            gm_g, grt_g, gopa_g, gpx_g, gpy_g = vjp_fn(va_term)
            # Screen-space gradient for densification is -dL/d(px, py)
            gden_g = jnp.stack([-gpx_g, -gpy_g], axis=-1)
            if absgrad:
                gden_g = jnp.abs(gden_g)

            slot = jnp.where(valid, g, M_cnt).reshape(-1)
            vm = vm.at[slot].add(gm_g.reshape(-1, 2))
            vrt = vrt.at[slot].add(grt_g.reshape(-1, 3, 3))
            vcol = vcol.at[slot].add(g_col.reshape(-1, D))
            vop = vop.at[slot].add(gopa_g.reshape(-1))
            vnor = vnor.at[slot].add((fac[..., None] * v_rnor).reshape(-1, 3))
            vden = vden.at[slot].add(gden_g.reshape(-1, 2))

            return (
                step + 1,
                T_b,
                buf_c + col_g * fac[..., None],
                buf_n + nor_g * fac[..., None],
                new_suf_w,
                new_suf_wz,
                new_buf_dist,
                vm,
                vrt,
                vcol,
                vop,
                vnor,
                vden,
            )

        _, _, _, _, _, _, _, vm, vrt, vcol, vop, vnor, vden = jax.lax.while_loop(cond, body, init)
        return (
            vm[:M_cnt],
            vrt[:M_cnt],
            vcol[:M_cnt],
            vop[:M_cnt],
            vnor[:M_cnt],
            vden[:M_cnt],
            v_bg,
            None,
            None,
            None,
        )

    _rast_2dgs.defvjp(vma_fwd(_fwd), vma_bwd(_bwd))
    rgb, alpha, r_nor, distort, med = _rast_2dgs(
        m2d_flat,
        rt_flat,
        col_flat,
        opa_flat,
        nor_flat,
        den_flat,
        bg_arg,
        offsets_3d,
        flatten_ids,
        masks_arg,
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, D),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
        r_nor.reshape(*batch_img_shape, image_height, image_width, 3),
        distort.reshape(*batch_img_shape, image_height, image_width, 1),
        med.reshape(*batch_img_shape, image_height, image_width, 1),
    )


def _rasterize_to_indices_in_range_2dgs(
    range_start: int,
    range_end: int,
    transmittances: Array,
    means2d: Array,
    ray_transforms: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
) -> tuple[Array, Array, Array]:
    """Return (gaussian_ids, pixel_ids, image_ids) for 2DGS in batch range [range_start, range_end)."""
    offsets_np = np.asarray(isect_offsets, dtype=np.int64)
    n_imgs = int(math.prod(offsets_np.shape[:-2])) if offsets_np.ndim > 2 else 1
    TH, TW = offsets_np.shape[-2], offsets_np.shape[-1]
    offsets_flat = offsets_np.reshape(-1)
    fids = np.asarray(flatten_ids, dtype=np.int32)
    m2d = np.asarray(means2d, dtype=np.float32).reshape(-1, 2)
    rt = np.asarray(ray_transforms, dtype=np.float32).reshape(-1, 3, 3)
    opa = np.asarray(opacities, dtype=np.float32).reshape(-1)
    trans = np.asarray(transmittances, dtype=np.float32).reshape(n_imgs, image_height, image_width)

    block = tile_size * tile_size
    g_out, p_out, i_out = [], [], []
    for img_i in range(n_imgs):
        for ty in range(TH):
            for tx in range(TW):
                tid = img_i * (TH * TW) + ty * TW + tx
                ts = int(offsets_flat[tid])
                te = int(offsets_flat[tid + 1]) if tid + 1 < len(offsets_flat) else len(fids)
                bs, be = ts + range_start * block, min(te, ts + range_end * block)
                if bs >= be:
                    continue
                for py in range(ty * tile_size, min((ty + 1) * tile_size, image_height)):
                    for px in range(tx * tile_size, min((tx + 1) * tile_size, image_width)):
                        T = float(trans[img_i, py, px])
                        if T <= TRANSMITTANCE_THRESHOLD:
                            continue
                        px_f, py_f = px + 0.5, py + 0.5
                        for idx in range(bs, be):
                            g = int(fids[idx])
                            if g < 0:
                                continue
                            M = rt[g]
                            hu = px_f * M[2] - M[0]
                            hv = py_f * M[2] - M[1]
                            zeta = np.cross(hu, hv)
                            if abs(zeta[2]) < 1e-12:
                                continue
                            u, v = zeta[0] / zeta[2], zeta[1] / zeta[2]
                            gw3 = u * u + v * v
                            gw2 = FILTER_INV_SQUARE_2DGS * (
                                (m2d[g, 0] - px_f) ** 2 + (m2d[g, 1] - py_f) ** 2
                            )
                            sigma = 0.5 * min(gw3, gw2)
                            alpha = min(MAX_ALPHA, float(opa[g]) * math.exp(-sigma))
                            if alpha < ALPHA_THRESHOLD:
                                continue
                            next_T = T * (1.0 - alpha)
                            if next_T <= TRANSMITTANCE_THRESHOLD:
                                break
                            g_out.append(g)
                            p_out.append(py * image_width + px)
                            i_out.append(img_i)
                            T = next_T
    return (
        jnp.asarray(g_out, dtype=jnp.int32),
        jnp.asarray(p_out, dtype=jnp.int32),
        jnp.asarray(i_out, dtype=jnp.int32),
    )


def accumulate_2dgs(
    means2d: Array,
    ray_transforms: Array,
    opacities: Array,
    colors: Array,
    normals: Array,
    gaussian_ids: Array,
    pixel_ids: Array,
    image_ids: Array,
    image_width: int,
    image_height: int,
) -> tuple[Array, Array, Array]:
    """Differentiable 2DGS accumulation over explicit (gaussian, pixel, image) lists."""
    C = colors.shape[0]
    D = colors.shape[-1]
    dtype = colors.dtype
    m2d = means2d.reshape(-1, 2)
    rt = ray_transforms.reshape(-1, 3, 3)
    opa = opacities.reshape(-1)
    col = colors.reshape(-1, D)
    nor = normals.reshape(-1, 3)

    if gaussian_ids.shape[0] == 0:
        return (
            jnp.zeros((C, image_height, image_width, D), dtype=dtype),
            jnp.zeros((C, image_height, image_width, 1), dtype=dtype),
            jnp.zeros((C, image_height, image_width, 3), dtype=dtype),
        )

    px = (pixel_ids % image_width).astype(dtype) + 0.5
    py = (pixel_ids // image_width).astype(dtype) + 0.5
    alphas, valid, _ = _eval_2dgs_splat(
        m2d[gaussian_ids], rt[gaussian_ids], opa[gaussian_ids], px, py
    )
    alphas = jnp.where(valid, alphas, 0.0)

    flat_pix = image_ids * (image_height * image_width) + pixel_ids
    order = jnp.argsort(flat_pix, stable=True)
    spix = flat_pix[order]
    sa = alphas[order]
    sg = gaussian_ids[order]

    log_oma = jnp.log(jnp.maximum(1.0 - sa, MIN_ONE_MINUS_ALPHA))
    is_new = jnp.concatenate([jnp.array([True]), spix[1:] != spix[:-1]])
    cum_log = jnp.cumsum(log_oma)
    seg_start = jax.lax.associative_scan(
        jnp.maximum, jnp.where(is_new, jnp.arange(spix.shape[0]), 0)
    )
    prev_cum = jnp.where(seg_start > 0, cum_log[jnp.maximum(seg_start - 1, 0)], 0.0)
    trans = jnp.exp((cum_log - log_oma) - prev_cum)
    weights = sa * trans

    total_pix = C * image_height * image_width
    out_rgb = jnp.zeros((total_pix, D), dtype=dtype).at[spix].add(weights[:, None] * col[sg])
    out_alpha = jnp.zeros((total_pix,), dtype=dtype).at[spix].add(weights)
    out_nor = jnp.zeros((total_pix, 3), dtype=dtype).at[spix].add(weights[:, None] * nor[sg])
    return (
        out_rgb.reshape(C, image_height, image_width, D),
        out_alpha.reshape(C, image_height, image_width, 1),
        out_nor.reshape(C, image_height, image_width, 3),
    )
