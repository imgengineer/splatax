# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pure-JAX 3DGS tile-based rasterization & accumulation primitives."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..constants import ALPHA_THRESHOLD, MAX_ALPHA, MIN_ONE_MINUS_ALPHA, TRANSMITTANCE_THRESHOLD
from ..numerics import _normalize_backgrounds, _normalize_tile_masks
from ..vma import vary_like, vary_outputs, vma_bwd, vma_fwd


def _rasterize_3dgs_fwd_core(
    means2d: Array,  # [M, 2]
    conics: Array,  # [M, 3]
    colors: Array,  # [M, D]
    opacities: Array,  # [M]
    isect_offsets: Array,  # [I, TH, TW] int64
    flatten_ids: Array,  # [n_isects] int32
    backgrounds: Array | None,  # [I, D] or None
    masks: Array | None,  # [I, TH, TW] bool or None
    image_width: int,
    image_height: int,
    tile_size: int,
    min_transmittance: float = TRANSMITTANCE_THRESHOLD,
) -> tuple[Array, Array, Array, Array]:
    """Forward 3DGS alpha compositing returning (rgb [I,H,W,D], alpha [I,H,W,1], final_T, last_id)."""
    n_imgs, TH, TW = isect_offsets.shape
    D = colors.shape[-1]
    dtype = colors.dtype
    n_isects = flatten_ids.shape[0]

    offsets_flat = isect_offsets.reshape(n_imgs * TH * TW)
    ends_flat = jnp.concatenate([offsets_flat[1:], jnp.array([n_isects], dtype=jnp.int32)])

    # Safe sentinel entry for empty flatten_ids
    safe_m2d = jnp.concatenate([means2d, jnp.zeros((1, 2), dtype=dtype)], axis=0)
    safe_con = jnp.concatenate([conics, jnp.zeros((1, 3), dtype=dtype)], axis=0)
    safe_col = jnp.concatenate([colors, jnp.zeros((1, D), dtype=dtype)], axis=0)
    safe_opa = jnp.concatenate([opacities, jnp.zeros((1,), dtype=dtype)], axis=0)
    safe_fids = jnp.concatenate([flatten_ids, jnp.array([means2d.shape[0]], dtype=jnp.int32)])

    def render_pixel(img_id, py, px):
        ty = py // tile_size
        tx = px // tile_size
        tile_idx = img_id * (TH * TW) + ty * TW + tx
        tile_enabled = True if masks is None else masks[img_id, ty, tx]
        start = offsets_flat[tile_idx]
        end = jnp.where(tile_enabled, ends_flat[tile_idx], start)
        px_f = px.astype(dtype) + 0.5
        py_f = py.astype(dtype) + 0.5

        def cond_fn(carry):
            idx, _, T, _ = carry
            return (idx < end) & (T > min_transmittance)

        def body_fn(carry):
            idx, pix_out, T, last_id = carry
            raw_g = safe_fids[idx]
            is_pad = raw_g < 0
            g = jnp.where(is_pad, means2d.shape[0], raw_g)
            dx = safe_m2d[g, 0] - px_f
            dy = safe_m2d[g, 1] - py_f
            c0, c1, c2 = safe_con[g, 0], safe_con[g, 1], safe_con[g, 2]
            sigma = 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
            vis = jnp.exp(-jnp.maximum(sigma, 0.0))
            alpha = jnp.minimum(MAX_ALPHA, safe_opa[g] * vis)
            valid = (~is_pad) & (sigma >= 0.0) & (alpha >= ALPHA_THRESHOLD)
            next_T = T * (1.0 - alpha)
            stop = is_pad | (valid & (next_T <= min_transmittance))
            take = valid & (~stop)
            fac = jnp.where(take, alpha * T, 0.0)
            pix_out = pix_out + fac * safe_col[g]
            out_T = jnp.where(take, next_T, T)
            out_last = jnp.where(take, idx, last_id)
            next_idx = jnp.where(stop, end, idx + 1)
            return next_idx, pix_out, out_T, out_last

        init = (
            start,
            jnp.zeros((D,), dtype=dtype),
            jnp.asarray(1.0, dtype=dtype),
            jnp.asarray(-1, dtype=start.dtype),
        )
        init = vary_like(init, end, px_f, py_f, safe_m2d, safe_con, safe_col, safe_opa, safe_fids)
        _, pix_out, final_T, last_id = jax.lax.while_loop(cond_fn, body_fn, init)
        if backgrounds is not None:
            pix_out = pix_out + final_T * backgrounds[img_id]
        return pix_out, 1.0 - final_T, final_T, last_id

    img_ids = jnp.arange(n_imgs, dtype=jnp.int32)
    ys = jnp.arange(image_height, dtype=jnp.int32)
    xs = jnp.arange(image_width, dtype=jnp.int32)

    render_row = jax.vmap(render_pixel, in_axes=(None, None, 0))
    render_img = jax.vmap(render_row, in_axes=(None, 0, None))
    render_all = jax.vmap(render_img, in_axes=(0, None, None))
    rgb, alpha, final_T, last_id = render_all(img_ids, ys, xs)
    return rgb, alpha[..., None], final_T, last_id


def _rasterize_3dgs_bwd_core(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None,
    masks: Array | None,
    final_T: Array,
    last_id: Array,
    v_rgb: Array,
    v_alpha: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    compute_absgrad: bool,
):
    """Exact reverse-order gsplat 3DGS backward returning gradients + optional absgrad."""
    n_imgs, _TH, _TW = isect_offsets.shape
    M = means2d.shape[0]
    D = colors.shape[-1]
    dtype = colors.dtype

    safe_m2d = jnp.concatenate([means2d, jnp.zeros((1, 2), dtype=dtype)], axis=0)
    safe_con = jnp.concatenate([conics, jnp.zeros((1, 3), dtype=dtype)], axis=0)
    safe_col = jnp.concatenate([colors, jnp.zeros((1, D), dtype=dtype)], axis=0)
    safe_opa = jnp.concatenate([opacities, jnp.zeros((1,), dtype=dtype)], axis=0)

    # Accumulate per-pixel gradients across pixels via sequential scan over tile intersections
    # or vectorized per-pixel loops + scatter-add.
    # For clean exactness & O(1) memory, run per-pixel backward via scan over flattened pixels,
    # or vmap over pixels with max_k steps per pixel? Wait: we cannot scatter-add inside vmap
    # without returning per-step grads; instead we loop over tiles/chunks or use tile-max k!
    # Best pure-JAX design: vmap over pixels within each tile step k up to max_tile_len!
    n_isects = flatten_ids.shape[0]
    if n_isects == 0:
        z_m2d = jnp.zeros_like(means2d)
        z_con = jnp.zeros_like(conics)
        z_col = jnp.zeros_like(colors)
        z_opa = jnp.zeros_like(opacities)
        z_bg = jnp.sum(final_T[..., None] * v_rgb, axis=(1, 2)) if backgrounds is not None else None
        z_abs = jnp.zeros_like(means2d) if compute_absgrad else None
        return z_m2d, z_con, z_col, z_opa, z_bg, z_abs

    safe_fids = jnp.concatenate([flatten_ids, jnp.array([M], dtype=jnp.int32)])

    # Compute gradients by iterating over intersections in reverse per tile using jax.lax.while_loop
    # over global step k = 0 .. max_tile_count - 1 (all pixels step in lockstep!).
    # Each step scatters into [M+1, ...] (sentinel slot M absorbs masked writes).
    tile_starts_pix = isect_offsets  # [I, TH, TW]
    ys = jnp.arange(image_height, dtype=jnp.int32)
    xs = jnp.arange(image_width, dtype=jnp.int32)
    py_grid, px_grid = jnp.meshgrid(ys, xs, indexing="ij")  # [H, W]
    ty_grid = py_grid // tile_size
    tx_grid = px_grid // tile_size
    pix_starts = tile_starts_pix[:, ty_grid, tx_grid]  # [I, H, W]
    pix_enabled = (
        jnp.ones((n_imgs, image_height, image_width), dtype=jnp.bool_)
        if masks is None
        else masks[:, ty_grid, tx_grid]
    )
    pix_last = jnp.where(pix_enabled, last_id, -1)
    # Number of remaining reverse steps for each pixel: last - start + 1 (0 if last < start)
    rem_steps = jnp.where(pix_last >= pix_starts, pix_last - pix_starts + 1, 0)
    max_steps = jnp.max(rem_steps)

    px_f = px_grid.astype(dtype)[None, :, :] + 0.5  # [1, H, W]
    py_f = py_grid.astype(dtype)[None, :, :] + 0.5  # [1, H, W]
    v_a_2d = v_alpha[..., 0]  # [I, H, W]
    if backgrounds is not None:
        v_bg = jnp.sum(final_T[..., None] * v_rgb, axis=(1, 2))  # [I, D]
        bg_dot = jnp.sum(backgrounds[:, None, None, :] * v_rgb, axis=-1)  # [I, H, W]
    else:
        v_bg = None
        bg_dot = jnp.zeros((n_imgs, image_height, image_width), dtype=dtype)

    init_carry = (
        jnp.asarray(0, dtype=jnp.int32),
        final_T,  # T [I, H, W]
        jnp.zeros((n_imgs, image_height, image_width, D), dtype=dtype),  # buf [I, H, W, D]
        jnp.zeros((M + 1, 2), dtype=dtype),  # v_m2d
        jnp.zeros((M + 1, 3), dtype=dtype),  # v_con
        jnp.zeros((M + 1, D), dtype=dtype),  # v_col
        jnp.zeros((M + 1,), dtype=dtype),  # v_opa
        jnp.zeros((M + 1, 2), dtype=dtype),  # v_abs
    )
    init_carry = vary_like(
        init_carry,
        means2d,
        conics,
        colors,
        opacities,
        isect_offsets,
        flatten_ids,
        backgrounds,
        masks,
        final_T,
        last_id,
        v_rgb,
        v_alpha,
    )

    def cond_fn(carry):
        return carry[0] < max_steps

    def body_fn(carry):
        step, T, buf, v_m2d, v_con, v_col, v_opa, v_abs = carry
        idx = pix_last - step  # [I, H, W]
        in_range = (pix_last >= pix_starts) & (idx >= pix_starts)
        safe_idx = jnp.where(in_range, idx, n_isects)
        raw_g = safe_fids[safe_idx]
        is_pad = raw_g < 0
        g = jnp.where(is_pad, M, raw_g)  # [I, H, W], M when out of range

        dx = safe_m2d[g, 0] - px_f
        dy = safe_m2d[g, 1] - py_f
        c0 = safe_con[g, 0]
        c1 = safe_con[g, 1]
        c2 = safe_con[g, 2]
        sigma = 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
        vis = jnp.exp(-jnp.maximum(sigma, 0.0))
        opac = safe_opa[g]
        raw_alpha = opac * vis
        alpha = jnp.minimum(MAX_ALPHA, raw_alpha)
        valid = in_range & (~is_pad) & (sigma >= 0.0) & (alpha >= ALPHA_THRESHOLD)

        ra = 1.0 / jnp.maximum(MIN_ONE_MINUS_ALPHA, 1.0 - alpha)
        T_before = jnp.where(valid, T * ra, T)
        fac = jnp.where(valid, alpha * T_before, 0.0)

        col_g = safe_col[g]  # [I, H, W, D]
        g_col = fac[..., None] * v_rgb

        v_alpha_term = jnp.sum(
            (col_g * T_before[..., None] - buf * ra[..., None]) * v_rgb, axis=-1
        ) + final_T * ra * (v_a_2d - bg_dot)
        v_alpha_term = jnp.where(valid, v_alpha_term, 0.0)
        unclamped = valid & (raw_alpha <= MAX_ALPHA)
        v_sigma = jnp.where(unclamped, -raw_alpha * v_alpha_term, 0.0)
        g_opa = jnp.where(unclamped, vis * v_alpha_term, 0.0)
        g_con0 = 0.5 * v_sigma * dx * dx
        g_con1 = v_sigma * dx * dy
        g_con2 = 0.5 * v_sigma * dy * dy
        g_mx = v_sigma * (c0 * dx + c1 * dy)
        g_my = v_sigma * (c1 * dx + c2 * dy)

        g_slot = jnp.where(valid, g, M).reshape(-1)
        v_col = v_col.at[g_slot].add(g_col.reshape(-1, D))
        v_opa = v_opa.at[g_slot].add(g_opa.reshape(-1))
        v_con = v_con.at[g_slot].add(jnp.stack([g_con0, g_con1, g_con2], axis=-1).reshape(-1, 3))
        g_xy = jnp.stack([g_mx, g_my], axis=-1).reshape(-1, 2)
        v_m2d = v_m2d.at[g_slot].add(g_xy)
        if compute_absgrad:
            v_abs = v_abs.at[g_slot].add(jnp.abs(g_xy))

        new_buf = buf + col_g * fac[..., None]
        return step + 1, T_before, new_buf, v_m2d, v_con, v_col, v_opa, v_abs

    _, _, _, v_m2d, v_con, v_col, v_opa, v_abs = jax.lax.while_loop(cond_fn, body_fn, init_carry)
    return (
        v_m2d[:M],
        v_con[:M],
        v_col[:M],
        v_opa[:M],
        v_bg,
        v_abs[:M] if compute_absgrad else None,
    )


def _rasterize_to_pixels(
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
    *,
    absgrad_carrier: Array | None = None,
    min_transmittance: float = TRANSMITTANCE_THRESHOLD,
) -> tuple[Array, Array]:
    """Differentiable pure-JAX 3DGS tile rasterizer with custom_vjp and optional absgrad."""
    offsets_shape = isect_offsets.shape
    TH, TW = offsets_shape[-2], offsets_shape[-1]
    batch_img_shape = offsets_shape[:-2]
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    D = colors.shape[-1]
    dtype = jnp.result_type(colors.dtype, means2d.dtype, conics.dtype, opacities.dtype)

    m2d_flat = means2d.astype(dtype).reshape(-1, 2)
    con_flat = conics.astype(dtype).reshape(-1, 3)
    col_flat = colors.astype(dtype).reshape(-1, D)
    opa_flat = opacities.astype(dtype).reshape(-1)
    offsets_3d = isect_offsets.reshape(n_imgs, TH, TW)
    bg_2d = (
        None
        if backgrounds is None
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
    has_bg = bg_2d is not None
    bg_arg = jnp.zeros((n_imgs, D), dtype=dtype) if not has_bg else bg_2d
    has_carrier = absgrad and absgrad_carrier is not None
    carrier_arg = (
        absgrad_carrier.reshape(-1, 2)
        if (absgrad and absgrad_carrier is not None)
        else jnp.zeros_like(m2d_flat)
    )

    masks_arg = jnp.zeros((1,), dtype=jnp.bool_) if masks_3d is None else masks_3d
    has_mask = masks_3d is not None

    @jax.custom_vjp
    @vary_outputs
    def _rast(m2d, con, col, opa, bg, carrier, off_a, fid_a, msk_a):
        del carrier
        rgb, alpha, _, _ = _rasterize_3dgs_fwd_core(
            m2d,
            con,
            col,
            opa,
            off_a,
            fid_a,
            bg if has_bg else None,
            msk_a if has_mask else None,
            image_width,
            image_height,
            tile_size,
            min_transmittance,
        )
        return rgb, alpha

    def _rast_fwd(m2d, con, col, opa, bg, carrier, off_a, fid_a, msk_a):
        del carrier
        rgb, alpha, final_T, last_id = _rasterize_3dgs_fwd_core(
            m2d,
            con,
            col,
            opa,
            off_a,
            fid_a,
            bg if has_bg else None,
            msk_a if has_mask else None,
            image_width,
            image_height,
            tile_size,
            min_transmittance,
        )
        return (rgb, alpha), (m2d, con, col, opa, bg, off_a, fid_a, msk_a, final_T, last_id)

    def _rast_bwd(res, cotangents):
        m2d, con, col, opa, bg, off_a, fid_a, msk_a, final_T, last_id = res
        v_rgb, v_alpha = cotangents
        v_m2d, v_con, v_col, v_opa, v_bg, v_abs = _rasterize_3dgs_bwd_core(
            m2d,
            con,
            col,
            opa,
            off_a,
            fid_a,
            bg if has_bg else None,
            msk_a if has_mask else None,
            final_T,
            last_id,
            v_rgb,
            v_alpha,
            image_width,
            image_height,
            tile_size,
            compute_absgrad=has_carrier,
        )
        return (
            v_m2d,
            v_con,
            v_col,
            v_opa,
            jnp.zeros_like(bg) if v_bg is None else v_bg,
            jnp.zeros_like(m2d) if v_abs is None else v_abs,
            None,
            None,
            None,
        )

    _rast.defvjp(vma_fwd(_rast_fwd), vma_bwd(_rast_bwd))
    rgb, alpha = _rast(
        m2d_flat,
        con_flat,
        col_flat,
        opa_flat,
        bg_arg,
        carrier_arg,
        offsets_3d,
        flatten_ids,
        masks_arg,
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, D),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
    )


def _rasterize_to_indices_in_range(
    range_start: int,
    range_end: int,
    transmittances: Array,
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
) -> tuple[Array, Array, Array]:
    """Return (gaussian_ids, pixel_ids, image_ids) contributing in [range_start, range_end) batches."""
    offsets_np = np.asarray(isect_offsets, dtype=np.int64)
    n_imgs = int(math.prod(offsets_np.shape[:-2])) if offsets_np.ndim > 2 else 1
    TH, TW = offsets_np.shape[-2], offsets_np.shape[-1]
    offsets_flat = offsets_np.reshape(-1)
    fids_np = np.asarray(flatten_ids, dtype=np.int32)
    n_isects = len(fids_np)
    m2d = np.asarray(means2d, dtype=np.float32).reshape(-1, 2)
    con = np.asarray(conics, dtype=np.float32).reshape(-1, 3)
    opa = np.asarray(opacities, dtype=np.float32).reshape(-1)
    trans = np.asarray(transmittances, dtype=np.float32).reshape(n_imgs, image_height, image_width)

    block_size = tile_size * tile_size
    g_out: list[int] = []
    p_out: list[int] = []
    i_out: list[int] = []

    for img_i in range(n_imgs):
        for ty in range(TH):
            for tx in range(TW):
                tid = img_i * (TH * TW) + ty * TW + tx
                t_start = int(offsets_flat[tid])
                t_end = int(offsets_flat[tid + 1]) if tid + 1 < len(offsets_flat) else n_isects
                b_start = t_start + range_start * block_size
                b_end = min(t_end, t_start + range_end * block_size)
                if b_start >= b_end:
                    continue
                y0, y1 = ty * tile_size, min((ty + 1) * tile_size, image_height)
                x0, x1 = tx * tile_size, min((tx + 1) * tile_size, image_width)
                for py in range(y0, y1):
                    for px in range(x0, x1):
                        T = float(trans[img_i, py, px])
                        if T <= TRANSMITTANCE_THRESHOLD:
                            continue
                        px_f, py_f = px + 0.5, py + 0.5
                        for idx in range(b_start, b_end):
                            g = int(fids_np[idx])
                            if g < 0:
                                continue
                            dx = m2d[g, 0] - px_f
                            dy = m2d[g, 1] - py_f
                            sigma = (
                                0.5 * (con[g, 0] * dx * dx + con[g, 2] * dy * dy)
                                + con[g, 1] * dx * dy
                            )
                            if sigma < 0.0:
                                continue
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


def _composite_weights(alphas: Array, pixels: Array) -> Array:
    """Return ``alpha_i * prod_{j<i} (1 - alpha_j)`` within each run of equal ``pixels``.

    The scan restarts at every pixel. One cumulative sum over the whole list would lose the
    terms of the last pixels to rounding.
    """
    first = jnp.concatenate([jnp.array([True]), pixels[1:] != pixels[:-1]])
    # Transmittance of the entry before, so that the product leaves out the entry itself.
    before = jnp.concatenate([jnp.ones((1,), dtype=alphas.dtype), 1.0 - alphas[:-1]])

    def combine(a, b):
        return jnp.where(b[1], b[0], a[0] * b[0]), a[1] | b[1]

    trans, _ = jax.lax.associative_scan(combine, (jnp.where(first, 1.0, before), first))
    return alphas * trans


def accumulate(
    means2d: Array,
    conics: Array,
    opacities: Array,
    colors: Array,
    gaussian_ids: Array,
    pixel_ids: Array,
    image_ids: Array,
    image_width: int,
    image_height: int,
) -> tuple[Array, Array]:
    """Differentiable alpha-blending accumulation over explicit (gaussian, pixel, image) lists."""
    out_shape = (*colors.shape[:-2], image_height, image_width)
    D = colors.shape[-1]
    dtype = colors.dtype
    m2d = means2d.reshape(-1, 2)
    con = conics.reshape(-1, 3)
    opa = opacities.reshape(-1)
    col = colors.reshape(-1, D)

    if gaussian_ids.shape[0] == 0:
        return (
            jnp.zeros((*out_shape, D), dtype=dtype),
            jnp.zeros((*out_shape, 1), dtype=dtype),
        )

    px = (pixel_ids % image_width).astype(dtype) + 0.5
    py = (pixel_ids // image_width).astype(dtype) + 0.5
    dx = m2d[gaussian_ids, 0] - px
    dy = m2d[gaussian_ids, 1] - py
    c0, c1, c2 = con[gaussian_ids, 0], con[gaussian_ids, 1], con[gaussian_ids, 2]
    sigma = 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
    alphas = jnp.clip(opa[gaussian_ids] * jnp.exp(-jnp.maximum(sigma, 0.0)), 0.0, MAX_ALPHA)
    alphas = jnp.where(sigma >= 0.0, alphas, 0.0)

    # Group by (image_id, pixel_id)
    flat_pix = image_ids * (image_height * image_width) + pixel_ids
    order = jnp.argsort(flat_pix, stable=True)
    spix = flat_pix[order]
    scol = col[gaussian_ids[order]]
    weights = _composite_weights(alphas[order], spix)

    total_pix = math.prod(out_shape)
    out_rgb = jnp.zeros((total_pix, D), dtype=dtype).at[spix].add(weights[:, None] * scol)
    out_alpha = jnp.zeros((total_pix,), dtype=dtype).at[spix].add(weights)
    return (
        out_rgb.reshape(*out_shape, D),
        out_alpha.reshape(*out_shape, 1),
    )
