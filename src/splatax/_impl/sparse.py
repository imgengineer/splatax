# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pure-JAX sparse pixel rasterization and contributing-Gaussian query primitives."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import Array

from .._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from .._math import _normalize_backgrounds, _normalize_tile_masks
from ..pallas._vma import vary_like, vary_outputs, vma_bwd, vma_fwd


def _rasterize_to_pixels_sparse(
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
    """Differentiable sparse-pixel 3DGS rasterizer returning ([P, D], [P, 1])."""
    del absgrad
    P = int(pixel_map.shape[0])
    D = colors.shape[-1]
    dtype = colors.dtype
    AT = int(active_tiles.shape[0])
    if P == 0 or AT == 0:
        return jnp.zeros((P, D), dtype=dtype), jnp.zeros((P, 1), dtype=dtype)

    if not packed and means2d.ndim >= 3:
        batch_img_shape = means2d.shape[:-2]
        n_imgs = int(math.prod(batch_img_shape))
        masks_norm = (
            None
            if masks is None
            else _normalize_tile_masks(
                masks, batch_img_shape, n_imgs, tile_height, tile_width, jnp.bool_
            ).reshape(n_imgs, tile_height, tile_width)
        )
        bg_shared = False
        bg_arg = (
            jnp.zeros((1, D), dtype=dtype)
            if backgrounds is None
            else _normalize_backgrounds(backgrounds, batch_img_shape, n_imgs, D, dtype).reshape(
                n_imgs, D
            )
        )
    else:
        masks_norm = (
            None
            if masks is None
            else jnp.asarray(masks, dtype=jnp.bool_).reshape(-1, tile_height, tile_width)
        )
        if backgrounds is None:
            bg_shared = False
            bg_arg = jnp.zeros((1, D), dtype=dtype)
        elif backgrounds.ndim == 1 or int(math.prod(backgrounds.shape[:-1])) == 1:
            bg_shared = True
            bg_arg = backgrounds.astype(dtype).reshape(1, D)
        else:
            bg_shared = False
            bg_arg = backgrounds.astype(dtype).reshape(-1, D)

    # Reconstruct (row, col, img, start, end) per original pixel purely in JAX (JIT-compatible)
    orig_rows, orig_cols, orig_imgs, orig_starts, orig_ends = _decode_sparse_pixels_jax(
        active_tiles,
        tile_offsets,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        tile_size,
        tile_width,
        tile_height,
        masks=masks_norm,
    )

    m2d_flat = means2d.reshape(-1, 2)
    con_flat = conics.reshape(-1, 3)
    col_flat = colors.reshape(-1, D)
    opa_flat = opacities.reshape(-1)
    M = m2d_flat.shape[0]
    n_isects = flatten_ids.shape[0]
    has_bg = backgrounds is not None
    bg_imgs = jnp.zeros_like(orig_imgs) if bg_shared else orig_imgs

    @jax.custom_vjp
    @vary_outputs
    def _sparse_rast(m2d, con, col, opa, bg):
        safe_m2d = jnp.concatenate([m2d, jnp.zeros((1, 2), dtype=dtype)], axis=0)
        safe_con = jnp.concatenate([con, jnp.zeros((1, 3), dtype=dtype)], axis=0)
        safe_col = jnp.concatenate([col, jnp.zeros((1, D), dtype=dtype)], axis=0)
        safe_opa = jnp.concatenate([opa, jnp.zeros((1,), dtype=dtype)], axis=0)
        safe_fids = jnp.concatenate([flatten_ids, jnp.array([M], dtype=jnp.int32)])

        def one_pixel(py, px, img_i, start, end):
            px_f = px.astype(dtype) + 0.5
            py_f = py.astype(dtype) + 0.5

            def cond(c):
                return (c[0] < end) & (c[2] > TRANSMITTANCE_THRESHOLD)

            def body(c):
                idx, acc, T, _ = c
                raw_g = safe_fids[idx]
                is_pad = raw_g < 0
                g = jnp.where(is_pad, M, raw_g)
                dx = safe_m2d[g, 0] - px_f
                dy = safe_m2d[g, 1] - py_f
                c0, c1, c2 = safe_con[g, 0], safe_con[g, 1], safe_con[g, 2]
                sigma = 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                vis = jnp.exp(-jnp.maximum(sigma, 0.0))
                alpha = jnp.minimum(MAX_ALPHA, safe_opa[g] * vis)
                valid = (~is_pad) & (sigma >= 0.0) & (alpha >= ALPHA_THRESHOLD)
                next_T = T * (1.0 - alpha)
                stop = is_pad | (valid & (next_T <= TRANSMITTANCE_THRESHOLD))
                take = valid & (~stop)
                fac = jnp.where(take, alpha * T, 0.0)
                return (
                    jnp.where(stop, end, idx + 1),
                    acc + fac * safe_col[g],
                    jnp.where(take, next_T, T),
                    jnp.where(take, idx, c[3]),
                )

            init = (
                start,
                jnp.zeros((D,), dtype=dtype),
                jnp.asarray(1.0, dtype=dtype),
                jnp.asarray(-1, dtype=jnp.int32),
            )
            init = vary_like(
                init, end, px_f, py_f, safe_m2d, safe_con, safe_col, safe_opa, safe_fids
            )
            _, acc, fT, last_id = jax.lax.while_loop(cond, body, init)
            if has_bg:
                acc = acc + fT * bg[img_i]
            return acc, 1.0 - fT, fT, last_id

        rgb, alpha, _, _ = jax.vmap(one_pixel)(
            orig_rows, orig_cols, bg_imgs, orig_starts, orig_ends
        )
        return rgb, alpha[:, None]

    def _sparse_fwd(m2d, con, col, opa, bg):
        safe_m2d = jnp.concatenate([m2d, jnp.zeros((1, 2), dtype=dtype)], axis=0)
        safe_con = jnp.concatenate([con, jnp.zeros((1, 3), dtype=dtype)], axis=0)
        safe_col = jnp.concatenate([col, jnp.zeros((1, D), dtype=dtype)], axis=0)
        safe_opa = jnp.concatenate([opa, jnp.zeros((1,), dtype=dtype)], axis=0)
        safe_fids = jnp.concatenate([flatten_ids, jnp.array([M], dtype=jnp.int32)])

        def one_pixel(py, px, img_i, start, end):
            px_f = px.astype(dtype) + 0.5
            py_f = py.astype(dtype) + 0.5

            def cond(c):
                return (c[0] < end) & (c[2] > TRANSMITTANCE_THRESHOLD)

            def body(c):
                idx, acc, T, last_id = c
                raw_g = safe_fids[idx]
                is_pad = raw_g < 0
                g = jnp.where(is_pad, M, raw_g)
                dx = safe_m2d[g, 0] - px_f
                dy = safe_m2d[g, 1] - py_f
                c0, c1, c2 = safe_con[g, 0], safe_con[g, 1], safe_con[g, 2]
                sigma = 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                vis = jnp.exp(-jnp.maximum(sigma, 0.0))
                alpha = jnp.minimum(MAX_ALPHA, safe_opa[g] * vis)
                valid = (~is_pad) & (sigma >= 0.0) & (alpha >= ALPHA_THRESHOLD)
                next_T = T * (1.0 - alpha)
                stop = is_pad | (valid & (next_T <= TRANSMITTANCE_THRESHOLD))
                take = valid & (~stop)
                fac = jnp.where(take, alpha * T, 0.0)
                return (
                    jnp.where(stop, end, idx + 1),
                    acc + fac * safe_col[g],
                    jnp.where(take, next_T, T),
                    jnp.where(take, idx, last_id),
                )

            init = (
                start,
                jnp.zeros((D,), dtype=dtype),
                jnp.asarray(1.0, dtype=dtype),
                jnp.asarray(-1, dtype=jnp.int32),
            )
            init = vary_like(
                init, end, px_f, py_f, safe_m2d, safe_con, safe_col, safe_opa, safe_fids
            )
            _, acc, fT, last_id = jax.lax.while_loop(cond, body, init)
            if has_bg:
                acc = acc + fT * bg[img_i]
            return acc, 1.0 - fT, fT, last_id

        rgb, alpha, fT, last_id = jax.vmap(one_pixel)(
            orig_rows, orig_cols, bg_imgs, orig_starts, orig_ends
        )
        return (rgb, alpha[:, None]), (m2d, con, col, opa, bg, fT, last_id)

    def _sparse_bwd(res, cotangents):
        m2d, con, col, opa, bg, fT, last_id = res
        v_rgb, v_alpha = cotangents
        v_a = v_alpha[:, 0]
        safe_m2d = jnp.concatenate([m2d, jnp.zeros((1, 2), dtype=dtype)], axis=0)
        safe_con = jnp.concatenate([con, jnp.zeros((1, 3), dtype=dtype)], axis=0)
        safe_col = jnp.concatenate([col, jnp.zeros((1, D), dtype=dtype)], axis=0)
        safe_opa = jnp.concatenate([opa, jnp.zeros((1,), dtype=dtype)], axis=0)
        safe_fids = jnp.concatenate([flatten_ids, jnp.array([M], dtype=jnp.int32)])

        rem = jnp.where(last_id >= orig_starts, last_id - orig_starts + 1, 0)
        max_steps = jnp.max(rem)
        px_f = orig_cols.astype(dtype) + 0.5
        py_f = orig_rows.astype(dtype) + 0.5
        if has_bg:
            v_bg = jnp.zeros_like(bg).at[bg_imgs].add(fT[:, None] * v_rgb)
            bg_dot = jnp.sum(bg[bg_imgs] * v_rgb, axis=-1)
        else:
            v_bg = jnp.zeros_like(bg)
            bg_dot = jnp.zeros((P,), dtype=dtype)

        init = (
            jnp.asarray(0, dtype=jnp.int32),
            fT,
            jnp.zeros((P, D), dtype=dtype),
            jnp.zeros((M + 1, 2), dtype=dtype),
            jnp.zeros((M + 1, 3), dtype=dtype),
            jnp.zeros((M + 1, D), dtype=dtype),
            jnp.zeros((M + 1,), dtype=dtype),
        )
        init = vary_like(
            init, *res, *cotangents, flatten_ids, orig_rows, orig_cols, orig_starts, bg_imgs
        )

        def cond(c):
            return c[0] < max_steps

        def body(c):
            step, T, buf, vm, vc, vcol, vop = c
            idx = last_id - step
            in_r = (last_id >= orig_starts) & (idx >= orig_starts)
            raw_g = safe_fids[jnp.where(in_r, idx, n_isects)]
            is_pad = raw_g < 0
            g = jnp.where(is_pad, M, raw_g)
            dx = safe_m2d[g, 0] - px_f
            dy = safe_m2d[g, 1] - py_f
            c0, c1, c2 = safe_con[g, 0], safe_con[g, 1], safe_con[g, 2]
            sigma = 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
            vis = jnp.exp(-jnp.maximum(sigma, 0.0))
            opac = safe_opa[g]
            raw_a = opac * vis
            a = jnp.minimum(MAX_ALPHA, raw_a)
            valid = in_r & (~is_pad) & (sigma >= 0.0) & (a >= ALPHA_THRESHOLD)
            ra = 1.0 / jnp.maximum(MIN_ONE_MINUS_ALPHA, 1.0 - a)
            T_b = jnp.where(valid, T * ra, T)
            fac = jnp.where(valid, a * T_b, 0.0)
            col_g = safe_col[g]
            va_term = jnp.where(
                valid,
                jnp.sum((col_g * T_b[:, None] - buf * ra[:, None]) * v_rgb, axis=-1)
                + fT * ra * (v_a - bg_dot),
                0.0,
            )
            unclamped = valid & (raw_a <= MAX_ALPHA)
            vs = jnp.where(unclamped, -raw_a * va_term, 0.0)
            slot = jnp.where(valid, g, M)
            vcol = vcol.at[slot].add(fac[:, None] * v_rgb)
            vop = vop.at[slot].add(jnp.where(unclamped, vis * va_term, 0.0))
            vc = vc.at[slot].add(
                jnp.stack([0.5 * vs * dx * dx, vs * dx * dy, 0.5 * vs * dy * dy], axis=-1)
            )
            vm = vm.at[slot].add(
                jnp.stack([vs * (c0 * dx + c1 * dy), vs * (c1 * dx + c2 * dy)], axis=-1)
            )
            return step + 1, T_b, buf + col_g * fac[:, None], vm, vc, vcol, vop

        _, _, _, vm, vc, vcol, vop = jax.lax.while_loop(cond, body, init)
        return vm[:M], vc[:M], vcol[:M], vop[:M], v_bg

    _sparse_rast.defvjp(vma_fwd(_sparse_fwd), vma_bwd(_sparse_bwd))
    return _sparse_rast(m2d_flat, con_flat, col_flat, opa_flat, bg_arg)


def _decode_sparse_pixels_jax(
    active_tiles: Array,
    tile_offsets: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    masks: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Pure-JAX bitmask decoder recovering original-order (row, col, img, start, end)."""
    P = int(pixel_map.shape[0])
    if P == 0:
        z = jnp.zeros((0,), dtype=jnp.int32)
        return z, z, z, z, z

    word_bits = 64 if tile_pixel_mask.dtype == jnp.uint64 else 32
    mask_dtype = tile_pixel_mask.dtype
    at_i32 = jnp.asarray(active_tiles, dtype=jnp.int32)
    t_off = jnp.asarray(tile_offsets, dtype=jnp.int32)
    cumsum = jnp.asarray(tile_pixel_cumsum, dtype=jnp.int32)
    pmap = jnp.asarray(pixel_map, dtype=jnp.int32)

    s_idx = jnp.arange(P, dtype=jnp.int32)
    t_idx = jnp.searchsorted(cumsum, s_idx, side="right")
    prev_cnt = jnp.where(t_idx > 0, cumsum[jnp.maximum(t_idx - 1, 0)], 0)
    rank_in_tile = s_idx - prev_cnt

    bit_pos = jnp.arange(tile_size * tile_size, dtype=jnp.int32)
    w_pos = bit_pos // word_bits
    b_pos = (bit_pos % word_bits).astype(mask_dtype)

    def _find_pit(ti: Array, rank: Array) -> Array:
        words = tile_pixel_mask[ti, w_pos]
        is_set = ((words >> b_pos) & jnp.asarray(1, dtype=mask_dtype)) != 0
        ranks = jnp.cumsum(is_set.astype(jnp.int32)) - 1
        return jnp.argmax(is_set & (ranks == rank)).astype(jnp.int32)

    pits = jax.vmap(_find_pit)(t_idx, rank_in_tile)
    tids = at_i32[t_idx]
    tiles_per_img = tile_height * tile_width
    sorted_imgs = tids // tiles_per_img
    rem = tids % tiles_per_img
    ty = rem // tile_width
    tx = rem % tile_width
    sorted_rows = ty * tile_size + pits // tile_size
    sorted_cols = tx * tile_size + pits % tile_size
    sorted_starts = t_off[t_idx]
    sorted_ends = t_off[t_idx + 1]
    if masks is not None:
        m_img = jnp.zeros_like(sorted_imgs) if masks.shape[0] == 1 else sorted_imgs
        enabled = masks[m_img, ty, tx]
        sorted_ends = jnp.where(enabled, sorted_ends, sorted_starts)

    inv_pmap = jnp.zeros((P,), dtype=jnp.int32).at[pmap].set(s_idx)
    return (
        sorted_rows[inv_pmap],
        sorted_cols[inv_pmap],
        sorted_imgs[inv_pmap],
        sorted_starts[inv_pmap],
        sorted_ends[inv_pmap],
    )


def _trace_num_contrib_pixel(
    safe_m2d: Array,
    safe_con: Array,
    safe_opa: Array,
    safe_fids: Array,
    m_sentinel: int,
    start: Array,
    end: Array,
    px: Array,
    py: Array,
) -> tuple[Array, Array]:
    px_f = px.astype(jnp.float32) + 0.5
    py_f = py.astype(jnp.float32) + 0.5

    def cond(c):
        return (c[0] < end) & (c[1] > TRANSMITTANCE_THRESHOLD)

    def body(c):
        idx, T, cnt = c
        raw_g = safe_fids[idx]
        is_pad = raw_g < 0
        g = jnp.where(is_pad, m_sentinel, raw_g)
        dx = safe_m2d[g, 0] - px_f
        dy = safe_m2d[g, 1] - py_f
        sigma = (
            0.5 * (safe_con[g, 0] * dx * dx + safe_con[g, 2] * dy * dy) + safe_con[g, 1] * dx * dy
        )
        alpha = jnp.minimum(MAX_ALPHA, safe_opa[g] * jnp.exp(-jnp.maximum(sigma, 0.0)))
        valid = (~is_pad) & (sigma >= 0.0) & (alpha >= ALPHA_THRESHOLD)
        next_T = T * (1.0 - alpha)
        stop = is_pad | (valid & (next_T <= TRANSMITTANCE_THRESHOLD))
        take = valid & (~stop)
        return (
            jnp.where(stop, end, idx + 1),
            jnp.where(take, next_T, T),
            jnp.where(take, cnt + 1, cnt),
        )

    init = (start, jnp.asarray(1.0, dtype=jnp.float32), jnp.asarray(0, dtype=jnp.int32))
    init = vary_like(init, end, px_f, py_f, safe_m2d, safe_con, safe_opa, safe_fids)
    _, final_T, cnt = jax.lax.while_loop(cond, body, init)
    return cnt, 1.0 - final_T


def _trace_contrib_ids_pixel(
    safe_m2d: Array,
    safe_con: Array,
    safe_opa: Array,
    safe_fids: Array,
    m_sentinel: int,
    start: Array,
    end: Array,
    px: Array,
    py: Array,
    k_cap: int,
    n_gauss: int | None,
) -> tuple[Array, Array]:
    px_f = px.astype(jnp.float32) + 0.5
    py_f = py.astype(jnp.float32) + 0.5

    def cond(c):
        return (c[0] < end) & (c[1] > TRANSMITTANCE_THRESHOLD)

    def body(c):
        idx, T, cnt, out_ids, out_w = c
        raw_g = safe_fids[idx]
        is_pad = raw_g < 0
        g = jnp.where(is_pad, m_sentinel, raw_g)
        dx = safe_m2d[g, 0] - px_f
        dy = safe_m2d[g, 1] - py_f
        sigma = (
            0.5 * (safe_con[g, 0] * dx * dx + safe_con[g, 2] * dy * dy) + safe_con[g, 1] * dx * dy
        )
        alpha = jnp.minimum(MAX_ALPHA, safe_opa[g] * jnp.exp(-jnp.maximum(sigma, 0.0)))
        valid = (~is_pad) & (sigma >= 0.0) & (alpha >= ALPHA_THRESHOLD)
        next_T = T * (1.0 - alpha)
        stop = is_pad | (valid & (next_T <= TRANSMITTANCE_THRESHOLD))
        take = valid & (~stop)
        write = take & (cnt < k_cap)
        slot = jnp.minimum(cnt, max(k_cap - 1, 0))
        gid = g if n_gauss is None else (g % n_gauss)
        out_ids = jnp.where(write, out_ids.at[slot].set(gid), out_ids)
        out_w = jnp.where(write, out_w.at[slot].set(alpha * T), out_w)
        return (
            jnp.where(stop, end, idx + 1),
            jnp.where(take, next_T, T),
            jnp.where(take, cnt + 1, cnt),
            out_ids,
            out_w,
        )

    init_ids = jnp.full((k_cap,), -1, dtype=jnp.int32)
    init_w = jnp.zeros((k_cap,), dtype=jnp.float32)
    if k_cap == 0:
        return init_ids, init_w
    init = (
        start,
        jnp.asarray(1.0, dtype=jnp.float32),
        jnp.asarray(0, dtype=jnp.int32),
        init_ids,
        init_w,
    )
    init = vary_like(init, end, px_f, py_f, safe_m2d, safe_con, safe_opa, safe_fids)
    _, _, _, ids, ws = jax.lax.while_loop(cond, body, init)
    return ids, ws


def _trace_top_k_pixel(
    safe_m2d: Array,
    safe_con: Array,
    safe_opa: Array,
    safe_fids: Array,
    m_sentinel: int,
    start: Array,
    end: Array,
    px: Array,
    py: Array,
    k_samples: int,
    n_gauss: int | None,
) -> tuple[Array, Array]:
    init_ids = jnp.full((k_samples,), -1, dtype=jnp.int32)
    init_w = jnp.zeros((k_samples,), dtype=jnp.float32)
    if k_samples <= 0:
        return init_ids, init_w
    px_f = px.astype(jnp.float32) + 0.5
    py_f = py.astype(jnp.float32) + 0.5
    init_ord = jnp.full((k_samples,), 0x3FFFFFFF, dtype=jnp.int32)

    def cond(c):
        return (c[0] < end) & (c[1] > TRANSMITTANCE_THRESHOLD)

    def body(c):
        idx, T, step_ord, cnt, ids, ws, ords = c
        raw_g = safe_fids[idx]
        is_pad = raw_g < 0
        g = jnp.where(is_pad, m_sentinel, raw_g)
        dx = safe_m2d[g, 0] - px_f
        dy = safe_m2d[g, 1] - py_f
        sigma = (
            0.5 * (safe_con[g, 0] * dx * dx + safe_con[g, 2] * dy * dy) + safe_con[g, 1] * dx * dy
        )
        alpha = jnp.minimum(MAX_ALPHA, safe_opa[g] * jnp.exp(-jnp.maximum(sigma, 0.0)))
        valid = (~is_pad) & (sigma >= 0.0) & (alpha >= ALPHA_THRESHOLD)
        next_T = T * (1.0 - alpha)
        stop = is_pad | (valid & (next_T <= TRANSMITTANCE_THRESHOLD))
        take = valid & (~stop)
        w = alpha * T
        gid = g if n_gauss is None else (g % n_gauss)

        min_pos = jnp.argmin(ws)
        has_room = cnt < k_samples
        replace = take & (has_room | (w > ws[min_pos]))
        slot = jnp.where(has_room, jnp.minimum(cnt, k_samples - 1), min_pos)

        ids = jnp.where(replace, ids.at[slot].set(gid), ids)
        ws = jnp.where(replace, ws.at[slot].set(w), ws)
        ords = jnp.where(replace, ords.at[slot].set(step_ord), ords)
        return (
            jnp.where(stop, end, idx + 1),
            jnp.where(take, next_T, T),
            jnp.where(take, step_ord + 1, step_ord),
            jnp.where(take, jnp.minimum(cnt + 1, k_samples), cnt),
            ids,
            ws,
            ords,
        )

    init = (
        start,
        jnp.asarray(1.0, dtype=jnp.float32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        init_ids,
        init_w,
        init_ord,
    )
    init = vary_like(init, end, px_f, py_f, safe_m2d, safe_con, safe_opa, safe_fids)
    _, _, _, _, ids, ws, ords = jax.lax.while_loop(cond, body, init)
    order = jnp.argsort(ords, stable=True)
    return ids[order], ws[order]


def _prep_contrib_buffers(
    means2d: Array, conics: Array, opacities: Array, flatten_ids: Array
) -> tuple[Array, Array, Array, Array, int]:
    m2d = jnp.asarray(means2d, dtype=jnp.float32).reshape(-1, 2)
    con = jnp.asarray(conics, dtype=jnp.float32).reshape(-1, 3)
    opa = jnp.asarray(opacities, dtype=jnp.float32).reshape(-1)
    m_cnt = int(m2d.shape[0])
    safe_m2d = jnp.concatenate([m2d, jnp.zeros((1, 2), dtype=jnp.float32)], axis=0)
    safe_con = jnp.concatenate([con, jnp.zeros((1, 3), dtype=jnp.float32)], axis=0)
    safe_opa = jnp.concatenate([opa, jnp.zeros((1,), dtype=jnp.float32)], axis=0)
    safe_fids = jnp.concatenate(
        [jnp.asarray(flatten_ids, dtype=jnp.int32), jnp.array([m_cnt], dtype=jnp.int32)]
    )
    return safe_m2d, safe_con, safe_opa, safe_fids, m_cnt


def _rasterize_num_contributing_gaussians(
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_offsets: Array,
    flatten_ids: Array,
    packed: bool = False,
) -> tuple[Array, Array]:
    del packed
    offsets = jnp.asarray(tile_offsets, dtype=jnp.int32)
    batch_shape = offsets.shape[:-2]
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(batch_shape)) if batch_shape else 1
    offsets_flat = offsets.reshape(-1)
    n_isects = int(flatten_ids.shape[0])
    ends_flat = jnp.concatenate([offsets_flat[1:], jnp.array([n_isects], dtype=jnp.int32)])
    safe_m2d, safe_con, safe_opa, safe_fids, m_cnt = _prep_contrib_buffers(
        means2d, conics, opacities, flatten_ids
    )

    def _pix(img_i, py, px):
        tid = img_i * (TH * TW) + (py // tile_size) * TW + (px // tile_size)
        return _trace_num_contrib_pixel(
            safe_m2d,
            safe_con,
            safe_opa,
            safe_fids,
            m_cnt,
            offsets_flat[tid],
            ends_flat[tid],
            px,
            py,
        )

    counts, alphas = jax.vmap(
        jax.vmap(jax.vmap(_pix, in_axes=(None, None, 0)), in_axes=(None, 0, None)),
        in_axes=(0, None, None),
    )(
        jnp.arange(n_imgs, dtype=jnp.int32),
        jnp.arange(image_height, dtype=jnp.int32),
        jnp.arange(image_width, dtype=jnp.int32),
    )
    return (
        counts.reshape(*batch_shape, image_height, image_width),
        alphas.reshape(*batch_shape, image_height, image_width),
    )


def _rasterize_contributing_gaussian_ids(
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_offsets: Array,
    flatten_ids: Array,
    num_contributing_gaussians: Array,
    packed: bool = False,
) -> tuple[Array, Array]:
    offsets = jnp.asarray(tile_offsets, dtype=jnp.int32)
    batch_shape = offsets.shape[:-2]
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(batch_shape)) if batch_shape else 1
    offsets_flat = offsets.reshape(-1)
    n_isects = int(flatten_ids.shape[0])
    ends_flat = jnp.concatenate([offsets_flat[1:], jnp.array([n_isects], dtype=jnp.int32)])
    safe_m2d, safe_con, safe_opa, safe_fids, m_cnt = _prep_contrib_buffers(
        means2d, conics, opacities, flatten_ids
    )
    n_gauss = None if packed else int(opacities.shape[-1])
    if num_contributing_gaussians.size == 0:
        K = 0
    elif isinstance(num_contributing_gaussians, jax.core.Tracer):
        K = min(n_gauss if n_gauss is not None else int(opacities.size), n_isects)
    else:
        K = int(jnp.max(num_contributing_gaussians))

    def _pix(img_i, py, px):
        tid = img_i * (TH * TW) + (py // tile_size) * TW + (px // tile_size)
        return _trace_contrib_ids_pixel(
            safe_m2d,
            safe_con,
            safe_opa,
            safe_fids,
            m_cnt,
            offsets_flat[tid],
            ends_flat[tid],
            px,
            py,
            K,
            n_gauss,
        )

    out_ids, out_w = jax.vmap(
        jax.vmap(jax.vmap(_pix, in_axes=(None, None, 0)), in_axes=(None, 0, None)),
        in_axes=(0, None, None),
    )(
        jnp.arange(n_imgs, dtype=jnp.int32),
        jnp.arange(image_height, dtype=jnp.int32),
        jnp.arange(image_width, dtype=jnp.int32),
    )
    return (
        out_ids.reshape(*batch_shape, image_height, image_width, K),
        out_w.reshape(*batch_shape, image_height, image_width, K),
    )


def _rasterize_top_contributing_gaussian_ids(
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_offsets: Array,
    flatten_ids: Array,
    num_depth_samples: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    offsets = jnp.asarray(tile_offsets, dtype=jnp.int32)
    batch_shape = offsets.shape[:-2]
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(batch_shape)) if batch_shape else 1
    offsets_flat = offsets.reshape(-1)
    n_isects = int(flatten_ids.shape[0])
    ends_flat = jnp.concatenate([offsets_flat[1:], jnp.array([n_isects], dtype=jnp.int32)])
    safe_m2d, safe_con, safe_opa, safe_fids, m_cnt = _prep_contrib_buffers(
        means2d, conics, opacities, flatten_ids
    )
    n_gauss = None if packed else int(opacities.shape[-1])
    S = int(num_depth_samples)

    def _pix(img_i, py, px):
        tid = img_i * (TH * TW) + (py // tile_size) * TW + (px // tile_size)
        return _trace_top_k_pixel(
            safe_m2d,
            safe_con,
            safe_opa,
            safe_fids,
            m_cnt,
            offsets_flat[tid],
            ends_flat[tid],
            px,
            py,
            S,
            n_gauss,
        )

    out_ids, out_w = jax.vmap(
        jax.vmap(jax.vmap(_pix, in_axes=(None, None, 0)), in_axes=(None, 0, None)),
        in_axes=(0, None, None),
    )(
        jnp.arange(n_imgs, dtype=jnp.int32),
        jnp.arange(image_height, dtype=jnp.int32),
        jnp.arange(image_width, dtype=jnp.int32),
    )
    return (
        out_ids.reshape(*batch_shape, image_height, image_width, S),
        out_w.reshape(*batch_shape, image_height, image_width, S),
    )


def _rasterize_num_contributing_gaussians_sparse(
    means2d: Array,
    conics: Array,
    opacities: Array,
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
    packed: bool = False,
) -> tuple[Array, Array]:
    del image_width, image_height, packed
    rows, cols, _, starts, ends = _decode_sparse_pixels_jax(
        active_tiles,
        tile_offsets,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        tile_size,
        tile_width,
        tile_height,
    )
    if int(rows.shape[0]) == 0:
        return jnp.zeros((0,), dtype=jnp.int32), jnp.zeros((0,), dtype=jnp.float32)
    safe_m2d, safe_con, safe_opa, safe_fids, m_cnt = _prep_contrib_buffers(
        means2d, conics, opacities, flatten_ids
    )
    return jax.vmap(
        lambda s, e, px, py: _trace_num_contrib_pixel(
            safe_m2d, safe_con, safe_opa, safe_fids, m_cnt, s, e, px, py
        )
    )(starts, ends, cols, rows)


def _rasterize_contributing_gaussian_ids_sparse(
    means2d: Array,
    conics: Array,
    opacities: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    num_contributing_gaussians: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    del image_width, image_height
    rows, cols, _, starts, ends = _decode_sparse_pixels_jax(
        active_tiles,
        tile_offsets,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        tile_size,
        tile_width,
        tile_height,
    )
    P = int(rows.shape[0])
    n_gauss = None if packed else int(opacities.shape[-1])
    if P == 0:
        return jnp.zeros((0, 0), dtype=jnp.int32), jnp.zeros((0, 0), dtype=jnp.float32)
    if isinstance(num_contributing_gaussians, jax.core.Tracer):
        K = min(n_gauss if n_gauss is not None else int(opacities.size), int(flatten_ids.shape[0]))
    else:
        K = int(jnp.max(num_contributing_gaussians))
    safe_m2d, safe_con, safe_opa, safe_fids, m_cnt = _prep_contrib_buffers(
        means2d, conics, opacities, flatten_ids
    )
    return jax.vmap(
        lambda s, e, px, py: _trace_contrib_ids_pixel(
            safe_m2d, safe_con, safe_opa, safe_fids, m_cnt, s, e, px, py, K, n_gauss
        )
    )(starts, ends, cols, rows)


def _rasterize_top_contributing_gaussian_ids_sparse(
    means2d: Array,
    conics: Array,
    opacities: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    num_depth_samples: int,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    del image_width, image_height
    rows, cols, _, starts, ends = _decode_sparse_pixels_jax(
        active_tiles,
        tile_offsets,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        tile_size,
        tile_width,
        tile_height,
    )
    P = int(rows.shape[0])
    S = int(num_depth_samples)
    if P == 0:
        return jnp.zeros((0, S), dtype=jnp.int32), jnp.zeros((0, S), dtype=jnp.float32)
    safe_m2d, safe_con, safe_opa, safe_fids, m_cnt = _prep_contrib_buffers(
        means2d, conics, opacities, flatten_ids
    )
    n_gauss = None if packed else int(opacities.shape[-1])
    return jax.vmap(
        lambda s, e, px, py: _trace_top_k_pixel(
            safe_m2d, safe_con, safe_opa, safe_fids, m_cnt, s, e, px, py, S, n_gauss
        )
    )(starts, ends, cols, rows)
