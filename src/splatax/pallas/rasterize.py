"""Pallas-Triton GPU 3DGS tile-sorted forward & analytical backward rasterizer."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from .._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)

_NEG_LOG2E: float = -1.4426950408889634
_FWD_CHUNK: int = 16


def _subtile_shape(tile_size: int, target_h: int, target_w: int) -> tuple[int, int, int, int]:
    sub_h = min(tile_size, target_h)
    sub_w = min(tile_size, target_w)
    return sub_h, sub_w, tile_size // sub_h, tile_size // sub_w


def _forward_3dgs_pallas(
    m2d_1d: Array,
    con_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    pc_1d: Array,
    *,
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
) -> tuple[Array, Array, Array, Array]:
    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_w = 16 if cdim <= 4 else 8
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    last_isect = max(n_isects - 1, 0)

    def kernel(
        m2d_ref,
        con_ref,
        col_ref,
        opa_ref,
        off_ref,
        fid_ref,
        bg_ref,
        msk_ref,
        pc_ref,
        out_rgb_ref,
        out_alpha_ref,
        out_final_t_ref,
        out_last_local_ref,
    ):
        tile_global = pl.program_id(0)
        sub_id = pl.program_id(1)
        sub_y = sub_id // jnp.int32(subs_x)
        sub_x = sub_id % jnp.int32(subs_x)
        img_id = tile_global // jnp.int32(num_tiles_per_img)
        tile_local = tile_global % jnp.int32(num_tiles_per_img)
        ty = tile_local // jnp.int32(tw)
        tx = tile_local % jnp.int32(tw)

        start = off_ref[tile_global]
        next_t = jnp.minimum(tile_global + jnp.int32(1), jnp.int32(total_tiles - 1))
        next_off = off_ref[next_t]
        if has_pair_count:
            last_end = jnp.clip(pc_ref[0], jnp.int32(0), jnp.int32(n_isects))
        else:
            last_end = jnp.int32(n_isects)
        end = jnp.where(tile_global + jnp.int32(1) < jnp.int32(total_tiles), next_off, last_end)
        if has_mask:
            end = jnp.where(msk_ref[tile_global] != 0, end, start)

        idx_flat = jnp.arange(n_pix, dtype=jnp.int32)
        ly = idx_flat // jnp.int32(sub_w)
        lx = idx_flat % jnp.int32(sub_w)
        ys = ty * jnp.int32(tile_size) + sub_y * jnp.int32(sub_h) + ly
        xs = tx * jnp.int32(tile_size) + sub_x * jnp.int32(sub_w) + lx
        in_img = (ys < jnp.int32(height)) & (xs < jnp.int32(width))
        pix_idx = (img_id * jnp.int32(height) + ys) * jnp.int32(width) + xs
        px_f = xs.astype(jnp.float32) + jnp.float32(0.5)
        py_f = ys.astype(jnp.float32) + jnp.float32(0.5)

        acc0 = tuple(jnp.zeros((n_pix,), dtype=jnp.float32) for _ in range(cdim))
        t0 = jnp.ones((n_pix,), dtype=jnp.float32)
        done0 = ~in_img
        last0 = jnp.full((n_pix,), jnp.int32(-1), dtype=jnp.int32)

        def cond(carry):
            idx, _, _, done, _ = carry
            return (idx < end) & (jnp.max((~done).astype(jnp.int32)) > jnp.int32(0))

        def body(carry):
            idx, acc, T, done, last_local = carry

            def step_k(k, st):
                acc_s, T_s, done_s, last_s = st
                cur = idx + jnp.int32(k)
                valid = cur < end
                cur_safe = jnp.minimum(cur, jnp.int32(last_isect))
                g = jnp.where(valid, fid_ref[cur_safe], jnp.int32(-1))
                g_neg = g < jnp.int32(0)
                gs = jnp.maximum(g, jnp.int32(0))
                mx = m2d_ref[gs * jnp.int32(2)]
                my = m2d_ref[gs * jnp.int32(2) + jnp.int32(1)]
                c0 = con_ref[gs * jnp.int32(3)]
                c1 = con_ref[gs * jnp.int32(3) + jnp.int32(1)]
                c2 = con_ref[gs * jnp.int32(3) + jnp.int32(2)]
                op = opa_ref[gs]

                dx = mx - px_f
                dy = my - py_f
                sigma = jnp.float32(0.5) * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                alpha = jnp.minimum(
                    jnp.float32(MAX_ALPHA),
                    op * jnp.exp2(jnp.float32(_NEG_LOG2E) * jnp.maximum(sigma, jnp.float32(0.0))),
                )
                hit = (
                    (~done_s)
                    & (~g_neg)
                    & (sigma >= jnp.float32(0.0))
                    & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                )
                next_T = T_s * (jnp.float32(1.0) - alpha)
                term = hit & (next_T <= jnp.float32(TRANSMITTANCE_THRESHOLD))
                contrib = hit & (~term)
                fac = jnp.where(contrib, alpha * T_s, jnp.float32(0.0))

                base_c = gs * jnp.int32(cdim)
                acc_n = tuple(acc_s[c] + fac * col_ref[base_c + jnp.int32(c)] for c in range(cdim))
                T_n = jnp.where(contrib, next_T, T_s)
                last_n = jnp.where(contrib, cur - start, last_s)
                done_n = done_s | g_neg | term
                return (acc_n, T_n, done_n, last_n)

            acc_n, T_n, done_n, last_n = lax.fori_loop(
                0, _FWD_CHUNK, step_k, (acc, T, done, last_local)
            )
            return (idx + jnp.int32(_FWD_CHUNK), acc_n, T_n, done_n, last_n)

        if n_isects > 0:
            _, acc, T, _, last_local = lax.while_loop(cond, body, (start, acc0, t0, done0, last0))
        else:
            acc, T, last_local = acc0, t0, last0

        for c in range(cdim):
            val = acc[c]
            if has_bg:
                val = val + T * bg_ref[img_id * jnp.int32(cdim) + jnp.int32(c)]
            plgpu.store(out_rgb_ref.at[pix_idx * jnp.int32(cdim) + jnp.int32(c)], val, mask=in_img)
        plgpu.store(out_alpha_ref.at[pix_idx], jnp.float32(1.0) - T, mask=in_img)
        if save_bwd_state:
            plgpu.store(out_final_t_ref.at[pix_idx], T, mask=in_img)
            plgpu.store(out_last_local_ref.at[pix_idx], last_local, mask=in_img)

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.int32),
        ),
        grid=(total_tiles, subs_per_tile),
        compiler_params=plgpu.CompilerParams(num_warps=1, num_stages=2),
    )(m2d_1d, con_1d, col_1d, opa_1d, off_1d, fid_1d, bg_1d, msk_1d, pc_1d)


def _backward_3dgs_pallas(
    m2d_1d: Array,
    con_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    final_t_1d: Array,
    last_local_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    *,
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
    compute_absgrad: bool,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    m_alloc = max(m_count, 1)
    bg_alloc = n_imgs * cdim if has_bg else 1
    abs_alloc = m_alloc * 2 if compute_absgrad else 1

    g_m2d_0 = jnp.zeros((m_alloc * 2,), dtype=jnp.float32)
    g_con_0 = jnp.zeros((m_alloc * 3,), dtype=jnp.float32)
    g_col_0 = jnp.zeros((m_alloc * cdim,), dtype=jnp.float32)
    g_opa_0 = jnp.zeros((m_alloc,), dtype=jnp.float32)
    g_bg_0 = jnp.zeros((bg_alloc,), dtype=jnp.float32)
    g_abs_0 = jnp.zeros((abs_alloc,), dtype=jnp.float32)

    if n_isects == 0 and not has_bg:
        return g_m2d_0, g_con_0, g_col_0, g_opa_0, g_bg_0, g_abs_0

    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_w = 16 if cdim <= 4 else 8
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w

    def kernel(
        m2d_ref,
        con_ref,
        col_ref,
        opa_ref,
        off_ref,
        fid_ref,
        bg_ref,
        msk_ref,
        ft_ref,
        ll_ref,
        vrgb_ref,
        va_ref,
        _gm_in,
        _gc_in,
        _gcol_in,
        _gop_in,
        _gbg_in,
        _gabs_in,
        g_m2d_ref,
        g_con_ref,
        g_col_ref,
        g_opa_ref,
        g_bg_ref,
        g_abs_ref,
    ):
        del _gm_in, _gc_in, _gcol_in, _gop_in, _gbg_in, _gabs_in
        tile_global = pl.program_id(0)
        sub_id = pl.program_id(1)
        sub_y = sub_id // jnp.int32(subs_x)
        sub_x = sub_id % jnp.int32(subs_x)
        img_id = tile_global // jnp.int32(num_tiles_per_img)
        tile_local = tile_global % jnp.int32(num_tiles_per_img)
        ty = tile_local // jnp.int32(tw)
        tx = tile_local % jnp.int32(tw)

        idx_flat = jnp.arange(n_pix, dtype=jnp.int32)
        ly = idx_flat // jnp.int32(sub_w)
        lx = idx_flat % jnp.int32(sub_w)
        ys = ty * jnp.int32(tile_size) + sub_y * jnp.int32(sub_h) + ly
        xs = tx * jnp.int32(tile_size) + sub_x * jnp.int32(sub_w) + lx
        in_img = (ys < jnp.int32(height)) & (xs < jnp.int32(width))
        pix_idx = (img_id * jnp.int32(height) + ys) * jnp.int32(width) + xs
        px_f = xs.astype(jnp.float32) + jnp.float32(0.5)
        py_f = ys.astype(jnp.float32) + jnp.float32(0.5)

        start = off_ref[tile_global]
        my_last = plgpu.load(ll_ref.at[pix_idx], mask=in_img, other=jnp.int32(-1))
        if has_mask:
            my_last = jnp.where(msk_ref[tile_global] != 0, my_last, jnp.int32(-1))
        T_final = plgpu.load(ft_ref.at[pix_idx], mask=in_img, other=jnp.float32(1.0))
        v_a = plgpu.load(va_ref.at[pix_idx], mask=in_img, other=jnp.float32(0.0))

        vr = tuple(
            plgpu.load(
                vrgb_ref.at[pix_idx * jnp.int32(cdim) + jnp.int32(c)],
                mask=in_img,
                other=jnp.float32(0.0),
            )
            for c in range(cdim)
        )
        z1d = jnp.zeros((n_pix,), dtype=jnp.float32)
        bg_dot = z1d
        if has_bg:
            for c in range(cdim):
                bg_c = bg_ref[img_id * jnp.int32(cdim) + jnp.int32(c)]
                bg_dot = bg_dot + bg_c * vr[c]
                bg_grad = jnp.sum(jnp.where(in_img, T_final * vr[c], jnp.float32(0.0)))
                plgpu.atomic_add(
                    g_bg_ref,
                    (img_id * jnp.int32(cdim) + jnp.int32(c),),
                    bg_grad,
                    mask=(bg_grad != jnp.float32(0.0)),
                )

        if n_isects > 0:
            block_max_last = jnp.max(my_last)
            buf0 = tuple(z1d for _ in range(cdim))

            def cond(carry):
                step, _, _ = carry
                return step >= jnp.int32(0)

            def body(carry):
                step, T, buf = carry
                g = fid_ref[start + step]
                gs = jnp.maximum(g, jnp.int32(0))
                mx = m2d_ref[gs * jnp.int32(2)]
                my = m2d_ref[gs * jnp.int32(2) + jnp.int32(1)]
                c0 = con_ref[gs * jnp.int32(3)]
                c1 = con_ref[gs * jnp.int32(3) + jnp.int32(1)]
                c2 = con_ref[gs * jnp.int32(3) + jnp.int32(2)]
                op = opa_ref[gs]

                dx = mx - px_f
                dy = my - py_f
                sigma = jnp.float32(0.5) * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                vis = jnp.exp2(jnp.float32(_NEG_LOG2E) * jnp.maximum(sigma, jnp.float32(0.0)))
                raw_alpha = op * vis
                alpha = jnp.minimum(jnp.float32(MAX_ALPHA), raw_alpha)
                hit = (
                    (g >= jnp.int32(0))
                    & in_img
                    & (step <= my_last)
                    & (sigma >= jnp.float32(0.0))
                    & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                )
                any_hit = jnp.max(hit.astype(jnp.int32)) > jnp.int32(0)

                def _do_hit(_):
                    ra = jnp.float32(1.0) / jnp.maximum(
                        jnp.float32(MIN_ONE_MINUS_ALPHA), jnp.float32(1.0) - alpha
                    )
                    T_prev = jnp.where(hit, T * ra, T)
                    fac = jnp.where(hit, alpha * T_prev, jnp.float32(0.0))
                    va_term = T_final * ra * (v_a - bg_dot) if has_bg else T_final * ra * v_a
                    base_c = gs * jnp.int32(cdim)
                    buf_list = []
                    for c in range(cdim):
                        col_c = col_ref[base_c + jnp.int32(c)]
                        gc_sum = jnp.sum(fac * vr[c])
                        plgpu.atomic_add(
                            g_col_ref,
                            (base_c + jnp.int32(c),),
                            gc_sum,
                            mask=(gc_sum != jnp.float32(0.0)),
                        )
                        va_term = va_term + (col_c * T_prev - buf[c] * ra) * vr[c]
                        buf_list.append(buf[c] + col_c * fac)

                    unclamped = hit & (raw_alpha <= jnp.float32(MAX_ALPHA))
                    va_m = jnp.where(unclamped, va_term, jnp.float32(0.0))
                    v_sigma = jnp.float32(-1.0) * raw_alpha * va_m
                    vx = v_sigma * dx
                    vy = v_sigma * dy
                    g_op = jnp.sum(vis * va_m)
                    g_c0 = jnp.sum(jnp.float32(0.5) * vx * dx)
                    g_c1 = jnp.sum(vx * dy)
                    g_c2 = jnp.sum(jnp.float32(0.5) * vy * dy)
                    if compute_absgrad:
                        gmx_pix = c0 * vx + c1 * vy
                        gmy_pix = c1 * vx + c2 * vy
                        g_mx = jnp.sum(gmx_pix)
                        g_my = jnp.sum(gmy_pix)
                        g_ax = jnp.sum(jnp.abs(gmx_pix))
                        g_ay = jnp.sum(jnp.abs(gmy_pix))
                        plgpu.atomic_add(
                            g_abs_ref, (gs * jnp.int32(2),), g_ax, mask=(g_ax != jnp.float32(0.0))
                        )
                        plgpu.atomic_add(
                            g_abs_ref,
                            (gs * jnp.int32(2) + jnp.int32(1),),
                            g_ay,
                            mask=(g_ay != jnp.float32(0.0)),
                        )
                    else:
                        svx = jnp.sum(vx)
                        svy = jnp.sum(vy)
                        g_mx = c0 * svx + c1 * svy
                        g_my = c1 * svx + c2 * svy

                    plgpu.atomic_add(
                        g_m2d_ref, (gs * jnp.int32(2),), g_mx, mask=(g_mx != jnp.float32(0.0))
                    )
                    plgpu.atomic_add(
                        g_m2d_ref,
                        (gs * jnp.int32(2) + jnp.int32(1),),
                        g_my,
                        mask=(g_my != jnp.float32(0.0)),
                    )
                    plgpu.atomic_add(
                        g_con_ref, (gs * jnp.int32(3),), g_c0, mask=(g_c0 != jnp.float32(0.0))
                    )
                    plgpu.atomic_add(
                        g_con_ref,
                        (gs * jnp.int32(3) + jnp.int32(1),),
                        g_c1,
                        mask=(g_c1 != jnp.float32(0.0)),
                    )
                    plgpu.atomic_add(
                        g_con_ref,
                        (gs * jnp.int32(3) + jnp.int32(2),),
                        g_c2,
                        mask=(g_c2 != jnp.float32(0.0)),
                    )
                    plgpu.atomic_add(g_opa_ref, (gs,), g_op, mask=(g_op != jnp.float32(0.0)))
                    return T_prev, tuple(buf_list)

                T_n, buf_n = lax.cond(any_hit, _do_hit, lambda _: (T, buf), None)
                return (step - jnp.int32(1), T_n, buf_n)

            lax.while_loop(cond, body, (block_max_last, T_final, buf0))

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((m_alloc * 2,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 3,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc,), jnp.float32),
            jax.ShapeDtypeStruct((bg_alloc,), jnp.float32),
            jax.ShapeDtypeStruct((abs_alloc,), jnp.float32),
        ),
        grid=(total_tiles, subs_per_tile),
        input_output_aliases={12: 0, 13: 1, 14: 2, 15: 3, 16: 4, 17: 5},
        compiler_params=plgpu.CompilerParams(num_warps=1, num_stages=2),
    )(
        m2d_1d,
        con_1d,
        col_1d,
        opa_1d,
        off_1d,
        fid_1d,
        bg_1d,
        msk_1d,
        final_t_1d,
        last_local_1d,
        v_rgb_1d,
        v_alpha_1d,
        g_m2d_0,
        g_con_0,
        g_col_0,
        g_opa_0,
        g_bg_0,
        g_abs_0,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22),
)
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
):
    del carrier, m_count, has_carrier
    rgb, alpha, _, _ = _forward_3dgs_pallas(
        m2d.reshape(-1),
        con.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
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
):
    del carrier, m_count, has_carrier
    rgb, alpha, final_t, last_local = _forward_3dgs_pallas(
        m2d.reshape(-1),
        con.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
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
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
    ), (m2d, con, col, opa, bg, off_a, fid_a, msk_a, final_t, last_local)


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
    res,
    cotangents,
):
    del has_pair_count
    m2d, con, col, opa, bg, off_a, fid_a, msk_a, final_t, last_local = res
    v_rgb, v_alpha = cotangents
    m_alloc = max(m_count, 1)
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
        v_rgb.astype(jnp.float32).reshape(-1),
        v_alpha.astype(jnp.float32).reshape(-1),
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
    )
    return (
        gm.reshape(m_alloc, 2),
        gc.reshape(m_alloc, 3),
        gcol.reshape(m_alloc, cdim),
        gop.reshape(m_alloc),
        gbg if has_bg else jnp.zeros_like(bg),
        gabs.reshape(m_alloc, 2) if has_carrier else jnp.zeros_like(m2d),
        None,
        None,
        None,
        None,
    )


_rast3d_pallas_op.defvjp(_rast3d_pallas_fwd, _rast3d_pallas_bwd)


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
) -> tuple[Array, Array]:
    """Pallas-Triton GPU 3DGS tile-sorted rasterizer with exact custom_vjp."""
    batch_img_shape = isect_offsets.shape[:-2]
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    D = int(colors.shape[-1])
    M = int(opacities.size)
    n_isects = int(flatten_ids.shape[0])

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
        else backgrounds.astype(jnp.float32).reshape(-1)
    )
    has_mask = masks is not None
    mask_arg = (
        jnp.zeros((1,), dtype=jnp.int8) if not has_mask else masks.astype(jnp.int8).reshape(-1)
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
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, D),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
    )


__all__ = ["rasterize_3dgs_pallas"]
