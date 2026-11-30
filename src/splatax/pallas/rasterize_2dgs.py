"""Pallas-Triton GPU 2DGS surfel tile-sorted forward & analytical backward rasterizer."""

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
    FILTER_INV_SQUARE_2DGS,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)

_NEG_LOG2E: float = -1.4426950408889634
_FWD_CHUNK_2DGS: int = 8


def _subtile_shape(tile_size: int, target_h: int, target_w: int) -> tuple[int, int, int, int]:
    sub_h = min(tile_size, target_h)
    sub_w = min(tile_size, target_w)
    return sub_h, sub_w, tile_size // sub_h, tile_size // sub_w


def _forward_2dgs_pallas(
    m2d_1d: Array,
    rt_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    nor_1d: Array,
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
    distloss: bool,
    has_pair_count: bool,
    save_bwd_state: bool,
):
    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_w = 16 if (cdim <= 4 and not distloss) else 8
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    last_isect = max(n_isects - 1, 0)

    def kernel(
        m2d_ref,
        rt_ref,
        col_ref,
        opa_ref,
        nor_ref,
        off_ref,
        fid_ref,
        bg_ref,
        msk_ref,
        pc_ref,
        out_rgb_ref,
        out_alpha_ref,
        out_nor_ref,
        out_dist_ref,
        out_med_ref,
        out_ft_ref,
        out_awz_ref,
        out_ll_ref,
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
        last_end = (
            jnp.clip(pc_ref[0], jnp.int32(0), jnp.int32(n_isects))
            if has_pair_count
            else jnp.int32(n_isects)
        )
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

        z1d = jnp.zeros((n_pix,), dtype=jnp.float32)
        acc0 = tuple(z1d for _ in range(cdim))
        t0 = jnp.ones((n_pix,), dtype=jnp.float32)
        done0 = ~in_img
        last0 = jnp.full((n_pix,), jnp.int32(-1), dtype=jnp.int32)
        dist0 = z1d if distloss else jnp.float32(0.0)
        awz0 = z1d if distloss else jnp.float32(0.0)

        def cond(carry):
            idx = carry[0]
            done = carry[9]
            return (idx < end) & (jnp.max((~done).astype(jnp.int32)) > jnp.int32(0))

        def body(carry):
            idx, acc, n0, n1, n2, T, distort, accum_wz, med_d, done, last_local = carry

            def step_k(k, st):
                acc_s, n0_s, n1_s, n2_s, T_s, dist_s, awz_s, med_s, done_s, last_s = st
                cur = idx + jnp.int32(k)
                valid = cur < end
                cur_safe = jnp.minimum(cur, jnp.int32(last_isect))
                g = jnp.where(valid, fid_ref[cur_safe], jnp.int32(-1))
                g_neg = g < jnp.int32(0)
                gs = jnp.maximum(g, jnp.int32(0))
                bm = gs * jnp.int32(9)
                m00 = rt_ref[bm]
                m01 = rt_ref[bm + jnp.int32(1)]
                m02 = rt_ref[bm + jnp.int32(2)]
                m10 = rt_ref[bm + jnp.int32(3)]
                m11 = rt_ref[bm + jnp.int32(4)]
                m12 = rt_ref[bm + jnp.int32(5)]
                m20 = rt_ref[bm + jnp.int32(6)]
                m21 = rt_ref[bm + jnp.int32(7)]
                m22 = rt_ref[bm + jnp.int32(8)]

                # Precompute scalar cofactors of (r0, r1, r2) once per Gaussian:
                # hu x hv = (r0 x r1) + px * (r1 x r2) + py * (r2 x r0)
                hu0 = px_f * m20 - m00
                hu1 = px_f * m21 - m01
                hu2 = px_f * m22 - m02
                hv0 = py_f * m20 - m10
                hv1 = py_f * m21 - m11
                hv2 = py_f * m22 - m12
                zx = hu1 * hv2 - hu2 * hv1
                zy = hu2 * hv0 - hu0 * hv2
                zz = hu0 * hv1 - hu1 * hv0
                zz_ok = jnp.abs(zz) > jnp.float32(1e-12)
                inv_zz = jnp.float32(1.0) / jnp.where(zz_ok, zz, jnp.float32(1.0))
                u = zx * inv_zz
                v = zy * inv_zz
                gw_3d = u * u + v * v

                dx = m2d_ref[gs * jnp.int32(2)] - px_f
                dy = m2d_ref[gs * jnp.int32(2) + jnp.int32(1)] - py_f
                gw_2d = jnp.float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                sigma = jnp.float32(0.5) * jnp.minimum(gw_3d, gw_2d)

                op = opa_ref[gs]
                alpha = jnp.minimum(
                    jnp.float32(MAX_ALPHA),
                    op * jnp.exp2(jnp.float32(_NEG_LOG2E) * jnp.maximum(sigma, jnp.float32(0.0))),
                )
                hit = (
                    (~done_s)
                    & (~g_neg)
                    & zz_ok
                    & (sigma >= jnp.float32(0.0))
                    & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                )
                next_T = T_s * (jnp.float32(1.0) - alpha)
                term = hit & (next_T <= jnp.float32(TRANSMITTANCE_THRESHOLD))
                contrib = hit & (~term)
                fac = jnp.where(contrib, alpha * T_s, jnp.float32(0.0))

                base_c = gs * jnp.int32(cdim)
                acc_list = []
                z_g = jnp.float32(0.0)
                for c in range(cdim):
                    cv = col_ref[base_c + jnp.int32(c)]
                    acc_list.append(acc_s[c] + fac * cv)
                    if c == cdim - 1:
                        z_g = cv
                n0_n = n0_s + fac * nor_ref[gs * jnp.int32(3)]
                n1_n = n1_s + fac * nor_ref[gs * jnp.int32(3) + jnp.int32(1)]
                n2_n = n2_s + fac * nor_ref[gs * jnp.int32(3) + jnp.int32(2)]
                if distloss:
                    distort_n = dist_s + jnp.float32(2.0) * (
                        fac * z_g * (jnp.float32(1.0) - T_s) - fac * awz_s
                    )
                    accum_wz_n = awz_s + fac * z_g
                else:
                    distort_n = dist_s
                    accum_wz_n = awz_s
                med_n = jnp.where(contrib & (T_s > jnp.float32(0.5)), z_g, med_s)
                T_n = jnp.where(contrib, next_T, T_s)
                last_n = jnp.where(contrib, cur - start, last_s)
                done_n = done_s | g_neg | term
                return (
                    tuple(acc_list),
                    n0_n,
                    n1_n,
                    n2_n,
                    T_n,
                    distort_n,
                    accum_wz_n,
                    med_n,
                    done_n,
                    last_n,
                )

            st_n = lax.fori_loop(
                0,
                _FWD_CHUNK_2DGS,
                step_k,
                (acc, n0, n1, n2, T, distort, accum_wz, med_d, done, last_local),
            )
            return (idx + jnp.int32(_FWD_CHUNK_2DGS), *st_n)

        if n_isects > 0:
            _, acc, n0, n1, n2, T, distort, accum_wz, med_d, _, last_local = lax.while_loop(
                cond, body, (start, acc0, z1d, z1d, z1d, t0, dist0, awz0, z1d, done0, last0)
            )
        else:
            acc, n0, n1, n2, T, distort, accum_wz, med_d, last_local = (
                acc0,
                z1d,
                z1d,
                z1d,
                t0,
                dist0,
                awz0,
                z1d,
                last0,
            )

        for c in range(cdim):
            val = acc[c]
            if has_bg:
                val = val + T * bg_ref[img_id * jnp.int32(cdim) + jnp.int32(c)]
            plgpu.store(out_rgb_ref.at[pix_idx * jnp.int32(cdim) + jnp.int32(c)], val, mask=in_img)
        plgpu.store(out_alpha_ref.at[pix_idx], jnp.float32(1.0) - T, mask=in_img)
        plgpu.store(out_nor_ref.at[pix_idx * jnp.int32(3)], n0, mask=in_img)
        plgpu.store(out_nor_ref.at[pix_idx * jnp.int32(3) + jnp.int32(1)], n1, mask=in_img)
        plgpu.store(out_nor_ref.at[pix_idx * jnp.int32(3) + jnp.int32(2)], n2, mask=in_img)
        plgpu.store(out_dist_ref.at[pix_idx], distort if distloss else z1d, mask=in_img)
        plgpu.store(out_med_ref.at[pix_idx], med_d, mask=in_img)
        if save_bwd_state:
            plgpu.store(out_ft_ref.at[pix_idx], T, mask=in_img)
            plgpu.store(out_awz_ref.at[pix_idx], accum_wz if distloss else z1d, mask=in_img)
            plgpu.store(out_ll_ref.at[pix_idx], last_local, mask=in_img)

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels * 3,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.int32),
        ),
        grid=(total_tiles, subs_per_tile),
        compiler_params=plgpu.CompilerParams(num_warps=1, num_stages=2),
    )(m2d_1d, rt_1d, col_1d, opa_1d, nor_1d, off_1d, fid_1d, bg_1d, msk_1d, pc_1d)


def _backward_2dgs_pallas(
    m2d_1d: Array,
    rt_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    nor_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    ft_1d: Array,
    awz_1d: Array,
    ll_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    v_rnor_1d: Array,
    v_dist_1d: Array,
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
    distloss: bool,
    absgrad: bool,
):
    m_alloc = max(m_count, 1)
    bg_alloc = n_imgs * cdim if has_bg else 1

    g_m2d_0 = jnp.zeros((m_alloc * 2,), dtype=jnp.float32)
    g_rt_0 = jnp.zeros((m_alloc * 9,), dtype=jnp.float32)
    g_col_0 = jnp.zeros((m_alloc * cdim,), dtype=jnp.float32)
    g_opa_0 = jnp.zeros((m_alloc,), dtype=jnp.float32)
    g_nor_0 = jnp.zeros((m_alloc * 3,), dtype=jnp.float32)
    g_den_0 = jnp.zeros((m_alloc * 2,), dtype=jnp.float32)
    g_bg_0 = jnp.zeros((bg_alloc,), dtype=jnp.float32)

    if n_isects == 0 and not has_bg:
        return g_m2d_0, g_rt_0, g_col_0, g_opa_0, g_nor_0, g_den_0, g_bg_0

    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    # 8x8 square sub-tile keeps register count spill-free (2 regs/vec) with tight 2D locality
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, 8)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w

    def kernel(
        m2d_ref,
        rt_ref,
        col_ref,
        opa_ref,
        nor_ref,
        off_ref,
        fid_ref,
        bg_ref,
        msk_ref,
        ft_ref,
        awz_ref,
        ll_ref,
        vrgb_ref,
        va_ref,
        vnor_ref,
        vdist_ref,
        _gm_i,
        _grt_i,
        _gcol_i,
        _gop_i,
        _gnor_i,
        _gden_i,
        _gbg_i,
        g_m2d_ref,
        g_rt_ref,
        g_col_ref,
        g_opa_ref,
        g_nor_ref,
        g_den_ref,
        g_bg_ref,
    ):
        del _gm_i, _grt_i, _gcol_i, _gop_i, _gnor_i, _gden_i, _gbg_i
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
        if distloss:
            accum_wz = plgpu.load(awz_ref.at[pix_idx], mask=in_img, other=jnp.float32(0.0))
            v_d = plgpu.load(vdist_ref.at[pix_idx], mask=in_img, other=jnp.float32(0.0))
        else:
            accum_wz = jnp.float32(0.0)
            v_d = jnp.float32(0.0)
        vn0 = plgpu.load(vnor_ref.at[pix_idx * jnp.int32(3)], mask=in_img, other=jnp.float32(0.0))
        vn1 = plgpu.load(
            vnor_ref.at[pix_idx * jnp.int32(3) + jnp.int32(1)], mask=in_img, other=jnp.float32(0.0)
        )
        vn2 = plgpu.load(
            vnor_ref.at[pix_idx * jnp.int32(3) + jnp.int32(2)], mask=in_img, other=jnp.float32(0.0)
        )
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
            suf_w0 = z1d if distloss else jnp.float32(0.0)
            suf_wz0 = z1d if distloss else jnp.float32(0.0)
            buf_dist0 = z1d if distloss else jnp.float32(0.0)

            def cond(carry):
                return carry[0] >= jnp.int32(0)

            def body(carry):
                step, T, buf, bn0, bn1, bn2, suf_w, suf_wz, buf_dist = carry
                g = fid_ref[start + step]
                gs = jnp.maximum(g, jnp.int32(0))
                bm = gs * jnp.int32(9)
                m00 = rt_ref[bm]
                m01 = rt_ref[bm + jnp.int32(1)]
                m02 = rt_ref[bm + jnp.int32(2)]
                m10 = rt_ref[bm + jnp.int32(3)]
                m11 = rt_ref[bm + jnp.int32(4)]
                m12 = rt_ref[bm + jnp.int32(5)]
                m20 = rt_ref[bm + jnp.int32(6)]
                m21 = rt_ref[bm + jnp.int32(7)]
                m22 = rt_ref[bm + jnp.int32(8)]

                hu0 = px_f * m20 - m00
                hu1 = px_f * m21 - m01
                hu2 = px_f * m22 - m02
                hv0 = py_f * m20 - m10
                hv1 = py_f * m21 - m11
                hv2 = py_f * m22 - m12
                zx = hu1 * hv2 - hu2 * hv1
                zy = hu2 * hv0 - hu0 * hv2
                zz = hu0 * hv1 - hu1 * hv0
                zz_ok = jnp.abs(zz) > jnp.float32(1e-12)
                inv_zz = jnp.float32(1.0) / jnp.where(zz_ok, zz, jnp.float32(1.0))
                u = zx * inv_zz
                v = zy * inv_zz
                gw_3d = u * u + v * v

                dx = m2d_ref[gs * jnp.int32(2)] - px_f
                dy = m2d_ref[gs * jnp.int32(2) + jnp.int32(1)] - py_f
                gw_2d = jnp.float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                use_3d = gw_3d <= gw_2d
                sigma = jnp.float32(0.5) * jnp.where(use_3d, gw_3d, gw_2d)
                vis = jnp.exp2(jnp.float32(_NEG_LOG2E) * jnp.maximum(sigma, jnp.float32(0.0)))
                raw_alpha = opa_ref[gs] * vis
                alpha = jnp.minimum(jnp.float32(MAX_ALPHA), raw_alpha)
                hit = (
                    (g >= jnp.int32(0))
                    & in_img
                    & (step <= my_last)
                    & zz_ok
                    & (sigma >= jnp.float32(0.0))
                    & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                )
                any_hit = jnp.max(hit.astype(jnp.int32)) > jnp.int32(0)

                def _do_hit(_):
                    ra = jnp.float32(1.0) / jnp.maximum(
                        jnp.float32(MIN_ONE_MINUS_ALPHA), jnp.float32(1.0) - alpha
                    )
                    T_b = jnp.where(hit, T * ra, T)
                    fac = jnp.where(hit, alpha * T_b, jnp.float32(0.0))
                    va_term = T_final * ra * (v_a - bg_dot) if has_bg else T_final * ra * v_a

                    base_c = gs * jnp.int32(cdim)
                    buf_list = []
                    gc_last = z1d
                    z_g = jnp.float32(0.0)
                    for c in range(cdim):
                        col_c = col_ref[base_c + jnp.int32(c)]
                        gc_pix = fac * vr[c]
                        if distloss and c == cdim - 1:
                            z_g = col_c
                            gc_last = gc_pix
                        else:
                            gc_sum = jnp.sum(gc_pix)
                            plgpu.atomic_add(
                                g_col_ref,
                                (base_c + jnp.int32(c),),
                                gc_sum,
                                mask=(gc_sum != jnp.float32(0.0)),
                            )
                        va_term = va_term + (col_c * T_b - buf[c] * ra) * vr[c]
                        buf_list.append(buf[c] + col_c * fac)

                    nor0 = nor_ref[gs * jnp.int32(3)]
                    nor1 = nor_ref[gs * jnp.int32(3) + jnp.int32(1)]
                    nor2 = nor_ref[gs * jnp.int32(3) + jnp.int32(2)]
                    gn0 = jnp.sum(fac * vn0)
                    gn1 = jnp.sum(fac * vn1)
                    gn2 = jnp.sum(fac * vn2)
                    plgpu.atomic_add(
                        g_nor_ref, (gs * jnp.int32(3),), gn0, mask=(gn0 != jnp.float32(0.0))
                    )
                    plgpu.atomic_add(
                        g_nor_ref,
                        (gs * jnp.int32(3) + jnp.int32(1),),
                        gn1,
                        mask=(gn1 != jnp.float32(0.0)),
                    )
                    plgpu.atomic_add(
                        g_nor_ref,
                        (gs * jnp.int32(3) + jnp.int32(2),),
                        gn2,
                        mask=(gn2 != jnp.float32(0.0)),
                    )
                    va_term = (
                        va_term
                        + (nor0 * T_b - bn0 * ra) * vn0
                        + (nor1 * T_b - bn1 * ra) * vn1
                        + (nor2 * T_b - bn2 * ra) * vn2
                    )
                    bn0_n = bn0 + nor0 * fac
                    bn1_n = bn1 + nor1 * fac
                    bn2_n = bn2 + nor2 * fac

                    if distloss:
                        pref_w = jnp.float32(1.0) - T_b
                        pref_wz = accum_wz - suf_wz - fac * z_g
                        dD_dw = jnp.float32(2.0) * (z_g * pref_w - pref_wz + suf_wz - z_g * suf_w)
                        dD_dz = jnp.float32(2.0) * fac * (pref_w - suf_w)
                        va_term = va_term + v_d * (T_b * dD_dw - ra * buf_dist)
                        gc_last = gc_last + v_d * dD_dz
                        gc_last_sum = jnp.sum(gc_last)
                        plgpu.atomic_add(
                            g_col_ref,
                            (base_c + jnp.int32(cdim - 1),),
                            gc_last_sum,
                            mask=(gc_last_sum != jnp.float32(0.0)),
                        )
                        suf_w_n = suf_w + fac
                        suf_wz_n = suf_wz + fac * z_g
                        buf_dist_n = buf_dist + fac * dD_dw
                    else:
                        suf_w_n, suf_wz_n, buf_dist_n = suf_w, suf_wz, buf_dist

                    unclamped = hit & (raw_alpha <= jnp.float32(MAX_ALPHA))
                    va_m = jnp.where(unclamped, va_term, jnp.float32(0.0))
                    g_op = jnp.sum(vis * va_m)
                    plgpu.atomic_add(g_opa_ref, (gs,), g_op, mask=(g_op != jnp.float32(0.0)))

                    v_sigma = jnp.float32(-1.0) * raw_alpha * va_m
                    v_sig_3d = jnp.where(use_3d, v_sigma, jnp.float32(0.0))
                    v_sig_2d = jnp.where(use_3d, jnp.float32(0.0), v_sigma)

                    v_u = v_sig_3d * u
                    v_v = v_sig_3d * v
                    v_zx = v_u * inv_zz
                    v_zy = v_v * inv_zz
                    v_zz = (jnp.float32(0.0) - (v_u * u + v_v * v)) * inv_zz
                    v_hu0 = hv1 * v_zz - hv2 * v_zy
                    v_hu1 = hv2 * v_zx - hv0 * v_zz
                    v_hu2 = hv0 * v_zy - hv1 * v_zx
                    v_hv0 = v_zy * hu2 - v_zz * hu1
                    v_hv1 = v_zz * hu0 - v_zx * hu2
                    v_hv2 = v_zx * hu1 - v_zy * hu0

                    grt0 = jnp.float32(0.0) - jnp.sum(v_hu0)
                    grt1 = jnp.float32(0.0) - jnp.sum(v_hu1)
                    grt2 = jnp.float32(0.0) - jnp.sum(v_hu2)
                    grt3 = jnp.float32(0.0) - jnp.sum(v_hv0)
                    grt4 = jnp.float32(0.0) - jnp.sum(v_hv1)
                    grt5 = jnp.float32(0.0) - jnp.sum(v_hv2)
                    grt6 = jnp.sum(px_f * v_hu0 + py_f * v_hv0)
                    grt7 = jnp.sum(px_f * v_hu1 + py_f * v_hv1)
                    grt8 = jnp.sum(px_f * v_hu2 + py_f * v_hv2)
                    for m_i, gm_s in enumerate(
                        (grt0, grt1, grt2, grt3, grt4, grt5, grt6, grt7, grt8)
                    ):
                        plgpu.atomic_add(
                            g_rt_ref, (bm + jnp.int32(m_i),), gm_s, mask=(gm_s != jnp.float32(0.0))
                        )

                    gmx_pix = v_sig_2d * jnp.float32(FILTER_INV_SQUARE_2DGS) * dx
                    gmy_pix = v_sig_2d * jnp.float32(FILTER_INV_SQUARE_2DGS) * dy
                    gmx_s = jnp.sum(gmx_pix)
                    gmy_s = jnp.sum(gmy_pix)
                    plgpu.atomic_add(
                        g_m2d_ref, (gs * jnp.int32(2),), gmx_s, mask=(gmx_s != jnp.float32(0.0))
                    )
                    plgpu.atomic_add(
                        g_m2d_ref,
                        (gs * jnp.int32(2) + jnp.int32(1),),
                        gmy_s,
                        mask=(gmy_s != jnp.float32(0.0)),
                    )

                    if absgrad:
                        v_px = v_hu0 * m20 + v_hu1 * m21 + v_hu2 * m22
                        v_py = v_hv0 * m20 + v_hv1 * m21 + v_hv2 * m22
                        gdx_s = jnp.sum(
                            jnp.abs(jnp.where(use_3d, jnp.float32(0.0) - v_px, gmx_pix))
                        )
                        gdy_s = jnp.sum(
                            jnp.abs(jnp.where(use_3d, jnp.float32(0.0) - v_py, gmy_pix))
                        )
                    else:
                        # v_hu is 0 where ~use_3d and gmx_pix is 0 where use_3d:
                        # sum(where(use_3d, -v_px, gmx_pix)) = m2 . grt[0..2] + gmx_s
                        gdx_s = m20 * grt0 + m21 * grt1 + m22 * grt2 + gmx_s
                        gdy_s = m20 * grt3 + m21 * grt4 + m22 * grt5 + gmy_s
                    plgpu.atomic_add(
                        g_den_ref, (gs * jnp.int32(2),), gdx_s, mask=(gdx_s != jnp.float32(0.0))
                    )
                    plgpu.atomic_add(
                        g_den_ref,
                        (gs * jnp.int32(2) + jnp.int32(1),),
                        gdy_s,
                        mask=(gdy_s != jnp.float32(0.0)),
                    )
                    return T_b, tuple(buf_list), bn0_n, bn1_n, bn2_n, suf_w_n, suf_wz_n, buf_dist_n

                res_state = lax.cond(
                    any_hit,
                    _do_hit,
                    lambda _: (T, buf, bn0, bn1, bn2, suf_w, suf_wz, buf_dist),
                    None,
                )
                return (step - jnp.int32(1), *res_state)

            lax.while_loop(
                cond,
                body,
                (block_max_last, T_final, buf0, z1d, z1d, z1d, suf_w0, suf_wz0, buf_dist0),
            )

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((m_alloc * 2,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 9,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 3,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 2,), jnp.float32),
            jax.ShapeDtypeStruct((bg_alloc,), jnp.float32),
        ),
        grid=(total_tiles, subs_per_tile),
        input_output_aliases={16: 0, 17: 1, 18: 2, 19: 3, 20: 4, 21: 5, 22: 6},
        compiler_params=plgpu.CompilerParams(num_warps=1, num_stages=2),
    )(
        m2d_1d,
        rt_1d,
        col_1d,
        opa_1d,
        nor_1d,
        off_1d,
        fid_1d,
        bg_1d,
        msk_1d,
        ft_1d,
        awz_1d,
        ll_1d,
        v_rgb_1d,
        v_alpha_1d,
        v_rnor_1d,
        v_dist_1d,
        g_m2d_0,
        g_rt_0,
        g_col_0,
        g_opa_0,
        g_nor_0,
        g_den_0,
        g_bg_0,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24),
)
def _rast2d_pallas_op(
    m2d,
    rt,
    col,
    opa,
    nor,
    den,
    bg,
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
    distloss: bool,
    absgrad: bool,
    has_pair_count: bool,
):
    del den, m_count, absgrad
    rgb, alpha, rnor, distort, med, _, _, _ = _forward_2dgs_pallas(
        m2d.reshape(-1),
        rt.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        nor.reshape(-1),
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
        distloss=distloss,
        has_pair_count=has_pair_count,
        save_bwd_state=False,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3),
        distort.reshape(n_imgs, height, width, 1),
        med.reshape(n_imgs, height, width, 1),
    )


def _rast2d_pallas_fwd(
    m2d,
    rt,
    col,
    opa,
    nor,
    den,
    bg,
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
    distloss,
    absgrad,
    has_pair_count,
):
    del den, m_count, absgrad
    rgb, alpha, rnor, distort, med, final_t, accum_wz, last_local = _forward_2dgs_pallas(
        m2d.reshape(-1),
        rt.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        nor.reshape(-1),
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
        distloss=distloss,
        has_pair_count=has_pair_count,
        save_bwd_state=True,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3),
        distort.reshape(n_imgs, height, width, 1),
        med.reshape(n_imgs, height, width, 1),
    ), (m2d, rt, col, opa, nor, bg, off_a, fid_a, msk_a, final_t, accum_wz, last_local)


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
    res,
    cotangents,
):
    del has_pair_count
    m2d, rt, col, opa, nor, bg, off_a, fid_a, msk_a, final_t, accum_wz, last_local = res
    v_rgb, v_alpha, v_rnor, v_dist, _v_med = cotangents
    m_alloc = max(m_count, 1)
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
        v_rgb.astype(jnp.float32).reshape(-1),
        v_alpha.astype(jnp.float32).reshape(-1),
        v_rnor.astype(jnp.float32).reshape(-1),
        v_dist.astype(jnp.float32).reshape(-1),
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
        distloss=distloss,
        absgrad=absgrad,
    )
    return (
        gm.reshape(m_alloc, 2),
        grt.reshape(m_alloc, 3, 3),
        gcol.reshape(m_alloc, cdim),
        gop.reshape(m_alloc),
        gnor.reshape(m_alloc, 3),
        gden.reshape(m_alloc, 2),
        gbg if has_bg else jnp.zeros_like(bg),
        None,
        None,
        None,
        None,
    )


_rast2d_pallas_op.defvjp(_rast2d_pallas_fwd, _rast2d_pallas_bwd)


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
) -> tuple[Array, Array, Array, Array, Array]:
    """Pallas-Triton GPU 2DGS surfel rasterizer with exact custom_vjp."""
    batch_img_shape = isect_offsets.shape[:-2]
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    D = int(colors.shape[-1])
    M = int(opacities.size)
    n_isects = int(flatten_ids.shape[0])

    m2d_flat = means2d.astype(jnp.float32).reshape(-1, 2)
    rt_flat = ray_transforms.astype(jnp.float32).reshape(-1, 3, 3)
    col_flat = colors.astype(jnp.float32).reshape(-1, D)
    opa_flat = opacities.astype(jnp.float32).reshape(-1)
    nor_flat = normals.astype(jnp.float32).reshape(-1, 3)
    den_flat = densify.astype(jnp.float32).reshape(-1, 2)

    m2d_safe = jnp.zeros((1, 2), dtype=jnp.float32) if M == 0 else m2d_flat
    rt_safe = jnp.zeros((1, 3, 3), dtype=jnp.float32) if M == 0 else rt_flat
    col_safe = jnp.zeros((1, D), dtype=jnp.float32) if M == 0 else col_flat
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
        else backgrounds.astype(jnp.float32).reshape(-1)
    )
    has_mask = masks is not None
    mask_arg = (
        jnp.zeros((1,), dtype=jnp.int8) if not has_mask else masks.astype(jnp.int8).reshape(-1)
    )
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )

    rgb, alpha, rnor, distort, med = _rast2d_pallas_op(
        m2d_safe,
        rt_safe,
        col_safe,
        opa_safe,
        nor_safe,
        den_safe,
        bg_arg,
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
        distloss,
        absgrad,
        has_pc,
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, D),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
        rnor.reshape(*batch_img_shape, image_height, image_width, 3),
        distort.reshape(*batch_img_shape, image_height, image_width, 1),
        med.reshape(*batch_img_shape, image_height, image_width, 1),
    )


__all__ = ["rasterize_2dgs_pallas"]
