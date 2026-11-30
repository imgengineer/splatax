"""Pallas-Triton GPU Eval3D world-space ray-Gaussian forward & analytical backward rasterizer."""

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

_NEG_HALF_LOG2E: float = -0.7213475204444817
_FWD_CHUNK_EVAL3D: int = 16


def _subtile_shape(tile_size: int, target_h: int, target_w: int) -> tuple[int, int, int, int]:
    sub_h = min(tile_size, target_h)
    sub_w = min(tile_size, target_w)
    return sub_h, sub_w, tile_size // sub_h, tile_size // sub_w


def _load_rays(
    ro_ref,
    rd_ref,
    rv_ref,
    img_id,
    xs,
    ys,
    pix_idx,
    in_img,
    pinhole_inline: bool,
):
    if pinhole_inline:
        cb = img_id * jnp.int32(16)
        ro0 = ro_ref[cb]
        ro1 = ro_ref[cb + jnp.int32(1)]
        ro2 = ro_ref[cb + jnp.int32(2)]
        dc0 = (xs.astype(jnp.float32) + jnp.float32(0.5) - ro_ref[cb + jnp.int32(14)]) * ro_ref[
            cb + jnp.int32(12)
        ]
        dc1 = (ys.astype(jnp.float32) + jnp.float32(0.5) - ro_ref[cb + jnp.int32(15)]) * ro_ref[
            cb + jnp.int32(13)
        ]
        inv_d = lax.rsqrt(dc0 * dc0 + dc1 * dc1 + jnp.float32(1.0))
        dc0 = dc0 * inv_d
        dc1 = dc1 * inv_d
        dc2 = inv_d
        rd0 = (
            ro_ref[cb + jnp.int32(3)] * dc0
            + ro_ref[cb + jnp.int32(4)] * dc1
            + ro_ref[cb + jnp.int32(5)] * dc2
        )
        rd1 = (
            ro_ref[cb + jnp.int32(6)] * dc0
            + ro_ref[cb + jnp.int32(7)] * dc1
            + ro_ref[cb + jnp.int32(8)] * dc2
        )
        rd2 = (
            ro_ref[cb + jnp.int32(9)] * dc0
            + ro_ref[cb + jnp.int32(10)] * dc1
            + ro_ref[cb + jnp.int32(11)] * dc2
        )
        r_ok = in_img
        return ro0, ro1, ro2, rd0, rd1, rd2, r_ok
    ro0 = plgpu.load(ro_ref.at[pix_idx * jnp.int32(3)], mask=in_img, other=jnp.float32(0.0))
    ro1 = plgpu.load(
        ro_ref.at[pix_idx * jnp.int32(3) + jnp.int32(1)], mask=in_img, other=jnp.float32(0.0)
    )
    ro2 = plgpu.load(
        ro_ref.at[pix_idx * jnp.int32(3) + jnp.int32(2)], mask=in_img, other=jnp.float32(0.0)
    )
    rd0 = plgpu.load(rd_ref.at[pix_idx * jnp.int32(3)], mask=in_img, other=jnp.float32(0.0))
    rd1 = plgpu.load(
        rd_ref.at[pix_idx * jnp.int32(3) + jnp.int32(1)], mask=in_img, other=jnp.float32(0.0)
    )
    rd2 = plgpu.load(
        rd_ref.at[pix_idx * jnp.int32(3) + jnp.int32(2)], mask=in_img, other=jnp.float32(1.0)
    )
    rv = plgpu.load(rv_ref.at[pix_idx], mask=in_img, other=jnp.int8(0))
    return ro0, ro1, ro2, rd0, rd1, rd2, in_img & (rv != 0)


def _quat_to_rot(qw, qx, qy, qz):
    q_inv = lax.rsqrt(jnp.maximum(qw * qw + qx * qx + qy * qy + qz * qz, jnp.float32(1e-12)))
    w, x, y, z = qw * q_inv, qx * q_inv, qy * q_inv, qz * q_inv
    r00 = jnp.float32(1.0) - jnp.float32(2.0) * (y * y + z * z)
    r01 = jnp.float32(2.0) * (x * y - w * z)
    r02 = jnp.float32(2.0) * (x * z + w * y)
    r10 = jnp.float32(2.0) * (x * y + w * z)
    r11 = jnp.float32(1.0) - jnp.float32(2.0) * (x * x + z * z)
    r12 = jnp.float32(2.0) * (y * z - w * x)
    r20 = jnp.float32(2.0) * (x * z - w * y)
    r21 = jnp.float32(2.0) * (y * z + w * x)
    r22 = jnp.float32(1.0) - jnp.float32(2.0) * (x * x + y * y)
    return q_inv, w, x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22


def _forward_eval3d_pallas(
    m_1d: Array,
    q_1d: Array,
    s_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    ro_1d: Array,
    rd_1d: Array,
    rv_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    pc_1d: Array,
    *,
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
):
    pixels = n_imgs * height * width
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_w = 16 if (cdim <= 4 and not return_normals and pinhole_inline) else 8
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    last_isect = max(n_isects - 1, 0)

    def kernel(
        m_ref,
        q_ref,
        s_ref,
        col_ref,
        opa_ref,
        ro_ref,
        rd_ref,
        rv_ref,
        off_ref,
        fid_ref,
        bg_ref,
        msk_ref,
        pc_ref,
        out_rgb_ref,
        out_alpha_ref,
        out_nor_ref,
        out_ft_ref,
        out_ll_ref,
        out_cnt_ref,
    ):
        tile_global = pl.program_id(0)
        sub_id = pl.program_id(1)
        sub_y = sub_id // jnp.int32(subs_x)
        sub_x = sub_id % jnp.int32(subs_x)
        img_id = tile_global // jnp.int32(num_tiles_per_img)
        b_idx = img_id // jnp.int32(C)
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

        ro0, ro1, ro2, rd0, rd1, rd2, r_ok = _load_rays(
            ro_ref, rd_ref, rv_ref, img_id, xs, ys, pix_idx, in_img, pinhole_inline
        )

        z1d = jnp.zeros((n_pix,), dtype=jnp.float32)
        acc0 = tuple(z1d for _ in range(cdim))
        t0 = jnp.ones((n_pix,), dtype=jnp.float32)
        done0 = ~r_ok
        last0 = jnp.full((n_pix,), jnp.int32(-1), dtype=jnp.int32)
        cnt0 = jnp.zeros((n_pix,), dtype=jnp.int32)
        n_init = z1d if return_normals else jnp.float32(0.0)

        def cond(carry):
            idx = carry[0]
            done = carry[6]
            return (idx < end) & (jnp.max((~done).astype(jnp.int32)) > jnp.int32(0))

        def body(carry):
            idx, acc, n0, n1, n2, T, done, last_local, cnt = carry

            def step_k(k, st):
                acc_s, n0_s, n1_s, n2_s, T_s, done_s, last_s, cnt_s = st
                cur = idx + jnp.int32(k)
                valid = cur < end
                cur_safe = jnp.minimum(cur, jnp.int32(last_isect))
                flat_g = jnp.where(valid, fid_ref[cur_safe], jnp.int32(-1))
                g_neg = flat_g < jnp.int32(0)
                fg = jnp.maximum(flat_g, jnp.int32(0))
                bg_idx = b_idx * jnp.int32(N) + (fg % jnp.int32(N))

                _, _, _, _, _, r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_rot(
                    q_ref[bg_idx * jnp.int32(4)],
                    q_ref[bg_idx * jnp.int32(4) + jnp.int32(1)],
                    q_ref[bg_idx * jnp.int32(4) + jnp.int32(2)],
                    q_ref[bg_idx * jnp.int32(4) + jnp.int32(3)],
                )
                s0 = s_ref[bg_idx * jnp.int32(3)]
                s1 = s_ref[bg_idx * jnp.int32(3) + jnp.int32(1)]
                s2 = s_ref[bg_idx * jnp.int32(3) + jnp.int32(2)]
                is0 = jnp.float32(1.0) / jnp.maximum(s0, jnp.float32(1e-8))
                is1 = jnp.float32(1.0) / jnp.maximum(s1, jnp.float32(1e-8))
                is2 = jnp.float32(1.0) / jnp.maximum(s2, jnp.float32(1e-8))
                rs00, rs10, rs20 = r00 * is0, r10 * is0, r20 * is0
                rs01, rs11, rs21 = r01 * is1, r11 * is1, r21 * is1
                rs02, rs12, rs22 = r02 * is2, r12 * is2, r22 * is2

                d0 = ro0 - m_ref[bg_idx * jnp.int32(3)]
                d1 = ro1 - m_ref[bg_idx * jnp.int32(3) + jnp.int32(1)]
                d2_v = ro2 - m_ref[bg_idx * jnp.int32(3) + jnp.int32(2)]

                gro0 = rs00 * d0 + rs10 * d1 + rs20 * d2_v
                gro1 = rs01 * d0 + rs11 * d1 + rs21 * d2_v
                gro2 = rs02 * d0 + rs12 * d1 + rs22 * d2_v
                grd_r0 = rs00 * rd0 + rs10 * rd1 + rs20 * rd2
                grd_r1 = rs01 * rd0 + rs11 * rd1 + rs21 * rd2
                grd_r2 = rs02 * rd0 + rs12 * rd1 + rs22 * rd2
                grd_inv = lax.rsqrt(
                    jnp.maximum(
                        grd_r0 * grd_r0 + grd_r1 * grd_r1 + grd_r2 * grd_r2, jnp.float32(1e-16)
                    )
                )
                grd0 = grd_r0 * grd_inv
                grd1 = grd_r1 * grd_inv
                grd2 = grd_r2 * grd_inv
                t_hit = jnp.float32(0.0) - (grd0 * gro0 + grd1 * gro1 + grd2 * gro2)

                cx = grd1 * gro2 - grd2 * gro1
                cy = grd2 * gro0 - grd0 * gro2
                cz = grd0 * gro1 - grd1 * gro0
                dist2 = cx * cx + cy * cy + cz * cz
                alpha = jnp.minimum(
                    jnp.float32(MAX_ALPHA),
                    opa_ref[fg] * jnp.exp2(jnp.float32(_NEG_HALF_LOG2E) * dist2),
                )
                hit = (
                    (~done_s)
                    & (~g_neg)
                    & (t_hit >= jnp.float32(0.0))
                    & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                )
                next_T = T_s * (jnp.float32(1.0) - alpha)
                term = hit & (next_T <= jnp.float32(TRANSMITTANCE_THRESHOLD))
                contrib = hit & (~term)
                fac = jnp.where(contrib, alpha * T_s, jnp.float32(0.0))

                base_c = fg * jnp.int32(cdim)
                acc_list = []
                for c in range(cdim):
                    if use_hit_distance and c == cdim - 1:
                        hv0 = s0 * grd0 * t_hit
                        hv1 = s1 * grd1 * t_hit
                        hv2 = s2 * grd2 * t_hit
                        hd = jnp.sqrt(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
                        acc_list.append(acc_s[c] + fac * hd)
                    else:
                        acc_list.append(acc_s[c] + fac * col_ref[base_c + jnp.int32(c)])

                if return_normals:
                    n_dot = r02 * rd0 + r12 * rd1 + r22 * rd2
                    sign_n = jnp.where(
                        n_dot > jnp.float32(0.0), jnp.float32(-1.0), jnp.float32(1.0)
                    )
                    n0_n = n0_s + fac * (sign_n * r02)
                    n1_n = n1_s + fac * (sign_n * r12)
                    n2_n = n2_s + fac * (sign_n * r22)
                else:
                    n0_n, n1_n, n2_n = n0_s, n1_s, n2_s

                T_n = jnp.where(contrib, next_T, T_s)
                last_n = jnp.where(contrib, cur - start, last_s)
                cnt_n = jnp.where(contrib, cnt_s + jnp.int32(1), cnt_s)
                done_n = done_s | g_neg | term
                return (tuple(acc_list), n0_n, n1_n, n2_n, T_n, done_n, last_n, cnt_n)

            st_n = lax.fori_loop(
                0,
                _FWD_CHUNK_EVAL3D,
                step_k,
                (acc, n0, n1, n2, T, done, last_local, cnt),
            )
            return (idx + jnp.int32(_FWD_CHUNK_EVAL3D), *st_n)

        if n_isects > 0:
            _, acc, n0, n1, n2, T, _, last_local, cnt = lax.while_loop(
                cond, body, (start, acc0, n_init, n_init, n_init, t0, done0, last0, cnt0)
            )
        else:
            acc, n0, n1, n2, T, last_local, cnt = acc0, n_init, n_init, n_init, t0, last0, cnt0

        for c in range(cdim):
            val = acc[c]
            if has_bg:
                val = val + T * bg_ref[img_id * jnp.int32(cdim) + jnp.int32(c)]
            plgpu.store(out_rgb_ref.at[pix_idx * jnp.int32(cdim) + jnp.int32(c)], val, mask=in_img)
        plgpu.store(out_alpha_ref.at[pix_idx], jnp.float32(1.0) - T, mask=in_img)
        if return_normals:
            plgpu.store(out_nor_ref.at[pix_idx * jnp.int32(3)], n0, mask=in_img)
            plgpu.store(out_nor_ref.at[pix_idx * jnp.int32(3) + jnp.int32(1)], n1, mask=in_img)
            plgpu.store(out_nor_ref.at[pix_idx * jnp.int32(3) + jnp.int32(2)], n2, mask=in_img)
        if save_bwd_state:
            plgpu.store(out_ft_ref.at[pix_idx], T, mask=in_img)
        plgpu.store(out_ll_ref.at[pix_idx], last_local, mask=in_img)
        plgpu.store(out_cnt_ref.at[pix_idx], cnt, mask=in_img)

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels * 3 if return_normals else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels if save_bwd_state else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.int32),
            jax.ShapeDtypeStruct((pixels,), jnp.int32),
        ),
        grid=(total_tiles, subs_per_tile),
        compiler_params=plgpu.CompilerParams(num_warps=1, num_stages=2),
    )(m_1d, q_1d, s_1d, col_1d, opa_1d, ro_1d, rd_1d, rv_1d, off_1d, fid_1d, bg_1d, msk_1d, pc_1d)


def _backward_eval3d_pallas(
    m_1d: Array,
    q_1d: Array,
    s_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    ro_1d: Array,
    rd_1d: Array,
    rv_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    ft_1d: Array,
    ll_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    v_rnor_1d: Array,
    *,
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
):
    bn_alloc = max(B * N, 1)
    in_alloc = max(n_imgs * N, 1)
    bg_alloc = n_imgs * cdim if has_bg else 1

    gm0 = jnp.zeros((bn_alloc * 3,), dtype=jnp.float32)
    gq0 = jnp.zeros((bn_alloc * 4,), dtype=jnp.float32)
    gs0 = jnp.zeros((bn_alloc * 3,), dtype=jnp.float32)
    gcol0 = jnp.zeros((in_alloc * cdim,), dtype=jnp.float32)
    gop0 = jnp.zeros((in_alloc,), dtype=jnp.float32)
    gbg0 = jnp.zeros((bg_alloc,), dtype=jnp.float32)

    if n_isects == 0 and not has_bg:
        return gm0, gq0, gs0, gcol0, gop0, gbg0

    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_w = 16 if (cdim <= 4 and not return_normals and pinhole_inline) else 8
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w

    def kernel(
        m_ref,
        q_ref,
        s_ref,
        col_ref,
        opa_ref,
        ro_ref,
        rd_ref,
        rv_ref,
        off_ref,
        fid_ref,
        bg_ref,
        msk_ref,
        ft_ref,
        ll_ref,
        vrgb_ref,
        va_ref,
        vnor_ref,
        _gm_i,
        _gq_i,
        _gs_i,
        _gcol_i,
        _gop_i,
        _gbg_i,
        g_m_ref,
        g_q_ref,
        g_s_ref,
        g_col_ref,
        g_opa_ref,
        g_bg_ref,
    ):
        del _gm_i, _gq_i, _gs_i, _gcol_i, _gop_i, _gbg_i
        tile_global = pl.program_id(0)
        sub_id = pl.program_id(1)
        sub_y = sub_id // jnp.int32(subs_x)
        sub_x = sub_id % jnp.int32(subs_x)
        img_id = tile_global // jnp.int32(num_tiles_per_img)
        b_idx = img_id // jnp.int32(C)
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

        ro0, ro1, ro2, rd0, rd1, rd2, r_ok = _load_rays(
            ro_ref, rd_ref, rv_ref, img_id, xs, ys, pix_idx, in_img, pinhole_inline
        )

        start = off_ref[tile_global]
        my_last = plgpu.load(ll_ref.at[pix_idx], mask=r_ok, other=jnp.int32(-1))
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
        if return_normals:
            vn0 = plgpu.load(
                vnor_ref.at[pix_idx * jnp.int32(3)], mask=in_img, other=jnp.float32(0.0)
            )
            vn1 = plgpu.load(
                vnor_ref.at[pix_idx * jnp.int32(3) + jnp.int32(1)],
                mask=in_img,
                other=jnp.float32(0.0),
            )
            vn2 = plgpu.load(
                vnor_ref.at[pix_idx * jnp.int32(3) + jnp.int32(2)],
                mask=in_img,
                other=jnp.float32(0.0),
            )
            bn_init = z1d
        else:
            vn0 = vn1 = vn2 = jnp.float32(0.0)
            bn_init = jnp.float32(0.0)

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
                return carry[0] >= jnp.int32(0)

            def body(carry):
                step, T, buf, bn0, bn1, bn2 = carry
                flat_g = fid_ref[start + step]
                fg = jnp.maximum(flat_g, jnp.int32(0))
                bg_idx = b_idx * jnp.int32(N) + (fg % jnp.int32(N))

                q_inv, w, x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_rot(
                    q_ref[bg_idx * jnp.int32(4)],
                    q_ref[bg_idx * jnp.int32(4) + jnp.int32(1)],
                    q_ref[bg_idx * jnp.int32(4) + jnp.int32(2)],
                    q_ref[bg_idx * jnp.int32(4) + jnp.int32(3)],
                )
                s0 = s_ref[bg_idx * jnp.int32(3)]
                s1 = s_ref[bg_idx * jnp.int32(3) + jnp.int32(1)]
                s2 = s_ref[bg_idx * jnp.int32(3) + jnp.int32(2)]
                is0 = jnp.float32(1.0) / jnp.maximum(s0, jnp.float32(1e-8))
                is1 = jnp.float32(1.0) / jnp.maximum(s1, jnp.float32(1e-8))
                is2 = jnp.float32(1.0) / jnp.maximum(s2, jnp.float32(1e-8))
                rs00, rs10, rs20 = r00 * is0, r10 * is0, r20 * is0
                rs01, rs11, rs21 = r01 * is1, r11 * is1, r21 * is1
                rs02, rs12, rs22 = r02 * is2, r12 * is2, r22 * is2

                d0 = ro0 - m_ref[bg_idx * jnp.int32(3)]
                d1 = ro1 - m_ref[bg_idx * jnp.int32(3) + jnp.int32(1)]
                d2_v = ro2 - m_ref[bg_idx * jnp.int32(3) + jnp.int32(2)]

                gro0 = rs00 * d0 + rs10 * d1 + rs20 * d2_v
                gro1 = rs01 * d0 + rs11 * d1 + rs21 * d2_v
                gro2 = rs02 * d0 + rs12 * d1 + rs22 * d2_v
                grd_r0 = rs00 * rd0 + rs10 * rd1 + rs20 * rd2
                grd_r1 = rs01 * rd0 + rs11 * rd1 + rs21 * rd2
                grd_r2 = rs02 * rd0 + rs12 * rd1 + rs22 * rd2
                grd_inv = lax.rsqrt(
                    jnp.maximum(
                        grd_r0 * grd_r0 + grd_r1 * grd_r1 + grd_r2 * grd_r2, jnp.float32(1e-16)
                    )
                )
                grd0 = grd_r0 * grd_inv
                grd1 = grd_r1 * grd_inv
                grd2 = grd_r2 * grd_inv
                t_hit = jnp.float32(0.0) - (grd0 * gro0 + grd1 * gro1 + grd2 * gro2)

                cx = grd1 * gro2 - grd2 * gro1
                cy = grd2 * gro0 - grd0 * gro2
                cz = grd0 * gro1 - grd1 * gro0
                dist2 = cx * cx + cy * cy + cz * cz
                vis = jnp.exp2(jnp.float32(_NEG_HALF_LOG2E) * dist2)
                raw_alpha = opa_ref[fg] * vis
                alpha = jnp.minimum(jnp.float32(MAX_ALPHA), raw_alpha)
                hit = (
                    (flat_g >= jnp.int32(0))
                    & r_ok
                    & (step <= my_last)
                    & (t_hit >= jnp.float32(0.0))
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

                    base_c = fg * jnp.int32(cdim)
                    buf_list = []
                    hv0 = hv1 = hv2 = hd = z1d
                    for c in range(cdim):
                        if use_hit_distance and c == cdim - 1:
                            hv0 = s0 * grd0 * t_hit
                            hv1 = s1 * grd1 * t_hit
                            hv2 = s2 * grd2 * t_hit
                            hd = jnp.sqrt(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
                            va_term = va_term + (hd * T_b - buf[c] * ra) * vr[c]
                            buf_list.append(buf[c] + hd * fac)
                        else:
                            col_c = col_ref[base_c + jnp.int32(c)]
                            gc_sum = jnp.sum(fac * vr[c])
                            plgpu.atomic_add(
                                g_col_ref,
                                (base_c + jnp.int32(c),),
                                gc_sum,
                                mask=(gc_sum != jnp.float32(0.0)),
                            )
                            va_term = va_term + (col_c * T_b - buf[c] * ra) * vr[c]
                            buf_list.append(buf[c] + col_c * fac)

                    sign_n = jnp.float32(1.0)
                    if return_normals:
                        n_dot = r02 * rd0 + r12 * rd1 + r22 * rd2
                        sign_n = jnp.where(
                            n_dot > jnp.float32(0.0), jnp.float32(-1.0), jnp.float32(1.0)
                        )
                        nv0 = sign_n * r02
                        nv1 = sign_n * r12
                        nv2 = sign_n * r22
                        va_term = (
                            va_term
                            + (nv0 * T_b - bn0 * ra) * vn0
                            + (nv1 * T_b - bn1 * ra) * vn1
                            + (nv2 * T_b - bn2 * ra) * vn2
                        )
                        bn0_n = bn0 + nv0 * fac
                        bn1_n = bn1 + nv1 * fac
                        bn2_n = bn2 + nv2 * fac
                    else:
                        bn0_n, bn1_n, bn2_n = bn0, bn1, bn2

                    unclamped = hit & (raw_alpha <= jnp.float32(MAX_ALPHA))
                    va_m = jnp.where(unclamped, va_term, jnp.float32(0.0))
                    g_op = jnp.sum(vis * va_m)
                    plgpu.atomic_add(g_opa_ref, (fg,), g_op, mask=(g_op != jnp.float32(0.0)))

                    v_d2 = jnp.float32(-0.5) * raw_alpha * va_m
                    vcx = jnp.float32(2.0) * v_d2 * cx
                    vcy = jnp.float32(2.0) * v_d2 * cy
                    vcz = jnp.float32(2.0) * v_d2 * cz
                    v_grd0 = gro1 * vcz - gro2 * vcy
                    v_grd1 = gro2 * vcx - gro0 * vcz
                    v_grd2 = gro0 * vcy - gro1 * vcx
                    v_gro0 = vcy * grd2 - vcz * grd1
                    v_gro1 = vcz * grd0 - vcx * grd2
                    v_gro2 = vcx * grd1 - vcy * grd0

                    gs0_hd = z1d
                    gs1_hd = z1d
                    gs2_hd = z1d
                    if use_hit_distance:
                        v_hd = fac * vr[cdim - 1]
                        hd_ok = hd > jnp.float32(1e-12)
                        inv_hd = jnp.where(
                            hd_ok,
                            v_hd / jnp.where(hd_ok, hd, jnp.float32(1.0)),
                            jnp.float32(0.0),
                        )
                        vhv0 = hv0 * inv_hd
                        vhv1 = hv1 * inv_hd
                        vhv2 = hv2 * inv_hd
                        gs0_hd = vhv0 * grd0 * t_hit
                        gs1_hd = vhv1 * grd1 * t_hit
                        gs2_hd = vhv2 * grd2 * t_hit
                        v_grd0 = v_grd0 + vhv0 * s0 * t_hit
                        v_grd1 = v_grd1 + vhv1 * s1 * t_hit
                        v_grd2 = v_grd2 + vhv2 * s2 * t_hit
                        v_thit = vhv0 * s0 * grd0 + vhv1 * s1 * grd1 + vhv2 * s2 * grd2
                        v_grd0 = v_grd0 - v_thit * gro0
                        v_grd1 = v_grd1 - v_thit * gro1
                        v_grd2 = v_grd2 - v_thit * gro2
                        v_gro0 = v_gro0 - v_thit * grd0
                        v_gro1 = v_gro1 - v_thit * grd1
                        v_gro2 = v_gro2 - v_thit * grd2

                    dot_vg = v_grd0 * grd0 + v_grd1 * grd1 + v_grd2 * grd2
                    v_grdr0 = (v_grd0 - dot_vg * grd0) * grd_inv
                    v_grdr1 = (v_grd1 - dot_vg * grd1) * grd_inv
                    v_grdr2 = (v_grd2 - dot_vg * grd2) * grd_inv

                    s0_m = (s0 > jnp.float32(1e-8)).astype(jnp.float32) * is0
                    s1_m = (s1 > jnp.float32(1e-8)).astype(jnp.float32) * is1
                    s2_m = (s2 > jnp.float32(1e-8)).astype(jnp.float32) * is2

                    vrtr0 = v_grdr0 * is0
                    vrtr1 = v_grdr1 * is1
                    vrtr2 = v_grdr2 * is2

                    if pinhole_inline:
                        s_vgro0 = jnp.sum(v_gro0)
                        s_vgro1 = jnp.sum(v_gro1)
                        s_vgro2 = jnp.sum(v_gro2)
                        if use_hit_distance:
                            gs0_s = (
                                jnp.sum(gs0_hd - s0_m * (v_grdr0 * grd_r0)) - s0_m * s_vgro0 * gro0
                            )
                            gs1_s = (
                                jnp.sum(gs1_hd - s1_m * (v_grdr1 * grd_r1)) - s1_m * s_vgro1 * gro1
                            )
                            gs2_s = (
                                jnp.sum(gs2_hd - s2_m * (v_grdr2 * grd_r2)) - s2_m * s_vgro2 * gro2
                            )
                        else:
                            gs0_s = (
                                jnp.float32(-1.0)
                                * s0_m
                                * (s_vgro0 * gro0 + jnp.sum(v_grdr0 * grd_r0))
                            )
                            gs1_s = (
                                jnp.float32(-1.0)
                                * s1_m
                                * (s_vgro1 * gro1 + jnp.sum(v_grdr1 * grd_r1))
                            )
                            gs2_s = (
                                jnp.float32(-1.0)
                                * s2_m
                                * (s_vgro2 * gro2 + jnp.sum(v_grdr2 * grd_r2))
                            )
                        sv_td0 = s_vgro0 * is0
                        sv_td1 = s_vgro1 * is1
                        sv_td2 = s_vgro2 * is2

                        vr00 = rd0 * vrtr0
                        vr01 = rd0 * vrtr1
                        vr02 = rd0 * vrtr2
                        vr10 = rd1 * vrtr0
                        vr11 = rd1 * vrtr1
                        vr12 = rd1 * vrtr2
                        vr20 = rd2 * vrtr0
                        vr21 = rd2 * vrtr1
                        vr22 = rd2 * vrtr2
                        if return_normals:
                            vr02 = vr02 + sign_n * fac * vn0
                            vr12 = vr12 + sign_n * fac * vn1
                            vr22 = vr22 + sign_n * fac * vn2

                        svw_r = jnp.sum(
                            y * vr02 + z * vr10 + x * vr21 - z * vr01 - x * vr12 - y * vr20
                        )
                        svx_r = jnp.sum(
                            y * vr01
                            + z * vr02
                            + y * vr10
                            - jnp.float32(2.0) * x * vr11
                            - w * vr12
                            + z * vr20
                            + w * vr21
                            - jnp.float32(2.0) * x * vr22
                        )
                        svy_r = jnp.sum(
                            jnp.float32(-2.0) * y * vr00
                            + x * vr01
                            + w * vr02
                            + x * vr10
                            + z * vr12
                            - w * vr20
                            + z * vr21
                            - jnp.float32(2.0) * y * vr22
                        )
                        svz_r = jnp.sum(
                            jnp.float32(-2.0) * z * vr00
                            - w * vr01
                            + x * vr02
                            + w * vr10
                            - jnp.float32(2.0) * z * vr11
                            + y * vr12
                            + x * vr20
                            + y * vr21
                        )
                        d00, d01, d02 = d0 * sv_td0, d0 * sv_td1, d0 * sv_td2
                        d10, d11, d12 = d1 * sv_td0, d1 * sv_td1, d1 * sv_td2
                        d20, d21, d22 = d2_v * sv_td0, d2_v * sv_td1, d2_v * sv_td2
                        vw = jnp.float32(2.0) * (
                            svw_r + y * d02 + z * d10 + x * d21 - z * d01 - x * d12 - y * d20
                        )
                        vx = jnp.float32(2.0) * (
                            svx_r
                            + y * d01
                            + z * d02
                            + y * d10
                            - jnp.float32(2.0) * x * d11
                            - w * d12
                            + z * d20
                            + w * d21
                            - jnp.float32(2.0) * x * d22
                        )
                        vy = jnp.float32(2.0) * (
                            svy_r
                            + jnp.float32(-2.0) * y * d00
                            + x * d01
                            + w * d02
                            + x * d10
                            + z * d12
                            - w * d20
                            + z * d21
                            - jnp.float32(2.0) * y * d22
                        )
                        vz = jnp.float32(2.0) * (
                            svz_r
                            + jnp.float32(-2.0) * z * d00
                            - w * d01
                            + x * d02
                            + w * d10
                            - jnp.float32(2.0) * z * d11
                            + y * d12
                            + x * d20
                            + y * d21
                        )
                    else:
                        gs0_p = (
                            gs0_hd - s0_m * (v_gro0 * gro0 + v_grdr0 * grd_r0)
                            if use_hit_distance
                            else jnp.float32(-1.0) * s0_m * (v_gro0 * gro0 + v_grdr0 * grd_r0)
                        )
                        gs1_p = (
                            gs1_hd - s1_m * (v_gro1 * gro1 + v_grdr1 * grd_r1)
                            if use_hit_distance
                            else jnp.float32(-1.0) * s1_m * (v_gro1 * gro1 + v_grdr1 * grd_r1)
                        )
                        gs2_p = (
                            gs2_hd - s2_m * (v_gro2 * gro2 + v_grdr2 * grd_r2)
                            if use_hit_distance
                            else jnp.float32(-1.0) * s2_m * (v_gro2 * gro2 + v_grdr2 * grd_r2)
                        )
                        gs0_s = jnp.sum(gs0_p)
                        gs1_s = jnp.sum(gs1_p)
                        gs2_s = jnp.sum(gs2_p)

                        vrtd0 = v_gro0 * is0
                        vrtd1 = v_gro1 * is1
                        vrtd2 = v_gro2 * is2
                        sv_td0 = jnp.sum(vrtd0)
                        sv_td1 = jnp.sum(vrtd1)
                        sv_td2 = jnp.sum(vrtd2)

                        vr00 = d0 * vrtd0 + rd0 * vrtr0
                        vr01 = d0 * vrtd1 + rd0 * vrtr1
                        vr02 = d0 * vrtd2 + rd0 * vrtr2
                        vr10 = d1 * vrtd0 + rd1 * vrtr0
                        vr11 = d1 * vrtd1 + rd1 * vrtr1
                        vr12 = d1 * vrtd2 + rd1 * vrtr2
                        vr20 = d2_v * vrtd0 + rd2 * vrtr0
                        vr21 = d2_v * vrtd1 + rd2 * vrtr1
                        vr22 = d2_v * vrtd2 + rd2 * vrtr2
                        if return_normals:
                            vr02 = vr02 + sign_n * fac * vn0
                            vr12 = vr12 + sign_n * fac * vn1
                            vr22 = vr22 + sign_n * fac * vn2

                        vw = jnp.float32(2.0) * jnp.sum(
                            y * vr02 + z * vr10 + x * vr21 - z * vr01 - x * vr12 - y * vr20
                        )
                        vx = jnp.float32(2.0) * jnp.sum(
                            y * vr01
                            + z * vr02
                            + y * vr10
                            - jnp.float32(2.0) * x * vr11
                            - w * vr12
                            + z * vr20
                            + w * vr21
                            - jnp.float32(2.0) * x * vr22
                        )
                        vy = jnp.float32(2.0) * jnp.sum(
                            jnp.float32(-2.0) * y * vr00
                            + x * vr01
                            + w * vr02
                            + x * vr10
                            + z * vr12
                            - w * vr20
                            + z * vr21
                            - jnp.float32(2.0) * y * vr22
                        )
                        vz = jnp.float32(2.0) * jnp.sum(
                            jnp.float32(-2.0) * z * vr00
                            - w * vr01
                            + x * vr02
                            + w * vr10
                            - jnp.float32(2.0) * z * vr11
                            + y * vr12
                            + x * vr20
                            + y * vr21
                        )

                    gm0_s = jnp.float32(-1.0) * (r00 * sv_td0 + r01 * sv_td1 + r02 * sv_td2)
                    gm1_s = jnp.float32(-1.0) * (r10 * sv_td0 + r11 * sv_td1 + r12 * sv_td2)
                    gm2_s = jnp.float32(-1.0) * (r20 * sv_td0 + r21 * sv_td1 + r22 * sv_td2)
                    dot_vq = vw * w + vx * x + vy * y + vz * z
                    gq0_s = (vw - dot_vq * w) * q_inv
                    gq1_s = (vx - dot_vq * x) * q_inv
                    gq2_s = (vy - dot_vq * y) * q_inv
                    gq3_s = (vz - dot_vq * z) * q_inv

                    plgpu.atomic_add(
                        g_m_ref, (bg_idx * jnp.int32(3),), gm0_s, mask=(gm0_s != jnp.float32(0.0))
                    )
                    plgpu.atomic_add(
                        g_m_ref,
                        (bg_idx * jnp.int32(3) + jnp.int32(1),),
                        gm1_s,
                        mask=(gm1_s != jnp.float32(0.0)),
                    )
                    plgpu.atomic_add(
                        g_m_ref,
                        (bg_idx * jnp.int32(3) + jnp.int32(2),),
                        gm2_s,
                        mask=(gm2_s != jnp.float32(0.0)),
                    )
                    plgpu.atomic_add(
                        g_q_ref, (bg_idx * jnp.int32(4),), gq0_s, mask=(gq0_s != jnp.float32(0.0))
                    )
                    plgpu.atomic_add(
                        g_q_ref,
                        (bg_idx * jnp.int32(4) + jnp.int32(1),),
                        gq1_s,
                        mask=(gq1_s != jnp.float32(0.0)),
                    )
                    plgpu.atomic_add(
                        g_q_ref,
                        (bg_idx * jnp.int32(4) + jnp.int32(2),),
                        gq2_s,
                        mask=(gq2_s != jnp.float32(0.0)),
                    )
                    plgpu.atomic_add(
                        g_q_ref,
                        (bg_idx * jnp.int32(4) + jnp.int32(3),),
                        gq3_s,
                        mask=(gq3_s != jnp.float32(0.0)),
                    )
                    plgpu.atomic_add(
                        g_s_ref, (bg_idx * jnp.int32(3),), gs0_s, mask=(gs0_s != jnp.float32(0.0))
                    )
                    plgpu.atomic_add(
                        g_s_ref,
                        (bg_idx * jnp.int32(3) + jnp.int32(1),),
                        gs1_s,
                        mask=(gs1_s != jnp.float32(0.0)),
                    )
                    plgpu.atomic_add(
                        g_s_ref,
                        (bg_idx * jnp.int32(3) + jnp.int32(2),),
                        gs2_s,
                        mask=(gs2_s != jnp.float32(0.0)),
                    )
                    return T_b, tuple(buf_list), bn0_n, bn1_n, bn2_n

                res_state = lax.cond(any_hit, _do_hit, lambda _: (T, buf, bn0, bn1, bn2), None)
                return (step - jnp.int32(1), *res_state)

            lax.while_loop(cond, body, (block_max_last, T_final, buf0, bn_init, bn_init, bn_init))

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((bn_alloc * 3,), jnp.float32),
            jax.ShapeDtypeStruct((bn_alloc * 4,), jnp.float32),
            jax.ShapeDtypeStruct((bn_alloc * 3,), jnp.float32),
            jax.ShapeDtypeStruct((in_alloc * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((in_alloc,), jnp.float32),
            jax.ShapeDtypeStruct((bg_alloc,), jnp.float32),
        ),
        grid=(total_tiles, subs_per_tile),
        input_output_aliases={17: 0, 18: 1, 19: 2, 20: 3, 21: 4, 22: 5},
        compiler_params=plgpu.CompilerParams(num_warps=1, num_stages=2),
    )(
        m_1d,
        q_1d,
        s_1d,
        col_1d,
        opa_1d,
        ro_1d,
        rd_1d,
        rv_1d,
        off_1d,
        fid_1d,
        bg_1d,
        msk_1d,
        ft_1d,
        ll_1d,
        v_rgb_1d,
        v_alpha_1d,
        v_rnor_1d,
        gm0,
        gq0,
        gs0,
        gcol0,
        gop0,
        gbg0,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29),
)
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
):
    del B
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
):
    del B
    rgb, alpha, rnor, final_t, last_local, cnt = _forward_eval3d_pallas(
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
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3) if return_normals else rnor,
        last_local,
        cnt,
    ), (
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
        final_t,
        last_local,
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
        bg,
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
    ) = res
    v_rgb, v_alpha, v_rnor, _, _ = cotangents
    gm, gq, gs, gcol, gop, gbg = _backward_eval3d_pallas(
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
        v_rgb.astype(jnp.float32).reshape(-1),
        v_alpha.astype(jnp.float32).reshape(-1),
        v_rnor.astype(jnp.float32).reshape(-1),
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
    )
    return (
        gm[: B * N * 3].reshape(B, N, 3),
        gq[: B * N * 4].reshape(B, N, 4),
        gs[: B * N * 3].reshape(B, N, 3),
        gcol[: n_imgs * N * cdim].reshape(n_imgs * N, cdim),
        gop[: n_imgs * N],
        gbg if has_bg else jnp.zeros_like(bg),
        jnp.zeros_like(ro_a),
        jnp.zeros_like(rd_a),
        None,
        None,
        None,
        None,
        None,
    )


_eval3d_pallas_op.defvjp(_eval3d_pallas_fwd, _eval3d_pallas_bwd)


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
) -> tuple[Array, Array, Array | None, Array | None, Array | None]:
    """Pallas-Triton GPU Eval3D ray-Gaussian rasterizer with exact custom_vjp."""
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(isect_offsets.shape[-3])
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = B * C
    D = int(colors.shape[-1])
    n_isects = int(flatten_ids.shape[0])

    means_bn = means.astype(jnp.float32).reshape(B, N, 3)
    quats_bn = quats.astype(jnp.float32).reshape(B, N, 4)
    scales_bn = scales.astype(jnp.float32).reshape(B, N, 3)
    colors_in = colors.astype(jnp.float32).reshape(n_imgs * N, D)
    opas_in = opacities.astype(jnp.float32).reshape(n_imgs * N)
    pinhole_inline = pinhole_cam is not None
    if pinhole_inline:
        ro_1d = jax.lax.stop_gradient(pinhole_cam.astype(jnp.float32).reshape(-1))
        rd_1d = jnp.zeros((1,), dtype=jnp.float32)
        rv_1d = jnp.zeros((1,), dtype=jnp.int8)
    else:
        assert ray_o is not None and ray_d is not None and ray_valid is not None
        ro_1d = jax.lax.stop_gradient(
            jnp.broadcast_to(ray_o, (n_imgs, image_height, image_width, 3))
            .astype(jnp.float32)
            .reshape(-1)
        )
        rd_1d = jax.lax.stop_gradient(
            jnp.broadcast_to(ray_d, (n_imgs, image_height, image_width, 3))
            .astype(jnp.float32)
            .reshape(-1)
        )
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
