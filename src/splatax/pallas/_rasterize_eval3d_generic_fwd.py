# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU generic Eval3D forward wrapper."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import (
    Array,
    lax,
)
from jax.pallas import (
    align_to,
    mosaic_gpu as plgpu,
)

from .._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from ._mgpu import (
    mgpu_any_cta,
    mgpu_arange,
    mgpu_call,
    mgpu_full,
    mgpu_load,
    mgpu_prefetch_chunk_to_smem,
    mgpu_program_id,
    mgpu_smem_load_scalar,
    mgpu_store,
    mgpu_zeros,
)
from ._mlir_math import _subtile_shape
from ._rasterize_eval3d_aux import (
    _BWD_SPLIT_STRIDE,
    _FWD_CHUNK_EVAL3D,
    _NEG_HALF_LOG2E,
    _load_rays,
    _quat_to_rot,
)
from ._rasterize_eval3d_fused_fwd import _forward_eval3d_pallas_fused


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
    packed_fwd_1d: Array | None = None,
    use_aos: bool = False,
    fwd_stride: int = 16,
    tile_order_1d: Array | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
):
    if tile_size in (8, 16) and cdim <= 4:
        pf = packed_fwd_1d if packed_fwd_1d is not None else jnp.zeros((1,), dtype=jnp.float32)
        return _forward_eval3d_pallas_fused(
            pf,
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
            pc_1d,
            n_imgs=n_imgs,
            C=C,
            N=N,
            width=width,
            height=height,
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
            save_bwd_state=save_bwd_state,
            use_aos=use_aos and packed_fwd_1d is not None,
            fwd_stride=fwd_stride,
            tile_size=tile_size,
            tile_order_1d=tile_order_1d,
            split_max_ckpts=split_max_ckpts,
            split_stride=split_stride,
        )
    pixels = n_imgs * height * width
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_w = 16
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, align_to(n_pix, 128))
    chunk_sz = _FWD_CHUNK_EVAL3D
    prefetch_col = cdim <= 8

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
        s_idx_ref,
        s_attr_ref,
    ):
        block_id = mgpu_program_id(0)
        tile_global = block_id // jnp.int32(subs_per_tile)
        sub_id = block_id % jnp.int32(subs_per_tile)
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
            jnp.clip(pc_ref[jnp.int32(0)], jnp.int32(0), jnp.int32(n_isects))
            if has_pair_count
            else jnp.int32(n_isects)
        )
        end = jnp.where(tile_global + jnp.int32(1) < jnp.int32(total_tiles), next_off, last_end)
        if has_mask:
            end = jnp.where(
                mgpu_load(msk_ref, tile_global, upcast_i8_to_i32=True) != jnp.int32(0),
                end,
                start,
            )

        idx_flat = mgpu_arange(vec_n, jnp.int32)
        ly = idx_flat // jnp.int32(sub_w)
        lx = idx_flat % jnp.int32(sub_w)
        tile_ly = sub_y * jnp.int32(sub_h) + ly
        tile_lx = sub_x * jnp.int32(sub_w) + lx
        ys = ty * jnp.int32(tile_size) + tile_ly
        xs = tx * jnp.int32(tile_size) + tile_lx
        in_img = (
            (idx_flat < jnp.int32(n_pix))
            & (tile_ly < jnp.int32(tile_size))
            & (tile_lx < jnp.int32(tile_size))
            & (ys < jnp.int32(height))
            & (xs < jnp.int32(width))
        )
        pix_idx = (img_id * jnp.int32(height) + ys) * jnp.int32(width) + xs

        ro0, ro1, ro2, rd0, rd1, rd2, r_ok = _load_rays(
            ro_ref, rd_ref, rv_ref, img_id, xs, ys, pix_idx, in_img, pinhole_inline
        )

        z1d = mgpu_zeros(vec_n, jnp.float32)
        acc0 = tuple(z1d for _ in range(cdim))
        t0 = mgpu_full(vec_n, jnp.float32(1.0), jnp.float32)
        alive0 = r_ok
        last0 = mgpu_full(vec_n, jnp.int32(-1), jnp.int32)
        cnt0 = mgpu_zeros(vec_n, jnp.int32)
        n_init = z1d if return_normals else jnp.float32(0.0)

        fwd_fields: list[tuple[bool, object, int, int, float]] = [
            (True, m_ref, 3, 0, 0.0),
            (True, m_ref, 3, 1, 0.0),
            (True, m_ref, 3, 2, 0.0),
            (True, q_ref, 4, 0, 1.0),
            (True, q_ref, 4, 1, 0.0),
            (True, q_ref, 4, 2, 0.0),
            (True, q_ref, 4, 3, 0.0),
            (True, s_ref, 3, 0, 1.0),
            (True, s_ref, 3, 1, 1.0),
            (True, s_ref, 3, 2, 1.0),
            (False, opa_ref, 1, 0, 0.0),
        ]
        col_row: list[int] = []
        if prefetch_col:
            for c in range(cdim):
                if not (use_hit_distance and c == cdim - 1):
                    col_row.append(len(fwd_fields))
                    fwd_fields.append((False, col_ref, cdim, c, 0.0))
                else:
                    col_row.append(-1)

        def cond(carry):
            idx = carry[0]
            alive = carry[6]
            return (idx < end) & mgpu_any_cta(alive)

        def body(carry):
            idx, acc, n0, n1, n2, T, alive, last_local, cnt = carry
            mgpu_prefetch_chunk_to_smem(
                fid_ref,
                s_idx_ref,
                s_attr_ref,
                base_step=idx,
                start=start,
                end_or_last=end,
                chunk_sz=chunk_sz,
                reverse=False,
                field_specs=fwd_fields,
                b_offset=b_idx * jnp.int32(N),
                mod_n_gauss=N,
            )

            def step_k(k, st):
                acc_s, n0_s, n1_s, n2_s, T_s, alive_s, last_s, cnt_s = st
                cur = idx + jnp.int32(k)
                k_i32 = jnp.int32(k)
                flat_g = mgpu_smem_load_scalar(s_idx_ref, k_i32)
                g_ok = flat_g >= jnp.int32(0)
                fg = jnp.maximum(flat_g, jnp.int32(0))

                qw = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(3 * chunk_sz) + k_i32)
                qx = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(4 * chunk_sz) + k_i32)
                qy = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(5 * chunk_sz) + k_i32)
                qz = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(6 * chunk_sz) + k_i32)
                _, _, _, _, _, r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_rot(
                    qw, qx, qy, qz
                )
                s0 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(7 * chunk_sz) + k_i32)
                s1 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(8 * chunk_sz) + k_i32)
                s2 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(9 * chunk_sz) + k_i32)
                is0 = jnp.float32(1.0) / jnp.maximum(s0, jnp.float32(1e-8))
                is1 = jnp.float32(1.0) / jnp.maximum(s1, jnp.float32(1e-8))
                is2 = jnp.float32(1.0) / jnp.maximum(s2, jnp.float32(1e-8))
                rs00, rs10, rs20 = r00 * is0, r10 * is0, r20 * is0
                rs01, rs11, rs21 = r01 * is1, r11 * is1, r21 * is1
                rs02, rs12, rs22 = r02 * is2, r12 * is2, r22 * is2

                mx = mgpu_smem_load_scalar(s_attr_ref, k_i32)
                my = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(chunk_sz) + k_i32)
                mz = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(2 * chunk_sz) + k_i32)
                d0 = ro0 - mx
                d1 = ro1 - my
                d2_v = ro2 - mz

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
                op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(10 * chunk_sz) + k_i32)
                alpha = jnp.minimum(
                    jnp.float32(MAX_ALPHA),
                    op * jnp.exp2(jnp.float32(_NEG_HALF_LOG2E) * dist2),
                )
                hit = (
                    alive_s
                    & g_ok
                    & (t_hit >= jnp.float32(0.0))
                    & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                )
                next_T = T_s * (jnp.float32(1.0) - alpha)
                keep = next_T > jnp.float32(TRANSMITTANCE_THRESHOLD)
                contrib = hit & keep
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
                        cv = (
                            mgpu_smem_load_scalar(
                                s_attr_ref, jnp.int32(col_row[c] * chunk_sz) + k_i32
                            )
                            if prefetch_col
                            else mgpu_load(col_ref, base_c + jnp.int32(c))
                        )
                        acc_list.append(acc_s[c] + fac * cv)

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
                alive_n = jnp.where(hit, keep, alive_s & g_ok)
                return (tuple(acc_list), n0_n, n1_n, n2_n, T_n, alive_n, last_n, cnt_n)

            st_n = lax.fori_loop(
                0,
                chunk_sz,
                step_k,
                (acc, n0, n1, n2, T, alive, last_local, cnt),
            )
            return (idx + jnp.int32(chunk_sz), *st_n)

        if n_isects > 0:
            _, acc, n0, n1, n2, T, _, last_local, cnt = lax.while_loop(
                cond, body, (start, acc0, n_init, n_init, n_init, t0, alive0, last0, cnt0)
            )
        else:
            acc, n0, n1, n2, T, last_local, cnt = acc0, n_init, n_init, n_init, t0, last0, cnt0

        for c in range(cdim):
            val = acc[c]
            if has_bg:
                val = val + T * bg_ref[img_id * jnp.int32(cdim) + jnp.int32(c)]
            mgpu_store(out_rgb_ref, pix_idx * jnp.int32(cdim) + jnp.int32(c), val, mask=in_img)
        mgpu_store(out_alpha_ref, pix_idx, jnp.float32(1.0) - T, mask=in_img)
        if return_normals:
            mgpu_store(out_nor_ref, pix_idx * jnp.int32(3), n0, mask=in_img)
            mgpu_store(out_nor_ref, pix_idx * jnp.int32(3) + jnp.int32(1), n1, mask=in_img)
            mgpu_store(out_nor_ref, pix_idx * jnp.int32(3) + jnp.int32(2), n2, mask=in_img)
        if save_bwd_state:
            mgpu_store(out_ft_ref, pix_idx, T, mask=in_img)
        mgpu_store(out_ll_ref, pix_idx, last_local, mask=in_img)
        mgpu_store(out_cnt_ref, pix_idx, cnt, mask=in_img)

    n_attr = 11 + (
        len([x for x in range(cdim) if not (use_hit_distance and x == cdim - 1)])
        if prefetch_col
        else 0
    )
    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels * 3 if return_normals else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels if save_bwd_state else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.int32),
            jax.ShapeDtypeStruct((pixels,), jnp.int32),
        ),
        grid=(total_tiles * subs_per_tile,),  # CUDA caps the y and z axes at 65,535 blocks
        scratch_types=(
            plgpu.SMEM((2 * chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
        ),
        compiler_params=None,
    )(m_1d, q_1d, s_1d, col_1d, opa_1d, ro_1d, rd_1d, rv_1d, off_1d, fid_1d, bg_1d, msk_1d, pc_1d)
