# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU generic 2DGS forward/backward dispatch wrappers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import (
    Array,
    lax,
)
from jax.pallas import (
    align_to,
    cdiv,
    mosaic_gpu as plgpu,
)

from .._constants import (
    ALPHA_THRESHOLD,
    FILTER_INV_SQUARE_2DGS,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from ._mgpu import (
    mgpu_any_cta,
    mgpu_arange,
    mgpu_atomic_add,
    mgpu_call,
    mgpu_flush_smem_atomics,
    mgpu_full,
    mgpu_load,
    mgpu_prefetch_chunk_to_smem,
    mgpu_program_id,
    mgpu_smem_load_scalar,
    mgpu_store,
    mgpu_warp_reduce_store_pack,
    mgpu_zero_buffers,
    mgpu_zero_buffers_warp32,
    mgpu_zeros,
)
from ._mlir_math import _subtile_shape
from ._rasterize_2dgs_aux import (
    _BWD_CHUNK_2DGS,
    _BWD_SPLIT_STRIDE,
    _FWD_CHUNK_2DGS,
    _FWD_SPLIT_HI_MAX_TASKS_2DGS,
    _FWD_SPLIT_HI_MAX_TILES_2DGS,
    _FWD_SPLIT_HI_MIN_LEN_2DGS,
    _FWD_SPLIT_MAX_TASKS_2DGS,
    _FWD_SPLIT_MAX_TILES_2DGS,
    _FWD_SPLIT_MIN_LEN_2DGS,
    _NEG_LOG2E,
    _combine_fwd_split_2dgs,
    _plan_fwd_split_2dgs,
)
from ._rasterize_2dgs_fused_bwd import _backward_2dgs_pallas_fused
from ._rasterize_2dgs_fused_fwd import _forward_2dgs_pallas_fused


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
    packed_1d: Array | None = None,
    use_aos: bool = False,
    aos_stride: int = 20,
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
    precomputed_cofactors: bool = False,
    tile_order_1d: Array | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
    compute_aux: bool = True,
    skip_median: bool = False,
):
    if tile_size == 16 and cdim <= 4:
        packed_arg = jnp.zeros((1,), dtype=jnp.float32) if packed_1d is None else packed_1d
        total_tiles_f = n_imgs * tw * th
        use_split_f = split_max_ckpts > 0 and use_aos and save_bwd_state and n_isects > 0
        fwd_seg_f = split_stride if use_split_f else _BWD_SPLIT_STRIDE
        hi_res_fwd_split = total_tiles_f >= 1024
        fs_min_len = _FWD_SPLIT_HI_MIN_LEN_2DGS if hi_res_fwd_split else _FWD_SPLIT_MIN_LEN_2DGS
        fs_tiles_cap = (
            _FWD_SPLIT_HI_MAX_TILES_2DGS if hi_res_fwd_split else _FWD_SPLIT_MAX_TILES_2DGS
        )
        fs_tasks_cap = (
            _FWD_SPLIT_HI_MAX_TASKS_2DGS if hi_res_fwd_split else _FWD_SPLIT_MAX_TASKS_2DGS
        )
        use_fwd_split = (
            use_aos
            and tile_order_1d is not None
            and ((not compute_aux) or skip_median)
            and (not has_mask)
            and 256 <= total_tiles_f <= 8192
            and n_isects >= fs_min_len * 4
        )
        fs_max_tiles = min(fs_tiles_cap, total_tiles_f)
        fs_max_tasks = min(fs_tasks_cap, max(cdiv(n_isects, fwd_seg_f), 1))
        fs_meta = fs_tinfo = fs_task = fs_flag = None
        if use_fwd_split:
            assert tile_order_1d is not None
            fs_meta, fs_tinfo, fs_task, fs_flag = _plan_fwd_split_2dgs(
                off_1d,
                pc_1d,
                tile_order_1d,
                total_tiles=total_tiles_f,
                n_isects=n_isects,
                has_pair_count=has_pair_count,
                fwd_seg=fwd_seg_f,
                min_len=fs_min_len,
                max_tiles=fs_max_tiles,
                max_tasks=fs_max_tasks,
            )
        raw_out = _forward_2dgs_pallas_fused(
            m2d_1d,
            rt_1d,
            col_1d,
            opa_1d,
            nor_1d,
            off_1d,
            fid_1d,
            bg_1d,
            msk_1d,
            pc_1d,
            packed_arg,
            n_imgs=n_imgs,
            width=width,
            height=height,
            tw=tw,
            th=th,
            n_isects=n_isects,
            cdim=cdim,
            has_bg=has_bg,
            has_mask=has_mask,
            distloss=distloss,
            has_pair_count=has_pair_count,
            save_bwd_state=save_bwd_state,
            use_aos=use_aos,
            aos_stride=aos_stride,
            precomputed_cofactors=precomputed_cofactors,
            tile_order_1d=tile_order_1d,
            split_max_ckpts=split_max_ckpts,
            split_stride=split_stride,
            compute_aux=compute_aux,
            skip_median=skip_median,
            fwd_split_plan=(fs_meta, fs_task, fs_flag) if use_fwd_split else None,  # type: ignore[arg-type]
            fwd_split_max_tasks=fs_max_tasks if use_fwd_split else 0,
            fwd_split_seg=fwd_seg_f,
        )
        if use_fwd_split:
            assert fs_meta is not None and fs_tinfo is not None
            rgb, alpha, rnor, distort, med, ft, awz, ll = raw_out[:8]
            if use_split_f:
                ck_cnt, ck_meta, ck_buf, tlseg = raw_out[8:12]
                part_buf, part_last = raw_out[12:14]
            else:
                d_i32 = jnp.zeros((1,), dtype=jnp.int32)
                d_f32 = jnp.zeros((1,), dtype=jnp.float32)
                ck_cnt = ck_meta = tlseg = d_i32
                ck_buf = d_f32
                part_buf, part_last = raw_out[8:10]
            merged = _combine_fwd_split_2dgs(
                fs_meta,
                fs_tinfo,
                part_buf,
                part_last,
                bg_1d,
                rgb,
                alpha,
                rnor,
                distort,
                ft,
                awz,
                ll,
                ck_cnt,
                ck_meta,
                ck_buf,
                tlseg,
                n_imgs=n_imgs,
                width=width,
                height=height,
                tw=tw,
                th=th,
                cdim=cdim,
                has_bg=has_bg,
                compute_aux=compute_aux,
                distloss=distloss,
                save_bwd_state=save_bwd_state,
                use_split=use_split_f,
                split_max_ckpts=split_max_ckpts,
                fwd_seg=fwd_seg_f,
                max_tiles=fs_max_tiles,
            )
            rgb, alpha, rnor, distort, ft, awz, ll = merged[:7]
            if use_split_f:
                ck_cnt, ck_meta, ck_buf, tlseg = merged[7:11]
                return (rgb, alpha, rnor, distort, med, ft, awz, ll, ck_cnt, ck_meta, ck_buf, tlseg)
            return (rgb, alpha, rnor, distort, med, ft, awz, ll)
        return raw_out
    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_w = 16
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, align_to(n_pix, 128))
    chunk_sz = _FWD_CHUNK_2DGS
    prefetch_col = cdim <= 8
    n_attr = 15 + (cdim if prefetch_col else 0)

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
        s_idx_ref,
        s_attr_ref,
    ):
        tile_global = mgpu_program_id(0)
        sub_id = mgpu_program_id(1)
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
        px_f = xs.astype(jnp.float32) + jnp.float32(0.5)
        py_f = ys.astype(jnp.float32) + jnp.float32(0.5)

        z1d = mgpu_zeros(vec_n, jnp.float32)
        acc0 = tuple(z1d for _ in range(cdim))
        t0 = mgpu_full(vec_n, jnp.float32(1.0), jnp.float32)
        alive0 = in_img
        last0 = mgpu_full(vec_n, jnp.int32(-1), jnp.int32)
        dist0 = z1d if distloss else jnp.float32(0.0)
        awz0 = z1d if distloss else jnp.float32(0.0)

        fwd_fields: list[tuple[bool, object, int, int, float]] = [
            *((False, rt_ref, 9, m_i, 0.0) for m_i in range(9)),
            (False, m2d_ref, 2, 0, 0.0),
            (False, m2d_ref, 2, 1, 0.0),
            (False, opa_ref, 1, 0, 0.0),
            *((False, nor_ref, 3, n_i, 0.0) for n_i in range(3)),
        ]
        if prefetch_col:
            for c in range(cdim):
                fwd_fields.append((False, col_ref, cdim, c, 0.0))

        def cond(carry):
            idx = carry[0]
            alive = carry[9]
            return (idx < end) & mgpu_any_cta(alive)

        def body(carry):
            idx, acc, n0, n1, n2, T, distort, accum_wz, med_d, alive, last_local = carry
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
            )

            def step_k(k, st):
                acc_s, n0_s, n1_s, n2_s, T_s, dist_s, awz_s, med_s, alive_s, last_s = st
                cur = idx + jnp.int32(k)
                g = mgpu_smem_load_scalar(s_idx_ref, k)
                g_ok = g >= jnp.int32(0)
                gs = jnp.maximum(g, jnp.int32(0))
                k_i32 = jnp.int32(k)
                m00 = mgpu_smem_load_scalar(s_attr_ref, k_i32)
                m01 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(chunk_sz) + k_i32)
                m02 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(2 * chunk_sz) + k_i32)
                m10 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(3 * chunk_sz) + k_i32)
                m11 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(4 * chunk_sz) + k_i32)
                m12 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(5 * chunk_sz) + k_i32)
                m20 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(6 * chunk_sz) + k_i32)
                m21 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(7 * chunk_sz) + k_i32)
                m22 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(8 * chunk_sz) + k_i32)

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

                mx = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(9 * chunk_sz) + k_i32)
                my = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(10 * chunk_sz) + k_i32)
                dx = mx - px_f
                dy = my - py_f
                gw_2d = jnp.float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                sigma = jnp.float32(0.5) * jnp.minimum(gw_3d, gw_2d)

                op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(11 * chunk_sz) + k_i32)
                alpha = jnp.minimum(
                    jnp.float32(MAX_ALPHA),
                    op * jnp.exp2(jnp.float32(_NEG_LOG2E) * jnp.maximum(sigma, jnp.float32(0.0))),
                )
                hit = (
                    alive_s
                    & g_ok
                    & zz_ok
                    & (sigma >= jnp.float32(0.0))
                    & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                )
                next_T = T_s * (jnp.float32(1.0) - alpha)
                keep = next_T > jnp.float32(TRANSMITTANCE_THRESHOLD)
                contrib = hit & keep
                fac = jnp.where(contrib, alpha * T_s, jnp.float32(0.0))

                base_c = gs * jnp.int32(cdim)
                acc_list = []
                z_g = jnp.float32(0.0)
                for c in range(cdim):
                    cv = (
                        mgpu_smem_load_scalar(s_attr_ref, jnp.int32((15 + c) * chunk_sz) + k_i32)
                        if prefetch_col
                        else col_ref[base_c + jnp.int32(c)]
                    )
                    acc_list.append(acc_s[c] + fac * cv)
                    if c == cdim - 1:
                        z_g = cv
                nor0 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(12 * chunk_sz) + k_i32)
                nor1 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(13 * chunk_sz) + k_i32)
                nor2 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(14 * chunk_sz) + k_i32)
                n0_n = n0_s + fac * nor0
                n1_n = n1_s + fac * nor1
                n2_n = n2_s + fac * nor2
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
                alive_n = jnp.where(hit, keep, alive_s & g_ok)
                return (
                    tuple(acc_list),
                    n0_n,
                    n1_n,
                    n2_n,
                    T_n,
                    distort_n,
                    accum_wz_n,
                    med_n,
                    alive_n,
                    last_n,
                )

            st_n = lax.fori_loop(
                0,
                chunk_sz,
                step_k,
                (acc, n0, n1, n2, T, distort, accum_wz, med_d, alive, last_local),
            )
            return (idx + jnp.int32(chunk_sz), *st_n)

        if n_isects > 0:
            _, acc, n0, n1, n2, T, distort, accum_wz, med_d, _, last_local = lax.while_loop(
                cond, body, (start, acc0, z1d, z1d, z1d, t0, dist0, awz0, z1d, alive0, last0)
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
            mgpu_store(out_rgb_ref, pix_idx * jnp.int32(cdim) + jnp.int32(c), val, mask=in_img)
        mgpu_store(out_alpha_ref, pix_idx, jnp.float32(1.0) - T, mask=in_img)
        mgpu_store(out_nor_ref, pix_idx * jnp.int32(3), n0, mask=in_img)
        mgpu_store(out_nor_ref, pix_idx * jnp.int32(3) + jnp.int32(1), n1, mask=in_img)
        mgpu_store(out_nor_ref, pix_idx * jnp.int32(3) + jnp.int32(2), n2, mask=in_img)
        mgpu_store(out_dist_ref, pix_idx, distort if distloss else z1d, mask=in_img)
        mgpu_store(out_med_ref, pix_idx, med_d, mask=in_img)
        if save_bwd_state:
            mgpu_store(out_ft_ref, pix_idx, T, mask=in_img)
            mgpu_store(out_awz_ref, pix_idx, accum_wz if distloss else z1d, mask=in_img)
            mgpu_store(out_ll_ref, pix_idx, last_local, mask=in_img)

    return mgpu_call(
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
        scratch_types=(
            plgpu.SMEM((chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
        ),
        compiler_params=None,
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
    packed_1d: Array | None = None,
    use_aos: bool = False,
    aos_stride: int = 20,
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
    gid_slot: int | None = None,
    tile_order_1d: Array | None = None,
    split_state: tuple[Array, Array, Array, Array, Array, Array, Array] | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
    ckpt_has_dist: bool = False,
    ckpt_has_nor: bool = True,
    zero_radii_1d: Array | None = None,
    zero_words: bool = False,
    dep_split: bool = False,
    mask_sh_grad: bool = False,
):
    """2DGS backward. ``dep_split`` (fused 16x16 AoS path only) returns the last feature
    channel's gradient as an eighth output and the other channels in the color gradient.
    With ``zero_words``, ``zero_radii_1d`` holds visibility words (one per 32 rows)."""
    m_alloc = max(m_count, 1)
    bg_alloc = n_imgs * cdim if has_bg else 1
    fused_16 = tile_size == 16 and cdim <= 4
    assert not dep_split or (fused_16 and use_aos)
    col_dim = cdim - 1 if dep_split else cdim
    alloc_nor = has_normal_grad or not fused_16
    nor_alloc = m_alloc * 3 if alloc_nor else 1

    if n_isects == 0 and not has_bg:
        empty = (
            jnp.zeros((m_alloc * 2,), dtype=jnp.float32),
            jnp.zeros((m_alloc * 9,), dtype=jnp.float32),
            jnp.zeros((m_alloc * col_dim,), dtype=jnp.float32),
            jnp.zeros((m_alloc,), dtype=jnp.float32),
            jnp.zeros((m_alloc * 3,), dtype=jnp.float32),
            jnp.zeros((m_alloc * 2,), dtype=jnp.float32),
            jnp.zeros((bg_alloc,), dtype=jnp.float32),
        )
        return (*empty, jnp.zeros((m_alloc,), dtype=jnp.float32)) if dep_split else empty

    zero_sizes = [
        m_alloc * 2,
        m_alloc * 9,
        m_alloc * col_dim,
        m_alloc,
        nor_alloc,
        m_alloc * 2,
    ]
    row_mults = [2, 9, col_dim, -1, 3 if alloc_nor else 0, 2]
    if has_bg:
        zero_sizes.append(bg_alloc)
        row_mults.append(0)
    if dep_split:
        zero_sizes.append(m_alloc)
        row_mults.append(1)
    if mask_sh_grad and zero_radii_1d is not None:
        # Keep gradient buffers out of the forward sort/pack live set.
        zero_radii_1d, v_rgb_1d = jax.lax.optimization_barrier((zero_radii_1d, v_rgb_1d))
    zero_bufs = (
        mgpu_zero_buffers_warp32(
            zero_sizes, row_mults, zero_radii_1d, m_count, vis_words=zero_words
        )
        if zero_radii_1d is not None and m_count > 0
        else mgpu_zero_buffers(zero_sizes)
    )

    if tile_size == 16 and cdim <= 4:
        packed_arg = jnp.zeros((1,), dtype=jnp.float32) if packed_1d is None else packed_1d
        return _backward_2dgs_pallas_fused(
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
            packed_arg,
            zero_bufs,
            zero_sizes=zero_sizes,
            n_imgs=n_imgs,
            width=width,
            height=height,
            tw=tw,
            th=th,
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
            gid_slot=gid_slot,
            tile_order_1d=tile_order_1d,
            split_state=split_state,
            split_max_ckpts=split_max_ckpts,
            split_stride=split_stride,
            ckpt_has_dist=ckpt_has_dist,
            ckpt_has_nor=ckpt_has_nor,
            dep_split=dep_split,
            mask_sh_grad=mask_sh_grad,
        )

    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    # 8x16 sub-tile activates all 128 threads in the warpgroup while keeping register pressure compact
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, 16)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, align_to(n_pix, 128))
    chunk_sz = _BWD_CHUNK_2DGS
    prefetch_col = cdim <= 8
    batch_col = cdim <= 8
    n_attr = 15 + (cdim if prefetch_col else 0)
    n_grad = 17 + (cdim if batch_col else 0)
    n_ro = 16
    n_grad_bufs = len(zero_sizes)

    def kernel(*k_args):
        (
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
        ) = k_args[:n_ro]
        out_refs = k_args[n_ro + n_grad_bufs : n_ro + 2 * n_grad_bufs]
        s_idx_ref, s_attr_ref, s_grad_ref = k_args[n_ro + 2 * n_grad_bufs :]
        g_m2d_ref, g_rt_ref, g_col_ref, g_opa_ref, g_nor_ref, g_den_ref = out_refs[:6]
        g_bg_ref = out_refs[6] if has_bg else None
        tile_global = mgpu_program_id(0)
        sub_id = mgpu_program_id(1)
        sub_y = sub_id // jnp.int32(subs_x)
        sub_x = sub_id % jnp.int32(subs_x)
        img_id = tile_global // jnp.int32(num_tiles_per_img)
        tile_local = tile_global % jnp.int32(num_tiles_per_img)
        ty = tile_local // jnp.int32(tw)
        tx = tile_local % jnp.int32(tw)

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
        px_f = xs.astype(jnp.float32) + jnp.float32(0.5)
        py_f = ys.astype(jnp.float32) + jnp.float32(0.5)

        start = off_ref[tile_global]
        my_last = mgpu_load(ll_ref, pix_idx, mask=in_img, other=jnp.int32(-1))
        if has_mask:
            msk_ok = mgpu_load(msk_ref, tile_global, upcast_i8_to_i32=True) != jnp.int32(0)
            my_last = lax.cond(
                msk_ok,
                lambda x: x,
                lambda _: mgpu_full(vec_n, jnp.int32(-1), jnp.int32),
                my_last,
            )
        T_final = mgpu_load(ft_ref, pix_idx, mask=in_img, other=jnp.float32(1.0))
        v_a = mgpu_load(va_ref, pix_idx, mask=in_img, other=jnp.float32(0.0))
        if distloss:
            accum_wz = mgpu_load(awz_ref, pix_idx, mask=in_img, other=jnp.float32(0.0))
            v_d = mgpu_load(vdist_ref, pix_idx, mask=in_img, other=jnp.float32(0.0))
        else:
            accum_wz = jnp.float32(0.0)
            v_d = jnp.float32(0.0)
        vn0 = mgpu_load(vnor_ref, pix_idx * jnp.int32(3), mask=in_img, other=jnp.float32(0.0))
        vn1 = mgpu_load(
            vnor_ref, pix_idx * jnp.int32(3) + jnp.int32(1), mask=in_img, other=jnp.float32(0.0)
        )
        vn2 = mgpu_load(
            vnor_ref, pix_idx * jnp.int32(3) + jnp.int32(2), mask=in_img, other=jnp.float32(0.0)
        )
        vr = tuple(
            mgpu_load(
                vrgb_ref,
                pix_idx * jnp.int32(cdim) + jnp.int32(c),
                mask=in_img,
                other=jnp.float32(0.0),
            )
            for c in range(cdim)
        )
        z1d = mgpu_zeros(vec_n, jnp.float32)
        bg_dot = z1d
        if has_bg:
            for c in range(cdim):
                bg_c = bg_ref[img_id * jnp.int32(cdim) + jnp.int32(c)]
                bg_dot = bg_dot + bg_c * vr[c]
                bg_grad = jnp.sum(jnp.where(in_img, T_final * vr[c], jnp.float32(0.0)))
                mgpu_atomic_add(
                    g_bg_ref,
                    img_id * jnp.int32(cdim) + jnp.int32(c),
                    bg_grad,
                    mask=(bg_grad != jnp.float32(0.0)),
                )
        tf_vabg = T_final * (v_a - bg_dot) if has_bg else T_final * v_a

        bwd_fields: list[tuple[bool, object, int, int, float]] = [
            *((False, rt_ref, 9, m_i, 0.0) for m_i in range(9)),
            (False, m2d_ref, 2, 0, 0.0),
            (False, m2d_ref, 2, 1, 0.0),
            (False, opa_ref, 1, 0, 0.0),
            *((False, nor_ref, 3, n_i, 0.0) for n_i in range(3)),
        ]
        if prefetch_col:
            for c in range(cdim):
                bwd_fields.append((False, col_ref, cdim, c, 0.0))

        flush_specs: list[tuple[int, bool, object, int, int]] = [
            (0, False, g_m2d_ref, 2, 0),
            (1, False, g_m2d_ref, 2, 1),
            *((2 + m_i, False, g_rt_ref, 9, m_i) for m_i in range(9)),
            (11, False, g_opa_ref, 1, 0),
            *((12 + n_i, False, g_nor_ref, 3, n_i) for n_i in range(3)),
            (15, False, g_den_ref, 2, 0),
            (16, False, g_den_ref, 2, 1),
        ]
        if batch_col:
            for c in range(cdim):
                flush_specs.append((17 + c, False, g_col_ref, cdim, c))

        if n_isects > 0:
            block_max_last = jnp.max(my_last)
            buf0 = tuple(z1d for _ in range(cdim))
            suf_w0 = z1d if distloss else jnp.float32(0.0)
            suf_wz0 = z1d if distloss else jnp.float32(0.0)
            buf_dist0 = z1d if distloss else jnp.float32(0.0)
            last_isect = max(n_isects - 1, 0)

            def cond(carry):
                return carry[0] >= jnp.int32(0)

            def body(carry):
                base_step, T, buf, bn0, bn1, bn2, suf_w, suf_wz, buf_dist = carry
                mgpu_prefetch_chunk_to_smem(
                    fid_ref,
                    s_idx_ref,
                    s_attr_ref,
                    base_step=base_step,
                    start=start,
                    end_or_last=jnp.int32(last_isect),
                    chunk_sz=chunk_sz,
                    reverse=True,
                    field_specs=bwd_fields,
                    s_grad=s_grad_ref,
                    n_grad_rows=n_grad,
                    grad_warps=4,
                )

                def inner(k, st):
                    T_s, buf_s, bn0_s, bn1_s, bn2_s, suf_w_s, suf_wz_s, buf_dist_s, any_c = st
                    step = base_step - jnp.int32(k)
                    k_i32 = jnp.int32(k)
                    g = mgpu_smem_load_scalar(s_idx_ref, k_i32)
                    gs = jnp.maximum(g, jnp.int32(0))
                    m00 = mgpu_smem_load_scalar(s_attr_ref, k_i32)
                    m01 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(chunk_sz) + k_i32)
                    m02 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(2 * chunk_sz) + k_i32)
                    m10 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(3 * chunk_sz) + k_i32)
                    m11 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(4 * chunk_sz) + k_i32)
                    m12 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(5 * chunk_sz) + k_i32)
                    m20 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(6 * chunk_sz) + k_i32)
                    m21 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(7 * chunk_sz) + k_i32)
                    m22 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(8 * chunk_sz) + k_i32)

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

                    mx = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(9 * chunk_sz) + k_i32)
                    my = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(10 * chunk_sz) + k_i32)
                    dx = mx - px_f
                    dy = my - py_f
                    gw_2d = jnp.float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                    use_3d = gw_3d <= gw_2d
                    sigma = jnp.float32(0.5) * jnp.where(use_3d, gw_3d, gw_2d)
                    vis = jnp.exp2(jnp.float32(_NEG_LOG2E) * jnp.maximum(sigma, jnp.float32(0.0)))
                    op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(11 * chunk_sz) + k_i32)
                    raw_alpha = op * vis
                    alpha = jnp.minimum(jnp.float32(MAX_ALPHA), raw_alpha)
                    hit = (
                        (g >= jnp.int32(0))
                        & in_img
                        & (step <= my_last)
                        & zz_ok
                        & (sigma >= jnp.float32(0.0))
                        & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                    )
                    any_hit = mgpu_any_cta(hit)

                    def _do_hit(_):
                        ra = jnp.float32(1.0) / jnp.maximum(
                            jnp.float32(MIN_ONE_MINUS_ALPHA), jnp.float32(1.0) - alpha
                        )
                        T_b = jnp.where(hit, T_s * ra, T_s)
                        fac = jnp.where(hit, alpha * T_b, jnp.float32(0.0))
                        va_term = tf_vabg * ra

                        base_c = gs * jnp.int32(cdim)
                        buf_list = []
                        col_grad_vecs = []
                        gc_last = z1d
                        z_g = jnp.float32(0.0)
                        for c in range(cdim):
                            col_c = (
                                mgpu_smem_load_scalar(
                                    s_attr_ref, jnp.int32((15 + c) * chunk_sz) + k_i32
                                )
                                if prefetch_col
                                else col_ref[base_c + jnp.int32(c)]
                            )
                            gc_pix = fac * vr[c]
                            if distloss and c == cdim - 1:
                                z_g = col_c
                                gc_last = gc_pix
                                if batch_col:
                                    col_grad_vecs.append(z1d)
                            else:
                                if batch_col:
                                    col_grad_vecs.append(gc_pix)
                                else:
                                    gc_sum = jnp.sum(gc_pix)
                                    mgpu_atomic_add(
                                        g_col_ref,
                                        base_c + jnp.int32(c),
                                        gc_sum,
                                        mask=(gc_sum != jnp.float32(0.0)),
                                    )
                            va_term = va_term + (col_c * T_b - buf_s[c] * ra) * vr[c]
                            buf_list.append(buf_s[c] + col_c * fac)

                        nor0 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(12 * chunk_sz) + k_i32)
                        nor1 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(13 * chunk_sz) + k_i32)
                        nor2 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(14 * chunk_sz) + k_i32)
                        gn0_p = fac * vn0
                        gn1_p = fac * vn1
                        gn2_p = fac * vn2
                        va_term = (
                            va_term
                            + (nor0 * T_b - bn0_s * ra) * vn0
                            + (nor1 * T_b - bn1_s * ra) * vn1
                            + (nor2 * T_b - bn2_s * ra) * vn2
                        )
                        bn0_n = bn0_s + nor0 * fac
                        bn1_n = bn1_s + nor1 * fac
                        bn2_n = bn2_s + nor2 * fac

                        if distloss:
                            pref_w = jnp.float32(1.0) - T_b
                            pref_wz = accum_wz - suf_wz_s - fac * z_g
                            dD_dw = jnp.float32(2.0) * (
                                z_g * pref_w - pref_wz + suf_wz_s - z_g * suf_w_s
                            )
                            dD_dz = jnp.float32(2.0) * fac * (pref_w - suf_w_s)
                            va_term = va_term + v_d * (T_b * dD_dw - ra * buf_dist_s)
                            gc_last = gc_last + v_d * dD_dz
                            if batch_col:
                                col_grad_vecs[cdim - 1] = gc_last
                            else:
                                gc_last_sum = jnp.sum(gc_last)
                                mgpu_atomic_add(
                                    g_col_ref,
                                    base_c + jnp.int32(cdim - 1),
                                    gc_last_sum,
                                    mask=(gc_last_sum != jnp.float32(0.0)),
                                )
                            suf_w_n = suf_w_s + fac
                            suf_wz_n = suf_wz_s + fac * z_g
                            buf_dist_n = buf_dist_s + fac * dD_dw
                        else:
                            suf_w_n, suf_wz_n, buf_dist_n = suf_w_s, suf_wz_s, buf_dist_s

                        unclamped = hit & (raw_alpha <= jnp.float32(MAX_ALPHA))
                        va_m = jnp.where(unclamped, va_term, jnp.float32(0.0))
                        gop_p = vis * va_m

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

                        grt0_p = jnp.float32(0.0) - v_hu0
                        grt1_p = jnp.float32(0.0) - v_hu1
                        grt2_p = jnp.float32(0.0) - v_hu2
                        grt3_p = jnp.float32(0.0) - v_hv0
                        grt4_p = jnp.float32(0.0) - v_hv1
                        grt5_p = jnp.float32(0.0) - v_hv2
                        grt6_p = px_f * v_hu0 + py_f * v_hv0
                        grt7_p = px_f * v_hu1 + py_f * v_hv1
                        grt8_p = px_f * v_hu2 + py_f * v_hv2

                        gmx_pix = v_sig_2d * jnp.float32(FILTER_INV_SQUARE_2DGS) * dx
                        gmy_pix = v_sig_2d * jnp.float32(FILTER_INV_SQUARE_2DGS) * dy

                        if absgrad:
                            v_px = v_hu0 * m20 + v_hu1 * m21 + v_hu2 * m22
                            v_py = v_hv0 * m20 + v_hv1 * m21 + v_hv2 * m22
                            gdx_p = jnp.abs(jnp.where(use_3d, jnp.float32(0.0) - v_px, gmx_pix))
                            gdy_p = jnp.abs(jnp.where(use_3d, jnp.float32(0.0) - v_py, gmy_pix))
                        else:
                            gdx_p = m20 * grt0_p + m21 * grt1_p + m22 * grt2_p + gmx_pix
                            gdy_p = m20 * grt3_p + m21 * grt4_p + m22 * grt5_p + gmy_pix

                        pack_vecs = [
                            gmx_pix,
                            gmy_pix,
                            grt0_p,
                            grt1_p,
                            grt2_p,
                            grt3_p,
                            grt4_p,
                            grt5_p,
                            grt6_p,
                            grt7_p,
                            grt8_p,
                            gop_p,
                            gn0_p,
                            gn1_p,
                            gn2_p,
                            gdx_p,
                            gdy_p,
                            *col_grad_vecs,
                        ]
                        mgpu_warp_reduce_store_pack(
                            s_grad_ref, k, chunk_sz, pack_vecs, active_mask=hit
                        )

                        return (
                            T_b,
                            tuple(buf_list),
                            bn0_n,
                            bn1_n,
                            bn2_n,
                            suf_w_n,
                            suf_wz_n,
                            buf_dist_n,
                            any_c | any_hit,
                        )

                    return lax.cond(any_hit, _do_hit, lambda _: st, None)

                init_st = (T, buf, bn0, bn1, bn2, suf_w, suf_wz, buf_dist, jnp.bool_(False))
                (
                    T_n,
                    buf_n,
                    bn0_n,
                    bn1_n,
                    bn2_n,
                    suf_w_n,
                    suf_wz_n,
                    buf_dist_n,
                    chunk_any,
                ) = lax.fori_loop(0, chunk_sz, inner, init_st)

                def _flush(_):
                    mgpu_flush_smem_atomics(
                        s_idx_ref,
                        s_grad_ref,
                        chunk_sz=chunk_sz,
                        flush_specs=flush_specs,
                        grad_warps=4,
                    )
                    return None

                lax.cond(chunk_any, _flush, lambda _: None, None)
                return (
                    base_step - jnp.int32(chunk_sz),
                    T_n,
                    buf_n,
                    bn0_n,
                    bn1_n,
                    bn2_n,
                    suf_w_n,
                    suf_wz_n,
                    buf_dist_n,
                )

            lax.while_loop(
                cond,
                body,
                (block_max_last, T_final, buf0, z1d, z1d, z1d, suf_w0, suf_wz0, buf_dist0),
            )

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in zero_sizes),
        grid=(total_tiles, subs_per_tile),
        input_output_aliases={n_ro + i: i for i in range(n_grad_bufs)},
        scratch_types=(
            plgpu.SMEM((chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
            plgpu.SMEM((4 * n_grad * chunk_sz,), jnp.float32),
        ),
        compiler_params=None,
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
        *zero_bufs,
    )
    gm, grt, gcol, gop, gnor, gden = res[:6]
    gbg = res[6] if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    return gm, grt, gcol, gop, gnor, gden, gbg
