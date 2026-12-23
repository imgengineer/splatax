# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU generic Eval3D backward and ray-grad kernels."""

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

from .._backend_utils import _eval3d_fwd_stride
from .._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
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
    mgpu_zeros,
)
from ._mlir_math import _subtile_shape
from ._rasterize_eval3d_aux import (
    _BWD_CHUNK_EVAL3D,
    _BWD_SPLIT_STRIDE,
    _NEG_HALF_LOG2E,
    _load_rays,
    _pack_aos_eval3d_pallas,
    _quat_to_rot,
)
from ._rasterize_eval3d_fused_bwd import _backward_eval3d_pallas_fused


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
    packed_fwd_1d: Array | None = None,
    packed_bwd_1d: Array | None = None,
    fwd_stride: int = 16,
    compute_ray_grad: bool = False,
    has_alpha_grad: bool = True,
    has_normal_grad: bool = True,
    tile_order_1d: Array | None = None,
    split_state: tuple[Array, Array, Array, Array, Array, Array] | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
):
    bn_alloc = max(B * N, 1)
    in_alloc = max(n_imgs * N, 1)
    bg_alloc = n_imgs * cdim if has_bg else 1

    if n_isects == 0 and not has_bg:
        return (
            jnp.zeros((bn_alloc * 3,), dtype=jnp.float32),
            jnp.zeros((bn_alloc * 4,), dtype=jnp.float32),
            jnp.zeros((bn_alloc * 3,), dtype=jnp.float32),
            jnp.zeros((in_alloc * cdim,), dtype=jnp.float32),
            jnp.zeros((in_alloc,), dtype=jnp.float32),
            jnp.zeros((bg_alloc,), dtype=jnp.float32),
            jnp.zeros_like(ro_1d),
            jnp.zeros_like(rd_1d),
        )

    if tile_size in (8, 16) and cdim <= 4:
        eff_stride = _eval3d_fwd_stride(cdim, use_hit_distance, return_normals)
        if n_isects > 0:
            if packed_fwd_1d is None or packed_bwd_1d is None:
                packed_fwd_1d, packed_bwd_1d = _pack_aos_eval3d_pallas(
                    m_1d,
                    q_1d,
                    s_1d,
                    col_1d,
                    opa_1d,
                    ro_1d,
                    bn_count=B * N,
                    in_count=n_imgs * N,
                    C=C,
                    N=N,
                    cdim=cdim,
                    use_hit_distance=use_hit_distance,
                    return_normals=return_normals,
                    pinhole_inline=pinhole_inline,
                    save_bwd_state=True,
                    fwd_stride=eff_stride,
                )
        else:
            if packed_fwd_1d is None:
                packed_fwd_1d = jnp.zeros((1,), dtype=jnp.float32)
            if packed_bwd_1d is None:
                packed_bwd_1d = jnp.zeros((1,), dtype=jnp.float32)
        zero_sizes = [bn_alloc * 3, bn_alloc * 4, bn_alloc * 3, in_alloc * cdim, in_alloc]
        if has_bg:
            zero_sizes.append(bg_alloc)
        if compute_ray_grad and pinhole_inline:
            zero_sizes.append(int(ro_1d.size))
        zero_bufs = mgpu_zero_buffers(zero_sizes)
        return _backward_eval3d_pallas_fused(
            packed_fwd_1d,
            packed_bwd_1d,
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
            zero_bufs,
            zero_sizes=zero_sizes,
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
            compute_ray_grad=compute_ray_grad,
            fwd_stride=eff_stride,
            tile_size=tile_size,
            has_alpha_grad=has_alpha_grad,
            has_normal_grad=has_normal_grad,
            tile_order_1d=tile_order_1d,
            split_state=split_state,
            split_max_ckpts=split_max_ckpts,
            split_stride=split_stride,
        )

    del packed_fwd_1d, packed_bwd_1d, fwd_stride
    zero_sizes = [bn_alloc * 3, bn_alloc * 4, bn_alloc * 3, in_alloc * cdim, in_alloc]
    if has_bg:
        zero_sizes.append(bg_alloc)
    zero_bufs = mgpu_zero_buffers(zero_sizes)

    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_w = 16
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, align_to(n_pix, 128))
    chunk_sz = _BWD_CHUNK_EVAL3D
    prefetch_col = cdim <= 8
    batch_col = cdim <= 8
    n_ro = 17
    n_grad_bufs = len(zero_sizes)

    def kernel(*k_args):
        (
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
        ) = k_args[:n_ro]
        out_refs = k_args[n_ro + n_grad_bufs : n_ro + 2 * n_grad_bufs]
        s_idx_ref, s_attr_ref, s_grad_ref = k_args[n_ro + 2 * n_grad_bufs :]
        g_m_ref, g_q_ref, g_s_ref, g_col_ref, g_opa_ref = out_refs[:5]
        g_bg_ref = out_refs[5] if has_bg else None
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

        start = off_ref[tile_global]
        my_last = mgpu_load(ll_ref, pix_idx, mask=r_ok, other=jnp.int32(-1))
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
        if return_normals:
            vn0 = mgpu_load(vnor_ref, pix_idx * jnp.int32(3), mask=in_img, other=jnp.float32(0.0))
            vn1 = mgpu_load(
                vnor_ref,
                pix_idx * jnp.int32(3) + jnp.int32(1),
                mask=in_img,
                other=jnp.float32(0.0),
            )
            vn2 = mgpu_load(
                vnor_ref,
                pix_idx * jnp.int32(3) + jnp.int32(2),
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
                mgpu_atomic_add(
                    g_bg_ref,
                    img_id * jnp.int32(cdim) + jnp.int32(c),
                    bg_grad,
                    mask=(bg_grad != jnp.float32(0.0)),
                )
        tf_vabg = T_final * (v_a - bg_dot) if has_bg else T_final * v_a

        bwd_fields: list[tuple[bool, object, int, int, float]] = [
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
                    col_row.append(len(bwd_fields))
                    bwd_fields.append((False, col_ref, cdim, c, 0.0))
                else:
                    col_row.append(-1)

        flush_specs: list[tuple[int, bool, object, int, int]] = [
            (0, True, g_m_ref, 3, 0),
            (1, True, g_m_ref, 3, 1),
            (2, True, g_m_ref, 3, 2),
            (3, True, g_q_ref, 4, 0),
            (4, True, g_q_ref, 4, 1),
            (5, True, g_q_ref, 4, 2),
            (6, True, g_q_ref, 4, 3),
            (7, True, g_s_ref, 3, 0),
            (8, True, g_s_ref, 3, 1),
            (9, True, g_s_ref, 3, 2),
            (10, False, g_opa_ref, 1, 0),
        ]
        if batch_col:
            row_c = 11
            for c in range(cdim):
                if not (use_hit_distance and c == cdim - 1):
                    flush_specs.append((row_c, False, g_col_ref, cdim, c))
                    row_c += 1

        if n_isects > 0:
            block_max_last = jnp.max(my_last)
            buf0 = tuple(z1d for _ in range(cdim))
            last_isect = max(n_isects - 1, 0)

            def cond(carry):
                return carry[0] >= jnp.int32(0)

            def body(carry):
                base_step, T, buf, bn0, bn1, bn2 = carry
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
                    n_grad_rows=len(flush_specs),
                    grad_warps=4,
                    b_offset=b_idx * jnp.int32(N),
                    mod_n_gauss=N,
                )

                def inner(k, st):
                    T_s, buf_s, bn0_s, bn1_s, bn2_s, any_c = st
                    step = base_step - jnp.int32(k)
                    k_i32 = jnp.int32(k)
                    flat_g = mgpu_smem_load_scalar(s_idx_ref, k_i32)
                    fg = jnp.maximum(flat_g, jnp.int32(0))

                    qw = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(3 * chunk_sz) + k_i32)
                    qx = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(4 * chunk_sz) + k_i32)
                    qy = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(5 * chunk_sz) + k_i32)
                    qz = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(6 * chunk_sz) + k_i32)
                    q_inv, w, x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_rot(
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
                    vis = jnp.exp2(jnp.float32(_NEG_HALF_LOG2E) * dist2)
                    op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(10 * chunk_sz) + k_i32)
                    raw_alpha = op * vis
                    alpha = jnp.minimum(jnp.float32(MAX_ALPHA), raw_alpha)
                    hit = (
                        (flat_g >= jnp.int32(0))
                        & r_ok
                        & (step <= my_last)
                        & (t_hit >= jnp.float32(0.0))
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

                        base_c = fg * jnp.int32(cdim)
                        buf_list = []
                        col_grad_vecs = []
                        hv0 = hv1 = hv2 = hd = z1d
                        for c in range(cdim):
                            if use_hit_distance and c == cdim - 1:
                                hv0 = s0 * grd0 * t_hit
                                hv1 = s1 * grd1 * t_hit
                                hv2 = s2 * grd2 * t_hit
                                hd = jnp.sqrt(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
                                va_term = va_term + (hd * T_b - buf_s[c] * ra) * vr[c]
                                buf_list.append(buf_s[c] + hd * fac)
                            else:
                                col_c = (
                                    mgpu_smem_load_scalar(
                                        s_attr_ref, jnp.int32(col_row[c] * chunk_sz) + k_i32
                                    )
                                    if prefetch_col
                                    else mgpu_load(col_ref, base_c + jnp.int32(c))
                                )
                                gc_pix = fac * vr[c]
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
                                + (nv0 * T_b - bn0_s * ra) * vn0
                                + (nv1 * T_b - bn1_s * ra) * vn1
                                + (nv2 * T_b - bn2_s * ra) * vn2
                            )
                            bn0_n = bn0_s + nv0 * fac
                            bn1_n = bn1_s + nv1 * fac
                            bn2_n = bn2_s + nv2 * fac
                        else:
                            bn0_n, bn1_n, bn2_n = bn0_s, bn1_s, bn2_s

                        unclamped = hit & (raw_alpha <= jnp.float32(MAX_ALPHA))
                        va_m = jnp.where(unclamped, va_term, jnp.float32(0.0))
                        gop_p = vis * va_m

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

                        if use_hit_distance:
                            gs0_p = gs0_hd - s0_m * (v_gro0 * gro0 + v_grdr0 * grd_r0)
                            gs1_p = gs1_hd - s1_m * (v_gro1 * gro1 + v_grdr1 * grd_r1)
                            gs2_p = gs2_hd - s2_m * (v_gro2 * gro2 + v_grdr2 * grd_r2)
                        else:
                            gs0_p = jnp.float32(-1.0) * s0_m * (v_gro0 * gro0 + v_grdr0 * grd_r0)
                            gs1_p = jnp.float32(-1.0) * s1_m * (v_gro1 * gro1 + v_grdr1 * grd_r1)
                            gs2_p = jnp.float32(-1.0) * s2_m * (v_gro2 * gro2 + v_grdr2 * grd_r2)

                        vrtd0 = v_gro0 * is0
                        vrtd1 = v_gro1 * is1
                        vrtd2 = v_gro2 * is2

                        gm0_p = jnp.float32(-1.0) * (r00 * vrtd0 + r01 * vrtd1 + r02 * vrtd2)
                        gm1_p = jnp.float32(-1.0) * (r10 * vrtd0 + r11 * vrtd1 + r12 * vrtd2)
                        gm2_p = jnp.float32(-1.0) * (r20 * vrtd0 + r21 * vrtd1 + r22 * vrtd2)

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

                        vw_p = jnp.float32(2.0) * (
                            y * vr02 + z * vr10 + x * vr21 - z * vr01 - x * vr12 - y * vr20
                        )
                        vx_p = jnp.float32(2.0) * (
                            y * vr01
                            + z * vr02
                            + y * vr10
                            - jnp.float32(2.0) * x * vr11
                            - w * vr12
                            + z * vr20
                            + w * vr21
                            - jnp.float32(2.0) * x * vr22
                        )
                        vy_p = jnp.float32(2.0) * (
                            jnp.float32(-2.0) * y * vr00
                            + x * vr01
                            + w * vr02
                            + x * vr10
                            + z * vr12
                            - w * vr20
                            + z * vr21
                            - jnp.float32(2.0) * y * vr22
                        )
                        vz_p = jnp.float32(2.0) * (
                            jnp.float32(-2.0) * z * vr00
                            - w * vr01
                            + x * vr02
                            + w * vr10
                            - jnp.float32(2.0) * z * vr11
                            + y * vr12
                            + x * vr20
                            + y * vr21
                        )
                        dot_p = vw_p * w + vx_p * x + vy_p * y + vz_p * z
                        gq0_p = (vw_p - dot_p * w) * q_inv
                        gq1_p = (vx_p - dot_p * x) * q_inv
                        gq2_p = (vy_p - dot_p * y) * q_inv
                        gq3_p = (vz_p - dot_p * z) * q_inv

                        pack_vecs = [
                            gm0_p,
                            gm1_p,
                            gm2_p,
                            gq0_p,
                            gq1_p,
                            gq2_p,
                            gq3_p,
                            gs0_p,
                            gs1_p,
                            gs2_p,
                            gop_p,
                            *col_grad_vecs,
                        ]
                        mgpu_warp_reduce_store_pack(
                            s_grad_ref, k, chunk_sz, pack_vecs, active_mask=hit
                        )

                        return (T_b, tuple(buf_list), bn0_n, bn1_n, bn2_n, any_c | any_hit)

                    return lax.cond(any_hit, _do_hit, lambda _: st, None)

                init_st = (T, buf, bn0, bn1, bn2, jnp.bool_(False))
                T_n, buf_n, bn0_n, bn1_n, bn2_n, chunk_any = lax.fori_loop(
                    0, chunk_sz, inner, init_st
                )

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
                return (base_step - jnp.int32(chunk_sz), T_n, buf_n, bn0_n, bn1_n, bn2_n)

            lax.while_loop(cond, body, (block_max_last, T_final, buf0, bn_init, bn_init, bn_init))

    n_attr = len(
        bwd_fields_count := [0]
        * (
            11
            + (
                len([x for x in range(cdim) if not (use_hit_distance and x == cdim - 1)])
                if prefetch_col
                else 0
            )
        )
    )
    n_grad = 11 + (
        len([x for x in range(cdim) if not (use_hit_distance and x == cdim - 1)])
        if batch_col
        else 0
    )
    del bwd_fields_count
    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in zero_sizes),
        grid=(total_tiles * subs_per_tile,),  # CUDA caps the y and z axes at 65,535 blocks
        input_output_aliases={n_ro + i: i for i in range(n_grad_bufs)},
        scratch_types=(
            plgpu.SMEM((2 * chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
            plgpu.SMEM((4 * n_grad * chunk_sz,), jnp.float32),
        ),
        compiler_params=None,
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
        *zero_bufs,
    )
    gm, gq, gs, gcol, gop = res[:5]
    gbg = res[5] if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    if compute_ray_grad:
        return gm, gq, gs, gcol, gop, gbg, None, None
    return gm, gq, gs, gcol, gop, gbg, jnp.zeros_like(ro_1d), jnp.zeros_like(rd_1d)


def _backward_eval3d_ray_grads_pallas(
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
) -> tuple[Array, Array]:
    """Dedicated Pallas kernel for Eval3D camera/ray gradients (DCE'd when unused)."""
    if n_isects == 0:
        return jnp.zeros_like(ro_1d), jnp.zeros_like(rd_1d)

    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_w = 16
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, align_to(n_pix, 128))
    chunk_sz = _BWD_CHUNK_EVAL3D
    prefetch_col = cdim <= 8
    ro_sz = int(ro_1d.size)
    rd_sz = int(rd_1d.size)
    zero_bufs = (
        mgpu_zero_buffers([ro_sz, rd_sz])
        if pinhole_inline
        else [
            jnp.zeros((ro_sz,), dtype=jnp.float32),
            jnp.zeros((rd_sz,), dtype=jnp.float32),
        ]
    )
    n_ro = 17

    def kernel(*k_args):
        (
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
        ) = k_args[:n_ro]
        g_ro_ref, g_rd_ref = k_args[n_ro + 2 : n_ro + 4]
        s_idx_ref, s_attr_ref = k_args[n_ro + 4 :]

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

        start = off_ref[tile_global]
        my_last = mgpu_load(ll_ref, pix_idx, mask=r_ok, other=jnp.int32(-1))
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
        if return_normals:
            vn0 = mgpu_load(vnor_ref, pix_idx * jnp.int32(3), mask=in_img, other=jnp.float32(0.0))
            vn1 = mgpu_load(
                vnor_ref, pix_idx * jnp.int32(3) + jnp.int32(1), mask=in_img, other=jnp.float32(0.0)
            )
            vn2 = mgpu_load(
                vnor_ref, pix_idx * jnp.int32(3) + jnp.int32(2), mask=in_img, other=jnp.float32(0.0)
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
        tf_vabg = T_final * (v_a - bg_dot) if has_bg else T_final * v_a

        bwd_fields: list[tuple[bool, object, int, int, float]] = [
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
                    col_row.append(len(bwd_fields))
                    bwd_fields.append((False, col_ref, cdim, c, 0.0))
                else:
                    col_row.append(-1)

        block_max_last = jnp.max(my_last)
        buf0 = tuple(z1d for _ in range(cdim))
        last_isect = max(n_isects - 1, 0)

        def cond(carry):
            return carry[0] >= jnp.int32(0)

        def body(carry):
            base_step, T, buf, bn0, bn1, bn2, gro_a0, gro_a1, gro_a2, grd_a0, grd_a1, grd_a2 = carry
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
                s_grad=None,
                n_grad_rows=0,
                grad_warps=4,
                b_offset=b_idx * jnp.int32(N),
                mod_n_gauss=N,
            )

            def inner(k, st):
                T_s, buf_s, bn0_s, bn1_s, bn2_s, roa0, roa1, roa2, rda0, rda1, rda2 = st
                step = base_step - jnp.int32(k)
                k_i32 = jnp.int32(k)
                flat_g = mgpu_smem_load_scalar(s_idx_ref, k_i32)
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
                vis = jnp.exp2(jnp.float32(_NEG_HALF_LOG2E) * dist2)
                op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(10 * chunk_sz) + k_i32)
                raw_alpha = op * vis
                alpha = jnp.minimum(jnp.float32(MAX_ALPHA), raw_alpha)
                hit = (
                    (flat_g >= jnp.int32(0))
                    & r_ok
                    & (step <= my_last)
                    & (t_hit >= jnp.float32(0.0))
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
                    base_c = fg * jnp.int32(cdim)
                    buf_list = []
                    hv0 = hv1 = hv2 = hd = z1d
                    for c in range(cdim):
                        if use_hit_distance and c == cdim - 1:
                            hv0 = s0 * grd0 * t_hit
                            hv1 = s1 * grd1 * t_hit
                            hv2 = s2 * grd2 * t_hit
                            hd = jnp.sqrt(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
                            va_term = va_term + (hd * T_b - buf_s[c] * ra) * vr[c]
                            buf_list.append(buf_s[c] + hd * fac)
                        else:
                            col_c = (
                                mgpu_smem_load_scalar(
                                    s_attr_ref, jnp.int32(col_row[c] * chunk_sz) + k_i32
                                )
                                if prefetch_col
                                else mgpu_load(col_ref, base_c + jnp.int32(c))
                            )
                            va_term = va_term + (col_c * T_b - buf_s[c] * ra) * vr[c]
                            buf_list.append(buf_s[c] + col_c * fac)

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
                            + (nv0 * T_b - bn0_s * ra) * vn0
                            + (nv1 * T_b - bn1_s * ra) * vn1
                            + (nv2 * T_b - bn2_s * ra) * vn2
                        )
                        bn0_n = bn0_s + nv0 * fac
                        bn1_n = bn1_s + nv1 * fac
                        bn2_n = bn2_s + nv2 * fac
                    else:
                        bn0_n, bn1_n, bn2_n = bn0_s, bn1_s, bn2_s

                    unclamped = hit & (raw_alpha <= jnp.float32(MAX_ALPHA))
                    va_m = jnp.where(unclamped, va_term, jnp.float32(0.0))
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

                    vrtr0 = v_grdr0 * is0
                    vrtr1 = v_grdr1 * is1
                    vrtr2 = v_grdr2 * is2
                    vrtd0 = v_gro0 * is0
                    vrtd1 = v_gro1 * is1
                    vrtd2 = v_gro2 * is2

                    gro_p0 = jnp.where(
                        hit, r00 * vrtd0 + r01 * vrtd1 + r02 * vrtd2, jnp.float32(0.0)
                    )
                    gro_p1 = jnp.where(
                        hit, r10 * vrtd0 + r11 * vrtd1 + r12 * vrtd2, jnp.float32(0.0)
                    )
                    gro_p2 = jnp.where(
                        hit, r20 * vrtd0 + r21 * vrtd1 + r22 * vrtd2, jnp.float32(0.0)
                    )
                    grd_p0 = jnp.where(
                        hit, r00 * vrtr0 + r01 * vrtr1 + r02 * vrtr2, jnp.float32(0.0)
                    )
                    grd_p1 = jnp.where(
                        hit, r10 * vrtr0 + r11 * vrtr1 + r12 * vrtr2, jnp.float32(0.0)
                    )
                    grd_p2 = jnp.where(
                        hit, r20 * vrtr0 + r21 * vrtr1 + r22 * vrtr2, jnp.float32(0.0)
                    )

                    return (
                        T_b,
                        tuple(buf_list),
                        bn0_n,
                        bn1_n,
                        bn2_n,
                        roa0 + gro_p0,
                        roa1 + gro_p1,
                        roa2 + gro_p2,
                        rda0 + grd_p0,
                        rda1 + grd_p1,
                        rda2 + grd_p2,
                    )

                return lax.cond(any_hit, _do_hit, lambda _: st, None)

            T_n, buf_n, bn0_n, bn1_n, bn2_n, ra0, ra1, ra2, da0, da1, da2 = lax.fori_loop(
                0,
                chunk_sz,
                inner,
                (T, buf, bn0, bn1, bn2, gro_a0, gro_a1, gro_a2, grd_a0, grd_a1, grd_a2),
            )
            return (
                base_step - jnp.int32(chunk_sz),
                T_n,
                buf_n,
                bn0_n,
                bn1_n,
                bn2_n,
                ra0,
                ra1,
                ra2,
                da0,
                da1,
                da2,
            )

        out_carry = lax.while_loop(
            cond,
            body,
            (
                block_max_last,
                T_final,
                buf0,
                bn_init,
                bn_init,
                bn_init,
                z1d,
                z1d,
                z1d,
                z1d,
                z1d,
                z1d,
            ),
        )
        gro_acc0, gro_acc1, gro_acc2, grd_acc0, grd_acc1, grd_acc2 = out_carry[6:12]
        valid_out = in_img & r_ok
        if pinhole_inline:
            cb = img_id * jnp.int32(16)
            inv_fx_c = ro_ref[cb + jnp.int32(12)]
            inv_fy_c = ro_ref[cb + jnp.int32(13)]
            cx_c = ro_ref[cb + jnp.int32(14)]
            cy_c = ro_ref[cb + jnp.int32(15)]
            dx_p = xs.astype(jnp.float32) + jnp.float32(0.5) - cx_c
            dy_p = ys.astype(jnp.float32) + jnp.float32(0.5) - cy_c
            u0 = dx_p * inv_fx_c
            u1 = dy_p * inv_fy_c
            inv_d = lax.rsqrt(u0 * u0 + u1 * u1 + jnp.float32(1.0))
            dc0 = u0 * inv_d
            dc1 = u1 * inv_d
            dc2 = inv_d
            cr0_c = ro_ref[cb + jnp.int32(3)]
            cr1_c = ro_ref[cb + jnp.int32(4)]
            cr2_c = ro_ref[cb + jnp.int32(5)]
            cr3_c = ro_ref[cb + jnp.int32(6)]
            cr4_c = ro_ref[cb + jnp.int32(7)]
            cr5_c = ro_ref[cb + jnp.int32(8)]
            cr6_c = ro_ref[cb + jnp.int32(9)]
            cr7_c = ro_ref[cb + jnp.int32(10)]
            cr8_c = ro_ref[cb + jnp.int32(11)]
            g_dc0 = cr0_c * grd_acc0 + cr3_c * grd_acc1 + cr6_c * grd_acc2
            g_dc1 = cr1_c * grd_acc0 + cr4_c * grd_acc1 + cr7_c * grd_acc2
            g_dc2 = cr2_c * grd_acc0 + cr5_c * grd_acc1 + cr8_c * grd_acc2
            dot_gdc = g_dc0 * dc0 + g_dc1 * dc1 + g_dc2 * dc2
            g_u0 = (g_dc0 - dot_gdc * dc0) * inv_d
            g_u1 = (g_dc1 - dot_gdc * dc1) * inv_d
            gp_vals = (
                gro_acc0,
                gro_acc1,
                gro_acc2,
                grd_acc0 * dc0,
                grd_acc0 * dc1,
                grd_acc0 * dc2,
                grd_acc1 * dc0,
                grd_acc1 * dc1,
                grd_acc1 * dc2,
                grd_acc2 * dc0,
                grd_acc2 * dc1,
                grd_acc2 * dc2,
                g_u0 * dx_p,
                g_u1 * dy_p,
                jnp.float32(-1.0) * g_u0 * inv_fx_c,
                jnp.float32(-1.0) * g_u1 * inv_fy_c,
            )
            for idx_p, gv in enumerate(gp_vals):
                s_val = jnp.sum(jnp.where(valid_out, gv, jnp.float32(0.0)))
                mgpu_atomic_add(
                    g_ro_ref, cb + jnp.int32(idx_p), s_val, mask=(s_val != jnp.float32(0.0))
                )
        else:
            mgpu_store(
                g_ro_ref, pix_idx * jnp.int32(3), jnp.where(valid_out, gro_acc0, z1d), mask=in_img
            )
            mgpu_store(
                g_ro_ref,
                pix_idx * jnp.int32(3) + jnp.int32(1),
                jnp.where(valid_out, gro_acc1, z1d),
                mask=in_img,
            )
            mgpu_store(
                g_ro_ref,
                pix_idx * jnp.int32(3) + jnp.int32(2),
                jnp.where(valid_out, gro_acc2, z1d),
                mask=in_img,
            )
            mgpu_store(
                g_rd_ref, pix_idx * jnp.int32(3), jnp.where(valid_out, grd_acc0, z1d), mask=in_img
            )
            mgpu_store(
                g_rd_ref,
                pix_idx * jnp.int32(3) + jnp.int32(1),
                jnp.where(valid_out, grd_acc1, z1d),
                mask=in_img,
            )
            mgpu_store(
                g_rd_ref,
                pix_idx * jnp.int32(3) + jnp.int32(2),
                jnp.where(valid_out, grd_acc2, z1d),
                mask=in_img,
            )

    n_attr = 11 + (
        len([x for x in range(cdim) if not (use_hit_distance and x == cdim - 1)])
        if prefetch_col
        else 0
    )
    res_rg = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((ro_sz,), jnp.float32),
            jax.ShapeDtypeStruct((rd_sz,), jnp.float32),
        ),
        grid=(total_tiles * subs_per_tile,),  # CUDA caps the y and z axes at 65,535 blocks
        input_output_aliases={n_ro: 0, n_ro + 1: 1},
        scratch_types=(
            plgpu.SMEM((2 * chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
        ),
        compiler_params=None,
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
        *zero_bufs,
    )
    return res_rg[0], res_rg[1]
