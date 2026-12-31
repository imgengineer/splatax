# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU generic 3DGS forward/backward dispatch wrappers."""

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

from ..constants import ALPHA_THRESHOLD, MAX_ALPHA, MIN_ONE_MINUS_ALPHA, TRANSMITTANCE_THRESHOLD
from ..numerics import _fixed_order_sum
from ._mgpu import (
    mgpu_arange,
    mgpu_call,
    mgpu_full,
    mgpu_program_id,
    mgpu_zero_buffers,
    mgpu_zero_buffers_warp32,
    mgpu_zeros,
)
from ._mgpu_mem import (
    mgpu_any_cta,
    mgpu_atomic_add,
    mgpu_flush_smem_atomics,
    mgpu_load,
    mgpu_prefetch_chunk_to_smem,
    mgpu_smem_load_scalar,
    mgpu_store,
    mgpu_warp_reduce_store_pack,
)
from ._mlir_math import _subtile_shape
from ._rasterize_3dgs_aux import (
    _BWD_CHUNK,
    _BWD_SPLIT_STRIDE,
    _FWD_CHUNK,
    _FWD_SPLIT_MAX_TASKS_3DGS,
    _FWD_SPLIT_MAX_TILES_3DGS,
    _FWD_SPLIT_MIN_LEN_3DGS,
    _NEG_LOG2E,
    _combine_fwd_split_3dgs,
    _plan_fwd_split_3dgs,
)
from ._rasterize_3dgs_fused_bwd import (
    GaussianGradients,
    _backward_3dgs_pallas_fused,
    gradient_row,
)
from ._rasterize_3dgs_fused_fwd import _forward_3dgs_pallas_fused
from ._rasterize_3dgs_t8 import _backward_3dgs_pallas_t8, _forward_3dgs_pallas_t8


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
    packed_1d: Array | None = None,
    use_aos: bool = False,
    aos_stride: int = 12,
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
    tile_order_1d: Array | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
    adaptive_split: bool = False,
    min_transmittance: float = TRANSMITTANCE_THRESHOLD,
) -> tuple[Array, ...]:
    """The images, and with ``save_bwd_state`` what the backward pass needs.

    Only the kernel for tiles of 16 pixels and up to 8 channels reads ``min_transmittance``.
    """
    if tile_size == 16 and cdim <= 8:
        packed_arg = jnp.zeros((1,), dtype=jnp.float32) if packed_1d is None else packed_1d
        total_tiles_f = n_imgs * tw * th
        use_bwd_split_f = split_max_ckpts > 0 and use_aos and save_bwd_state and n_isects > 0
        use_fwd_split = (
            use_aos
            and tile_order_1d is not None
            and (not has_mask)
            and cdim <= 4
            and total_tiles_f >= 64
            and n_isects >= _FWD_SPLIT_MIN_LEN_3DGS
        )
        if use_fwd_split:
            assert tile_order_1d is not None
            fs_meta, fs_tinfo, fs_task, fs_flag, fs_zero = _plan_fwd_split_3dgs(
                off_1d,
                pc_1d,
                tile_order_1d,
                total_tiles=total_tiles_f,
                n_isects=n_isects,
                has_pair_count=has_pair_count,
                fwd_seg=split_stride,
                min_len=_FWD_SPLIT_MIN_LEN_3DGS,
                max_tiles=_FWD_SPLIT_MAX_TILES_3DGS,
                max_tasks=_FWD_SPLIT_MAX_TASKS_3DGS,
            )
            raw_fwd = _forward_3dgs_pallas_fused(
                m2d_1d,
                con_1d,
                col_1d,
                opa_1d,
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
                has_pair_count=has_pair_count,
                save_bwd_state=save_bwd_state,
                use_aos=use_aos,
                aos_stride=aos_stride,
                tile_order_1d=tile_order_1d,
                split_max_ckpts=split_max_ckpts,
                split_stride=split_stride,
                adaptive_split=adaptive_split,
                min_transmittance=min_transmittance,
                fwd_split_plan=(fs_meta, fs_task, fs_flag),
                zero_count=fs_zero,
                fwd_split_max_tasks=_FWD_SPLIT_MAX_TASKS_3DGS,
                fwd_split_seg=split_stride,
            )
            pairs = ()
            if save_bwd_state:
                raw_fwd, pairs = raw_fwd[:-2], raw_fwd[-2:]
            part_buf, part_last = raw_fwd[-2:]
            dummy_i32 = jnp.zeros((1,), dtype=jnp.int32)
            dummy_f32 = jnp.zeros((1,), dtype=jnp.float32)
            joined = _combine_fwd_split_3dgs(
                fs_meta,
                fs_tinfo,
                part_buf,
                part_last,
                bg_1d,
                raw_fwd[0],
                raw_fwd[1],
                raw_fwd[2],
                raw_fwd[3],
                raw_fwd[4] if save_bwd_state else dummy_i32,
                raw_fwd[5] if use_bwd_split_f else dummy_i32,
                raw_fwd[6] if use_bwd_split_f else dummy_i32,
                raw_fwd[7] if use_bwd_split_f else dummy_f32,
                n_imgs=n_imgs,
                width=width,
                height=height,
                tw=tw,
                th=th,
                cdim=cdim,
                has_bg=has_bg,
                save_bwd_state=save_bwd_state,
                use_split=use_bwd_split_f,
                split_max_ckpts=split_max_ckpts,
                fwd_seg=split_stride,
                max_tiles=_FWD_SPLIT_MAX_TILES_3DGS,
                adaptive_split=adaptive_split,
                min_transmittance=min_transmittance,
            )
            return *joined, *pairs
        return _forward_3dgs_pallas_fused(
            m2d_1d,
            con_1d,
            col_1d,
            opa_1d,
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
            has_pair_count=has_pair_count,
            save_bwd_state=save_bwd_state,
            use_aos=use_aos,
            aos_stride=aos_stride,
            tile_order_1d=tile_order_1d,
            split_max_ckpts=split_max_ckpts,
            split_stride=split_stride,
            adaptive_split=adaptive_split,
            min_transmittance=min_transmittance,
        )
    if tile_size == 8 and cdim <= 8:
        packed_arg = jnp.zeros((1,), dtype=jnp.float32) if packed_1d is None else packed_1d
        return _forward_3dgs_pallas_t8(
            m2d_1d,
            con_1d,
            col_1d,
            opa_1d,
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
            has_pair_count=has_pair_count,
            save_bwd_state=save_bwd_state,
            use_aos=use_aos,
            aos_stride=aos_stride,
        )
    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_h = 16 if cdim <= 4 else 8
    target_w = 16
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, target_h, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, align_to(n_pix, 128))
    chunk_sz = _FWD_CHUNK
    prefetch_col = cdim <= 8
    n_attr = 6 + (cdim if prefetch_col else 0)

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
        s_idx_ref,
        s_attr_ref,
    ):
        block_id = mgpu_program_id(0)
        tile_global = block_id // jnp.int32(subs_per_tile)
        sub_id = block_id % jnp.int32(subs_per_tile)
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
            last_end = jnp.clip(pc_ref[jnp.int32(0)], jnp.int32(0), jnp.int32(n_isects))
        else:
            last_end = jnp.int32(n_isects)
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

        acc0 = tuple(mgpu_zeros(vec_n, jnp.float32) for _ in range(cdim))
        t0 = mgpu_full(vec_n, jnp.float32(1.0), jnp.float32)
        alive0 = in_img
        last0 = mgpu_full(vec_n, jnp.int32(-1), jnp.int32)

        fwd_fields: list[tuple[bool, object, int, int, float]] = [
            (False, m2d_ref, 2, 0, 0.0),
            (False, m2d_ref, 2, 1, 0.0),
            (False, con_ref, 3, 0, 0.0),
            (False, con_ref, 3, 1, 0.0),
            (False, con_ref, 3, 2, 0.0),
            (False, opa_ref, 1, 0, 0.0),
        ]
        if prefetch_col:
            for c in range(cdim):
                fwd_fields.append((False, col_ref, cdim, c, 0.0))

        def cond(carry):
            idx, _, _, alive, _ = carry
            return (idx < end) & mgpu_any_cta(alive)

        def body(carry):
            idx, acc, T, alive, last_local = carry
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
                acc_s, T_s, alive_s, last_s = st
                cur = idx + jnp.int32(k)
                g = mgpu_smem_load_scalar(s_idx_ref, k)
                g_ok = g >= jnp.int32(0)
                gs = jnp.maximum(g, jnp.int32(0))
                mx = mgpu_smem_load_scalar(s_attr_ref, k)
                my = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(chunk_sz) + jnp.int32(k))
                c0 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(2 * chunk_sz) + jnp.int32(k))
                c1 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(3 * chunk_sz) + jnp.int32(k))
                c2 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(4 * chunk_sz) + jnp.int32(k))
                op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(5 * chunk_sz) + jnp.int32(k))

                dx = mx - px_f
                dy = my - py_f
                sigma = jnp.float32(0.5) * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                alpha = jnp.minimum(
                    jnp.float32(MAX_ALPHA),
                    op * jnp.exp2(jnp.float32(_NEG_LOG2E) * jnp.maximum(sigma, jnp.float32(0.0))),
                )
                hit = (
                    alive_s
                    & g_ok
                    & (sigma >= jnp.float32(0.0))
                    & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                )
                next_T = T_s * (jnp.float32(1.0) - alpha)
                keep = next_T > jnp.float32(TRANSMITTANCE_THRESHOLD)
                contrib = hit & keep
                fac = jnp.where(contrib, alpha * T_s, jnp.float32(0.0))

                base_c = gs * jnp.int32(cdim)
                acc_n = tuple(
                    acc_s[c]
                    + fac
                    * (
                        mgpu_smem_load_scalar(
                            s_attr_ref, jnp.int32((6 + c) * chunk_sz) + jnp.int32(k)
                        )
                        if prefetch_col
                        else col_ref[base_c + jnp.int32(c)]
                    )
                    for c in range(cdim)
                )
                T_n = jnp.where(contrib, next_T, T_s)
                last_n = jnp.where(contrib, cur - start, last_s)
                alive_n = jnp.where(hit, keep, alive_s & g_ok)
                return (acc_n, T_n, alive_n, last_n)

            acc_n, T_n, alive_n, last_n = lax.fori_loop(
                0, chunk_sz, step_k, (acc, T, alive, last_local)
            )
            return (idx + jnp.int32(chunk_sz), acc_n, T_n, alive_n, last_n)

        if n_isects > 0:
            _, acc, T, _, last_local = lax.while_loop(cond, body, (start, acc0, t0, alive0, last0))
        else:
            acc, T, last_local = acc0, t0, last0

        for c in range(cdim):
            val = acc[c]
            if has_bg:
                val = val + T * bg_ref[img_id * jnp.int32(cdim) + jnp.int32(c)]
            mgpu_store(out_rgb_ref, pix_idx * jnp.int32(cdim) + jnp.int32(c), val, mask=in_img)
        mgpu_store(out_alpha_ref, pix_idx, jnp.float32(1.0) - T, mask=in_img)
        if save_bwd_state:
            mgpu_store(out_final_t_ref, pix_idx, T, mask=in_img)
            mgpu_store(out_last_local_ref, pix_idx, last_local, mask=in_img)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.int32),
        ),
        grid=(total_tiles * subs_per_tile,),  # CUDA caps the y and z axes at 65,535 blocks
        scratch_types=(
            plgpu.SMEM((chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
        ),
        compiler_params=None,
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
    packed_1d: Array | None = None,
    use_aos: bool = False,
    aos_stride: int = 12,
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
    has_alpha_grad: bool = True,
    deterministic: bool = False,
    gid_slot: int | None = None,
    split_state: tuple[Array, Array, Array, Array] | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
    zero_radii_1d: Array | None = None,
    mask_sh_grad: bool = False,
    zero_words: bool = False,
    tails_1d: Array | None = None,
    groups_1d: Array | None = None,
    as_rows: bool = False,
    brightest: Array | None = None,
) -> tuple[GaussianGradients, Array]:
    """Gradients of the Gaussians and of the background.

    ``tails_1d``, ``groups_1d`` and ``split_state`` are what the fused forward kernel saves for
    tiles of 16 pixels. With ``as_rows``, the first result has ``rows``, otherwise the other
    gradients. ``deterministic`` ones need the argument ``brightest`` of the fused backward kernel.
    """
    m_alloc = max(m_count, 1)
    bg_alloc = n_imgs * cdim if has_bg else 1
    abs_alloc = m_alloc * 2 if compute_absgrad else 1
    zero_sizes = [m_alloc * 2, m_alloc * 3, m_alloc * cdim, m_alloc]
    row_mults = [2, 3, cdim, -1]
    fused = tile_size == 16 and cdim <= 8
    if deterministic and not fused:
        raise NotImplementedError(
            "deterministic rasterization supports 16x16 tiles and at most 8 channels per call; "
            f"got tile_size={tile_size}, channels={cdim}"
        )

    if n_isects == 0 or m_count == 0 or fused:
        g_bg = jnp.zeros((1,), dtype=jnp.float32)
        if has_bg:
            weighted = final_t_1d.reshape(n_imgs, -1, 1) * v_rgb_1d.reshape(n_imgs, -1, cdim)
            sum_pixels = _fixed_order_sum if deterministic else jnp.sum
            g_bg = sum_pixels(weighted, axis=1).reshape(-1)
        if n_isects == 0 or m_count == 0:
            sizes = [*zero_sizes, abs_alloc]
            if as_rows:
                sizes = [m_alloc * gradient_row(cdim, compute_absgrad, deterministic)]
            zeros = [jnp.zeros((size,), dtype=jnp.float32) for size in sizes]
            return GaussianGradients(*zeros) if as_rows else GaussianGradients(None, *zeros), g_bg
        assert packed_1d is not None and tails_1d is not None and groups_1d is not None
        grads = _backward_3dgs_pallas_fused(
            packed_1d,
            off_1d,
            fid_1d,
            bg_1d,
            final_t_1d,
            last_local_1d,
            v_rgb_1d,
            v_alpha_1d,
            tails_1d,
            groups_1d,
            m_count=m_count,
            n_imgs=n_imgs,
            width=width,
            height=height,
            tw=tw,
            th=th,
            cdim=cdim,
            has_bg=has_bg,
            compute_absgrad=compute_absgrad,
            has_alpha_grad=has_alpha_grad,
            aos_stride=aos_stride,
            gid_slot=gid_slot,
            split_state=split_state,
            split_max_ckpts=split_max_ckpts,
            split_stride=split_stride,
            zero_radii_1d=zero_radii_1d,
            zero_words=zero_words,
            mask_sh_grad=mask_sh_grad,
            as_rows=as_rows,
            brightest=brightest if deterministic else None,
        )
        return grads, g_bg

    if has_bg:
        zero_sizes.append(bg_alloc)
        row_mults.append(0)
    if compute_absgrad:
        zero_sizes.append(abs_alloc)
        row_mults.append(2)
    zero_bufs = (
        mgpu_zero_buffers_warp32(
            zero_sizes, row_mults, zero_radii_1d, m_count, vis_words=zero_words
        )
        if zero_radii_1d is not None
        else mgpu_zero_buffers(zero_sizes)
    )
    if tile_size == 8 and cdim <= 8:
        packed_arg = jnp.zeros((1,), dtype=jnp.float32) if packed_1d is None else packed_1d
        found = _backward_3dgs_pallas_t8(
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
            compute_absgrad=compute_absgrad,
            has_alpha_grad=has_alpha_grad,
            use_aos=use_aos,
            aos_stride=aos_stride,
            gid_slot=gid_slot,
        )
        return GaussianGradients(None, *found[:4], found[5]), found[4]

    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_h = 16 if cdim <= 4 else 8
    target_w = 16
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, target_h, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, align_to(n_pix, 128))
    chunk_sz = _BWD_CHUNK
    prefetch_col = cdim <= 8
    batch_col = cdim <= 8
    n_attr = 6 + (cdim if prefetch_col else 0)
    n_grad = 6 + (cdim if batch_col else 0) + (2 if compute_absgrad else 0)
    n_ro = 12
    n_grad_bufs = len(zero_sizes)

    def kernel(*k_args):
        (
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
        ) = k_args[:n_ro]
        out_refs = k_args[n_ro + n_grad_bufs : n_ro + 2 * n_grad_bufs]
        s_idx_ref, s_attr_ref, s_grad_ref = k_args[n_ro + 2 * n_grad_bufs :]
        g_m2d_ref, g_con_ref, g_col_ref, g_opa_ref = out_refs[:4]
        cur_o = 4
        g_bg_ref = out_refs[cur_o] if has_bg else None
        if has_bg:
            cur_o += 1
        g_abs_ref = out_refs[cur_o] if compute_absgrad else None
        block_id = mgpu_program_id(0)
        tile_global = block_id // jnp.int32(subs_per_tile)
        sub_id = block_id % jnp.int32(subs_per_tile)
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
        z1d = mgpu_zeros(vec_n, jnp.float32)
        v_a = (
            mgpu_load(va_ref, pix_idx, mask=in_img, other=jnp.float32(0.0))
            if has_alpha_grad
            else z1d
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
        if has_alpha_grad:
            tf_vabg = T_final * (v_a - bg_dot) if has_bg else T_final * v_a
        else:
            tf_vabg = jnp.float32(-1.0) * T_final * bg_dot if has_bg else z1d

        bwd_fields: list[tuple[bool, object, int, int, float]] = [
            (False, m2d_ref, 2, 0, 0.0),
            (False, m2d_ref, 2, 1, 0.0),
            (False, con_ref, 3, 0, 0.0),
            (False, con_ref, 3, 1, 0.0),
            (False, con_ref, 3, 2, 0.0),
            (False, opa_ref, 1, 0, 0.0),
        ]
        if prefetch_col:
            for c in range(cdim):
                bwd_fields.append((False, col_ref, cdim, c, 0.0))

        flush_specs: list[tuple[int, bool, object, int, int]] = [
            (0, False, g_m2d_ref, 2, 0),
            (1, False, g_m2d_ref, 2, 1),
            (2, False, g_con_ref, 3, 0),
            (3, False, g_con_ref, 3, 1),
            (4, False, g_con_ref, 3, 2),
            (5, False, g_opa_ref, 1, 0),
        ]
        if batch_col:
            for c in range(cdim):
                flush_specs.append((6 + c, False, g_col_ref, cdim, c))
        if compute_absgrad:
            abs_base = 6 + (cdim if batch_col else 0)
            flush_specs.append((abs_base, False, g_abs_ref, 2, 0))
            flush_specs.append((abs_base + 1, False, g_abs_ref, 2, 1))

        if n_isects > 0:
            block_max_last = jnp.max(my_last)
            buf0 = tuple(z1d for _ in range(cdim))
            last_isect = max(n_isects - 1, 0)

            def cond(carry):
                base_step, _, _ = carry
                return base_step >= jnp.int32(0)

            def body(carry):
                base_step, T, buf = carry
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
                    T_s, buf_s, any_c = st
                    step = base_step - jnp.int32(k)
                    g = mgpu_smem_load_scalar(s_idx_ref, k)
                    gs = jnp.maximum(g, jnp.int32(0))
                    mx = mgpu_smem_load_scalar(s_attr_ref, k)
                    my = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(chunk_sz) + jnp.int32(k))
                    c0 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(2 * chunk_sz) + jnp.int32(k))
                    c1 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(3 * chunk_sz) + jnp.int32(k))
                    c2 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(4 * chunk_sz) + jnp.int32(k))
                    op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(5 * chunk_sz) + jnp.int32(k))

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
                    any_hit = mgpu_any_cta(hit)

                    def _do_hit(_):
                        ra = jnp.float32(1.0) / jnp.maximum(
                            jnp.float32(MIN_ONE_MINUS_ALPHA), jnp.float32(1.0) - alpha
                        )
                        T_prev = jnp.where(hit, T_s * ra, T_s)
                        fac = jnp.where(hit, alpha * T_prev, jnp.float32(0.0))
                        va_term = tf_vabg * ra
                        base_c = gs * jnp.int32(cdim)
                        buf_list = []
                        col_grad_vecs = []
                        for c in range(cdim):
                            col_c = (
                                mgpu_smem_load_scalar(
                                    s_attr_ref, jnp.int32((6 + c) * chunk_sz) + jnp.int32(k)
                                )
                                if prefetch_col
                                else col_ref[base_c + jnp.int32(c)]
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
                            va_term = va_term + (col_c * T_prev - buf_s[c] * ra) * vr[c]
                            buf_list.append(buf_s[c] + col_c * fac)

                        unclamped = hit & (raw_alpha <= jnp.float32(MAX_ALPHA))
                        va_m = jnp.where(unclamped, va_term, jnp.float32(0.0))
                        v_sigma = jnp.float32(-1.0) * raw_alpha * va_m
                        vx = v_sigma * dx
                        vy = v_sigma * dy
                        gmx_pix = c0 * vx + c1 * vy
                        gmy_pix = c1 * vx + c2 * vy
                        pack_vecs = [
                            gmx_pix,
                            gmy_pix,
                            jnp.float32(0.5) * vx * dx,
                            vx * dy,
                            jnp.float32(0.5) * vy * dy,
                            vis * va_m,
                            *col_grad_vecs,
                        ]
                        if compute_absgrad:
                            pack_vecs.extend((jnp.abs(gmx_pix), jnp.abs(gmy_pix)))
                        mgpu_warp_reduce_store_pack(
                            s_grad_ref, k, chunk_sz, pack_vecs, active_mask=hit
                        )

                        return (T_prev, tuple(buf_list), any_c | any_hit)

                    return lax.cond(any_hit, _do_hit, lambda _: st, None)

                T_n, buf_n, chunk_any = lax.fori_loop(
                    0, chunk_sz, inner, (T, buf, jnp.bool_(False))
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
                return (base_step - jnp.int32(chunk_sz), T_n, buf_n)

            lax.while_loop(cond, body, (block_max_last, T_final, buf0))

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in zero_sizes),
        grid=(total_tiles * subs_per_tile,),  # CUDA caps the y and z axes at 65,535 blocks
        input_output_aliases={n_ro + i: i for i in range(n_grad_bufs)},
        scratch_types=(
            plgpu.SMEM((chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
            plgpu.SMEM((4 * n_grad * chunk_sz,), jnp.float32),
        ),
        compiler_params=None,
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
        *zero_bufs,
    )
    gm, gc, gcol, gop = res[:4]
    cur_r = 4
    gbg = res[cur_r] if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    if has_bg:
        cur_r += 1
    gabs = res[cur_r] if compute_absgrad else jnp.zeros((1,), dtype=jnp.float32)
    return GaussianGradients(None, gm, gc, gcol, gop, gabs), gbg
