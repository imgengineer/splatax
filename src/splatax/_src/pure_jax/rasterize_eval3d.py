# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pure-JAX 3DGUT world-space ray-Gaussian (Eval3D) rasterizer with exact custom_vjp."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import Array

from ..cameras import Cameras, create_camera_model, viewmat_to_pose7
from ..constants import ALPHA_THRESHOLD, MAX_ALPHA, MIN_ONE_MINUS_ALPHA, TRANSMITTANCE_THRESHOLD
from ..numerics import (
    _mask_nonfinite_rows,
    _normalize_backgrounds,
    _normalize_tile_masks,
    _quat_to_rotmat,
    _safe_normalize,
)
from ..vma import vary_like, vary_outputs, vma_bwd, vma_fwd
from .rasterize import _composite_weights


def _eval3d_rays(cameras: Cameras) -> tuple[Array, Array, Array]:
    """Return per-pixel world rays (ray_o [I,H,W,3], ray_d [I,H,W,3], valid [I,H,W])."""
    viewmats, image_width, image_height = cameras.viewmats, cameras.width, cameras.height
    dtype = viewmats.dtype
    batch_c = viewmats.shape[:-2]
    n_imgs = int(math.prod(batch_c)) if batch_c else 1
    if cameras.rays is not None:
        r = jnp.broadcast_to(
            jnp.asarray(cameras.rays, dtype=dtype), (*batch_c, image_height, image_width, 6)
        ).reshape(n_imgs, image_height, image_width, 6)
        ray_o = r[..., :3]
        ray_d = _safe_normalize(r[..., 3:6])
        return ray_o, ray_d, jnp.ones((n_imgs, image_height, image_width), dtype=jnp.bool_)

    ys = jnp.arange(image_height, dtype=dtype)
    xs = jnp.arange(image_width, dtype=dtype)
    row_g, col_g = jnp.meshgrid(ys, xs, indexing="ij")  # [H, W]
    row_g = jnp.broadcast_to(row_g, (n_imgs, image_height, image_width))
    col_g = jnp.broadcast_to(col_g, (n_imgs, image_height, image_width))

    Ks_flat = cameras.Ks.reshape(n_imgs, 1, 1, 3, 3)
    pose0 = viewmat_to_pose7(viewmats.reshape(n_imgs, 4, 4))[:, None, None, :]
    pose1 = (
        None
        if cameras.viewmats_end is None
        else viewmat_to_pose7(cameras.viewmats_end.astype(dtype).reshape(n_imgs, 4, 4))[
            :, None, None, :
        ]
    )

    def per_pixel(coeffs: Array | None) -> Array | None:
        return None if coeffs is None else coeffs.astype(dtype).reshape(n_imgs, 1, 1, -1)

    cam = create_camera_model(
        cameras.replace(
            Ks=Ks_flat,
            radial_coeffs=per_pixel(cameras.radial_coeffs),
            tangential_coeffs=per_pixel(cameras.tangential_coeffs),
            thin_prism_coeffs=per_pixel(cameras.thin_prism_coeffs),
        )
    )
    return cam.element_to_world_ray_shutter_pose(col_g, row_g, pose0, pose1)


def _eval3d_splat_response(
    mean: Array,  # [..., 3]
    quat: Array,  # [..., 4]
    scale: Array,  # [..., 3]
    opa: Array,  # [...]
    ray_o: Array,  # [..., 3]
    ray_d: Array,  # [..., 3]
):
    """Canonical-space closest-approach ray-Gaussian response (alpha, hit_dist, normal, valid)."""
    rot = _quat_to_rotmat(quat)  # [..., 3, 3]
    inv_s = 1.0 / jnp.maximum(scale, 1e-8)
    # M_iscl_rot = S^{-1} R^T  =>  M @ v = (R^T @ v) / s
    delta = ray_o - mean
    p = jax.lax.Precision.HIGHEST
    gro = jnp.einsum("...ji,...j->...i", rot, delta, precision=p) * inv_s
    grd_raw = jnp.einsum("...ji,...j->...i", rot, ray_d, precision=p) * inv_s
    grd = _safe_normalize(grd_raw)

    t_hit = -jnp.sum(grd * gro, axis=-1)
    cross_g = jnp.cross(grd, gro, axis=-1)
    d2 = jnp.sum(cross_g * cross_g, axis=-1)
    raw_alpha = opa * jnp.exp(-0.5 * d2)
    alpha = jnp.minimum(MAX_ALPHA, raw_alpha)
    valid = (t_hit >= 0.0) & (alpha >= ALPHA_THRESHOLD)

    hit_vec = scale * (grd * t_hit[..., None])
    hit_dist = jnp.sqrt(jnp.maximum(jnp.sum(hit_vec * hit_vec, axis=-1), 1e-24))

    # World-space canonical normal = 3rd column of R(q), flipped to face incoming ray
    n = rot[..., :, 2]
    n = jnp.where(jnp.sum(n * ray_d, axis=-1, keepdims=True) > 0.0, -n, n)
    n = _safe_normalize(n)
    return alpha, hit_dist, n, valid


def _pixel_tiles(cameras: Cameras, tile_size: int, columns: int) -> Array:
    """``int32`` index ``[H, W]`` of the tile of each pixel."""
    if cameras.lidar is None:
        rows = jnp.arange(cameras.height, dtype=jnp.int32) // tile_size
        return rows[:, None] * columns + jnp.arange(cameras.width, dtype=jnp.int32) // tile_size
    tiling = cameras.lidar.tiling
    elements = tiling.tiles_to_elements_map
    tile_of_element = jnp.repeat(
        jnp.arange(tiling.n_bins_elevation * tiling.n_bins_azimuth, dtype=jnp.int32),
        tiling.tiles_pack_info[:, 1],
        total_repeat_length=elements.shape[0],
    )
    tiles = jnp.zeros((cameras.height, cameras.width), dtype=jnp.int32)
    return tiles.at[elements[:, 1], elements[:, 0]].set(tile_of_element)


def _rasterize_to_pixels_eval3d_extra(
    means: Array,  # [..., N, 3]
    quats: Array,  # [..., N, 4]
    scales: Array,  # [..., N, 3]
    colors: Array,  # [..., C, N, D]
    opacities: Array,  # [..., C, N]
    cameras: Cameras,  # viewmats [..., C, 4, 4], Ks [..., C, 3, 3]
    tile_size: int,
    isect_offsets: Array,  # [..., C, TH, TW] int64
    flatten_ids: Array,  # [n_isects] int32
    backgrounds: Array | None = None,
    masks: Array | None = None,
    *,
    return_sample_counts: bool = False,
    use_hit_distance: bool = False,
    return_normals: bool = False,
    return_last_ids: bool = True,
) -> tuple[Array, Array, Array | None, Array | None, Array | None]:
    """Differentiable Eval3D world-space ray-Gaussian rasterizer."""
    image_width, image_height = cameras.width, cameras.height
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = means.shape[-2]
    C = cameras.num_cameras
    n_imgs = B * C
    TH, TW = isect_offsets.shape[-2], isect_offsets.shape[-1]
    D = colors.shape[-1]
    dtype = jnp.result_type(colors.dtype, means.dtype, quats.dtype, scales.dtype, opacities.dtype)
    n_isects = flatten_ids.shape[0]
    out_shape = (*batch_shape, C, image_height, image_width)
    has_bg = backgrounds is not None
    bg_arg = (
        jnp.zeros((n_imgs, D), dtype=dtype)
        if not has_bg
        else _normalize_backgrounds(backgrounds, (*batch_shape, C), n_imgs, D, dtype).reshape(
            n_imgs, D
        )
    )
    if N == 0 or n_isects == 0:
        # Even a zero-trip while_loop traces the gather from the empty geometry arrays.
        # Broadcasting directly also preserves the background gradient.
        return (
            jnp.broadcast_to(bg_arg.reshape(*batch_shape, C, 1, 1, D), (*out_shape, D)),
            jnp.zeros((*out_shape, 1), dtype=dtype),
            jnp.full(out_shape, -1, dtype=jnp.int32) if return_last_ids else None,
            jnp.zeros(out_shape, dtype=jnp.int32) if return_sample_counts else None,
            jnp.zeros((*out_shape, 3), dtype=dtype) if return_normals else None,
        )

    ray_o, ray_d, ray_valid = _eval3d_rays(cameras)

    # A Gaussian that is not finite is in no tile, but the padding reads Gaussian 0.
    finite, means_bn, quats_bn, scales_bn = _mask_nonfinite_rows(
        means.astype(dtype).reshape(B, N, 3),
        quats.astype(dtype).reshape(B, N, 4),
        scales.astype(dtype).reshape(B, N, 3),
    )
    colors_in = colors.astype(dtype).reshape(n_imgs * N, D)
    opacities_in = opacities.astype(dtype).reshape(n_imgs, N)
    opacities_in = jnp.where(jnp.repeat(finite, C, axis=0), opacities_in, 0.0).reshape(-1)
    offsets_3d = isect_offsets.reshape(n_imgs, TH, TW)
    masks_3d = (
        None
        if masks is None
        else _normalize_tile_masks(masks, (*batch_shape, C), n_imgs, TH, TW, jnp.bool_).reshape(
            n_imgs, TH, TW
        )
    )

    has_mask = masks_3d is not None
    masks_arg = jnp.zeros((1,), dtype=jnp.bool_) if not has_mask else masks_3d
    pixel_tiles = _pixel_tiles(cameras, tile_size, TW)

    def _run_fwd(
        m_bn, q_bn, s_bn, col_in, opa_in, bg, off_a, fid_a, ro_a, rd_a, rv_a, msk_a, tile_a
    ):
        # Flatten geometry per (I, N) via batch index lookup b = img_id // C
        offsets_flat = off_a.reshape(n_imgs * TH * TW)
        ends_flat = jnp.concatenate([offsets_flat[1:], jnp.array([n_isects], dtype=jnp.int32)])
        safe_col = jnp.concatenate([col_in, jnp.zeros((1, D), dtype=dtype)], axis=0)
        safe_opa = jnp.concatenate([opa_in, jnp.zeros((1,), dtype=dtype)], axis=0)
        safe_fids = jnp.concatenate([fid_a, jnp.array([n_imgs * N], dtype=jnp.int32)])

        def render_pixel(img_id, py, px):
            local_tile = tile_a[py, px]
            ty = local_tile // TW
            tx = local_tile % TW
            tile_idx = img_id * (TH * TW) + local_tile
            enabled = (True if not has_mask else msk_a[img_id, ty, tx]) & rv_a[img_id, py, px]
            start = offsets_flat[tile_idx]
            end = jnp.where(enabled, ends_flat[tile_idx], start)
            ro = ro_a[img_id, py, px]
            rd = rd_a[img_id, py, px]
            b_idx = img_id // C

            def cond_fn(c):
                return (c[0] < end) & (c[2] > TRANSMITTANCE_THRESHOLD)

            def body_fn(c):
                idx, pix_out, T, norm_out, last_local, cnt = c
                raw_g = safe_fids[idx]
                is_pad = raw_g < 0
                flat_g = jnp.where(is_pad, n_imgs * N, raw_g)
                g_local = jnp.minimum(flat_g % N, N - 1)
                alpha, hit_dist, n_vec, valid_s = _eval3d_splat_response(
                    m_bn[b_idx, g_local],
                    q_bn[b_idx, g_local],
                    s_bn[b_idx, g_local],
                    safe_opa[flat_g],
                    ro,
                    rd,
                )
                valid = (~is_pad) & valid_s
                next_T = T * (1.0 - alpha)
                stop = is_pad | (valid & (next_T <= TRANSMITTANCE_THRESHOLD))
                take = valid & (~stop)
                fac = jnp.where(take, alpha * T, 0.0)
                c_val = safe_col[flat_g]
                if use_hit_distance:
                    c_val = c_val.at[D - 1].set(hit_dist)
                pix_out = pix_out + fac * c_val
                norm_out = norm_out + (fac * n_vec if return_normals else 0.0)
                out_T = jnp.where(take, next_T, T)
                out_last = jnp.where(take, (idx - start).astype(jnp.int32), last_local)
                out_cnt = jnp.where(take, cnt + 1, cnt)
                return jnp.where(stop, end, idx + 1), pix_out, out_T, norm_out, out_last, out_cnt

            init = (
                start,
                jnp.zeros((D,), dtype=dtype),
                jnp.asarray(1.0, dtype=dtype),
                jnp.zeros((3,), dtype=dtype),
                jnp.asarray(-1, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
            )
            init = vary_like(
                init, start, end, ro, rd, m_bn, q_bn, s_bn, safe_col, safe_opa, safe_fids
            )
            _, pix_out, final_T, norm_out, last_local, cnt = jax.lax.while_loop(
                cond_fn, body_fn, init
            )
            if has_bg:
                pix_out = pix_out + final_T * bg[img_id]
            return pix_out, 1.0 - final_T, norm_out, final_T, last_local, cnt

        img_ids = jnp.arange(n_imgs, dtype=jnp.int32)
        ys = jnp.arange(image_height, dtype=jnp.int32)
        xs = jnp.arange(image_width, dtype=jnp.int32)
        return jax.vmap(
            jax.vmap(jax.vmap(render_pixel, in_axes=(None, None, 0)), in_axes=(None, 0, None)),
            in_axes=(0, None, None),
        )(img_ids, ys, xs)

    @jax.custom_vjp
    @vary_outputs
    def _eval3d_diff(*args):
        rgb, alpha, norm, _, last_local, cnt = _run_fwd(*args)
        return rgb, alpha[..., None], norm, last_local, cnt

    def _fwd(*args):
        rgb, alpha, norm, final_T, last_local, cnt = _run_fwd(*args)
        return (rgb, alpha[..., None], norm, last_local, cnt), (*args, final_T, last_local)

    def _bwd(res, cotangents):
        (
            m_bn,
            q_bn,
            s_bn,
            col_in,
            opa_in,
            bg,
            off_a,
            fid_a,
            ro_a,
            rd_a,
            rv_a,
            msk_a,
            tile_a,
            final_T,
            last_local,
        ) = res
        v_rgb, v_alpha, v_rnor, _, _ = cotangents
        safe_col = jnp.concatenate([col_in, jnp.zeros((1, D), dtype=dtype)], axis=0)
        safe_opa = jnp.concatenate([opa_in, jnp.zeros((1,), dtype=dtype)], axis=0)
        safe_fids = jnp.concatenate([fid_a, jnp.array([n_imgs * N], dtype=jnp.int32)])

        ty_grid = tile_a // TW
        tx_grid = tile_a % TW
        pix_starts = off_a[:, ty_grid, tx_grid]
        pix_enabled = rv_a if not has_mask else (msk_a[:, ty_grid, tx_grid] & rv_a)
        pix_last_abs = jnp.where(
            pix_enabled & (last_local >= 0), pix_starts + last_local.astype(jnp.int32), -1
        )
        rem = jnp.where(pix_last_abs >= pix_starts, pix_last_abs - pix_starts + 1, 0)
        max_steps = jnp.max(rem)

        v_a_2d = v_alpha[..., 0]
        if has_bg:
            v_bg = jnp.sum(final_T[..., None] * v_rgb, axis=(1, 2))
            bg_dot = jnp.sum(bg[:, None, None, :] * v_rgb, axis=-1)
        else:
            v_bg = jnp.zeros_like(bg)
            bg_dot = jnp.zeros((n_imgs, image_height, image_width), dtype=dtype)

        img_b_ids = (jnp.arange(n_imgs, dtype=jnp.int32) // C)[:, None, None]  # [I, 1, 1]

        def _splat_outputs(m_g, q_g, s_g, opa_g, ro, rd):
            a, hd, n_v, _ = _eval3d_splat_response(m_g, q_g, s_g, opa_g, ro, rd)
            return a, hd, n_v

        init = (
            jnp.asarray(0, dtype=jnp.int32),
            final_T,
            jnp.zeros((n_imgs, image_height, image_width, D), dtype=dtype),
            jnp.zeros((n_imgs, image_height, image_width, 3), dtype=dtype),
            jnp.zeros((B * N + 1, 3), dtype=dtype),
            jnp.zeros((B * N + 1, 4), dtype=dtype),
            jnp.zeros((B * N + 1, 3), dtype=dtype),
            jnp.zeros((n_imgs * N + 1, D), dtype=dtype),
            jnp.zeros((n_imgs * N + 1,), dtype=dtype),
            jnp.zeros_like(ro_a),
            jnp.zeros_like(rd_a),
        )
        init = vary_like(init, *res, *cotangents, ty_grid, tx_grid)

        def cond(c):
            return c[0] < max_steps

        def body(c):
            step, T, buf_c, buf_n, vm, vq, vs, vcol, vop, vro, vrd = c
            idx = pix_last_abs - step
            in_r = (pix_last_abs >= pix_starts) & (idx >= pix_starts)
            raw_g = safe_fids[jnp.where(in_r, idx, n_isects)]
            is_pad = raw_g < 0
            flat_g = jnp.where(is_pad, n_imgs * N, raw_g)
            g_local = jnp.minimum(flat_g % N, N - 1)
            m_g = m_bn[img_b_ids, g_local]
            q_g = q_bn[img_b_ids, g_local]
            s_g = s_bn[img_b_ids, g_local]
            opa_g = safe_opa[flat_g]

            alpha, hit_dist, n_vec, valid_s = _eval3d_splat_response(
                m_g, q_g, s_g, opa_g, ro_a, rd_a
            )
            valid = in_r & (~is_pad) & valid_s
            ra = 1.0 / jnp.maximum(MIN_ONE_MINUS_ALPHA, 1.0 - alpha)
            T_b = jnp.where(valid, T * ra, T)
            fac = jnp.where(valid, alpha * T_b, 0.0)

            col_g = safe_col[flat_g]
            if use_hit_distance:
                col_eff = col_g.at[..., D - 1].set(hit_dist)
            else:
                col_eff = col_g

            va_term = jnp.sum(
                (col_eff * T_b[..., None] - buf_c * ra[..., None]) * v_rgb, axis=-1
            ) + final_T * ra * (v_a_2d - bg_dot)
            if return_normals:
                va_term = va_term + jnp.sum(
                    (n_vec * T_b[..., None] - buf_n * ra[..., None]) * v_rnor, axis=-1
                )
            va_term = jnp.where(valid, va_term, 0.0)
            v_hd = jnp.where(valid & use_hit_distance, fac * v_rgb[..., D - 1], 0.0)
            v_nvec = jnp.where(valid[..., None] & return_normals, fac[..., None] * v_rnor, 0.0)

            _, vjp_fn = jax.vjp(_splat_outputs, m_g, q_g, s_g, opa_g, ro_a, rd_a)
            gm_g, gq_g, gs_g, gopa_g, gro_g, grd_g = vjp_fn((va_term, v_hd, v_nvec))

            g_col = fac[..., None] * v_rgb
            if use_hit_distance:
                g_col = g_col.at[..., D - 1].set(0.0)

            bn_slot = jnp.where(valid, img_b_ids * N + g_local, B * N).reshape(-1)
            in_slot = jnp.where(valid, flat_g, n_imgs * N).reshape(-1)
            vm = vm.at[bn_slot].add(gm_g.reshape(-1, 3))
            vq = vq.at[bn_slot].add(gq_g.reshape(-1, 4))
            vs = vs.at[bn_slot].add(gs_g.reshape(-1, 3))
            vcol = vcol.at[in_slot].add(g_col.reshape(-1, D))
            vop = vop.at[in_slot].add(gopa_g.reshape(-1))
            vro = vro + gro_g
            vrd = vrd + grd_g

            return (
                step + 1,
                T_b,
                buf_c + col_eff * fac[..., None],
                buf_n + (n_vec * fac[..., None] if return_normals else 0.0),
                vm,
                vq,
                vs,
                vcol,
                vop,
                vro,
                vrd,
            )

        _, _, _, _, vm, vq, vs, vcol, vop, vro, vrd = jax.lax.while_loop(cond, body, init)
        return (
            vm[: B * N].reshape(B, N, 3),
            vq[: B * N].reshape(B, N, 4),
            vs[: B * N].reshape(B, N, 3),
            vcol[: n_imgs * N],
            vop[: n_imgs * N],
            v_bg,
            None,
            None,
            vro,
            vrd,
            None,
            None,
            None,
        )

    _eval3d_diff.defvjp(vma_fwd(_fwd), vma_bwd(_bwd))
    rgb, alpha, norm, last_local, cnt = _eval3d_diff(
        means_bn,
        quats_bn,
        scales_bn,
        colors_in,
        opacities_in,
        bg_arg,
        offsets_3d,
        flatten_ids,
        ray_o,
        ray_d,
        ray_valid,
        masks_arg,
        pixel_tiles,
    )
    return (
        rgb.reshape(*out_shape, D),
        alpha.reshape(*out_shape, 1),
        last_local.reshape(*out_shape) if return_last_ids else None,
        cnt.reshape(*out_shape) if return_sample_counts else None,
        norm.reshape(*out_shape, 3) if return_normals else None,
    )


def accumulate_eval3d(
    means: Array,
    quats: Array,
    scales: Array,
    opacities: Array,
    colors: Array,
    rays: Array,
    gaussian_ids: Array,
    pixel_ids: Array,
    image_ids: Array,
    image_width: int,
    image_height: int,
) -> tuple[Array, Array]:
    """Differentiable Eval3D accumulation over explicit (gaussian, pixel, image) lists."""
    out_shape = (*colors.shape[:-2], image_height, image_width)
    n_imgs = math.prod(colors.shape[:-2])
    D = colors.shape[-1]
    dtype = colors.dtype
    N = means.shape[-2]
    m_flat = means.reshape(-1, 3)
    q_flat = quats.reshape(-1, 4)
    s_flat = scales.reshape(-1, 3)
    opa_flat = opacities.reshape(-1)
    col_flat = colors.reshape(-1, D)
    rays_flat = rays.reshape(n_imgs, image_height * image_width, 6)

    if gaussian_ids.shape[0] == 0:
        return (
            jnp.zeros((*out_shape, D), dtype=dtype),
            jnp.zeros((*out_shape, 1), dtype=dtype),
        )

    # The images of one scene share its Gaussians.
    scene_ids = image_ids // (n_imgs // math.prod(means.shape[:-2]))
    g_local = scene_ids * N + gaussian_ids % N
    ro = rays_flat[image_ids, pixel_ids, :3]
    rd = _safe_normalize(rays_flat[image_ids, pixel_ids, 3:6])
    alphas, _, _, valid = _eval3d_splat_response(
        m_flat[g_local], q_flat[g_local], s_flat[g_local], opa_flat[gaussian_ids], ro, rd
    )
    alphas = jnp.where(valid, alphas, 0.0)

    flat_pix = image_ids * (image_height * image_width) + pixel_ids
    order = jnp.argsort(flat_pix, stable=True)
    spix = flat_pix[order]
    sg = gaussian_ids[order]
    weights = _composite_weights(alphas[order], spix)

    total_pix = math.prod(out_shape)
    out_rgb = jnp.zeros((total_pix, D), dtype=dtype).at[spix].add(weights[:, None] * col_flat[sg])
    out_alpha = jnp.zeros((total_pix,), dtype=dtype).at[spix].add(weights)
    return (
        out_rgb.reshape(*out_shape, D),
        out_alpha.reshape(*out_shape, 1),
    )
