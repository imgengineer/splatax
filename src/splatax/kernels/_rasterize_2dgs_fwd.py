# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL 2DGS forward rasterization, culling, and AoS-pack kernels."""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.memory import SmemAllocator

from .._constants import (
    ALPHA_THRESHOLD,
    FILTER_INV_SQUARE_2DGS,
    MAX_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from ._common import (
    _NEG_LOG2E,
    _cp_async_16,
    _i32_as_f32,
    _ld_shared_v4_f32,
    _st_global_v4_f32,
    _st_shared_v4_f32,
    _syncthreads_or,
)

# Split-K backward for 2DGS: interior checkpoint every 256 pairs of a tile.
_BWD_SPLIT_STRIDE_2DGS = 256


@cute.kernel
def _zero_i32_one_kernel(buf: cute.Tensor):
    buf[0] = cutlass.Int32(0)


# Slack keeping `_2dgs_reaches_rect` conservative against float32 rounding (as in the Pallas
# backend): relative slack on the range of each cofactor plane, and relative and absolute slack on
# the squared-radius threshold.
_CULL2D_Z_REL = 1.0e-5


_CULL2D_S2_REL = 1.0e-4


_CULL2D_S2_ABS = 2.0e-3


@cute.jit
def _clamp0(v):
    """``max(v, 0)`` that maps NaN to 0, which is always a valid lower bound."""
    return cutlass.select_(v > cute.Float32(0.0), v, cute.Float32(0.0))


@cute.jit
def _2dgs_plane_bound(k0, k1, k2, dx_c, dy_c, hx: cutlass.Constexpr, hy: cutlass.Constexpr):
    """Return ``(z_c, |z_c|, half_range_with_slack, size, hx*k1)`` for ``k0 + dx*k1 - dy*k2``."""
    a1 = cute.abs(k1)
    a2 = cute.abs(k2)
    z_c = k0 + dx_c * k1 - dy_c * k2
    r = a1 * cute.Float32(hx) + a2 * cute.Float32(hy)
    size = a1 * cute.abs(dx_c) + a2 * cute.abs(dy_c) + cute.abs(k0) + r
    return z_c, cute.abs(z_c), r + cute.Float32(_CULL2D_Z_REL) * size, size, k1 * cute.Float32(hx)


@cute.jit
def _2dgs_edge_misses(px_e, py_e, pp, qx_e, qy_e, qq, thr2):
    """Conservative edge distance test against squared radius ``thr2`` in (u, v) space."""
    dx_e = qx_e - px_e
    dy_e = qy_e - py_e
    pd = px_e * dx_e + py_e * dy_e
    qd = qx_e * dx_e + qy_e * dy_e
    dd = dx_e * dx_e + dy_e * dy_e
    cross = px_e * dy_e - py_e * dx_e
    cmag = cute.abs(px_e) * cute.abs(dy_e) + cute.abs(py_e) * cute.abs(dx_e)
    c_lo = _clamp0(cute.abs(cross) - cute.Float32(4.0e-6) * cmag)
    miss_mid = c_lo * c_lo > thr2 * dd
    return cutlass.select_(
        pd >= cute.Float32(0.0),
        pp > thr2,
        cutlass.select_(qd <= cute.Float32(0.0), qq > thr2, miss_mid),
    )


@cute.jit
def _2dgs_reaches_rect_vals(
    c00,
    c01,
    c02,
    c10,
    c11,
    c12,
    c20,
    c21,
    c22,
    mx,
    my,
    op,
    cx,
    cy,
    hx: cutlass.Constexpr,
    hy: cutlass.Constexpr,
):
    """False only if the surfel cannot reach ``ALPHA_THRESHOLD`` inside ``(cx +- hx, cy +- hy)``.

    Combines the affine box test with 4-edge projective quad refinement (exact port of
    ``_mlir_2dgs_reaches_rect``). NaN or infinite inputs never cull.
    """
    dx_c = mx - cx
    dy_c = my - cy
    zxc, zx_a, rx, sx_sz, hxx = _2dgs_plane_bound(c00, c10, c20, dx_c, dy_c, hx, hy)
    zyc, zy_a, ry, sy_sz, hyx = _2dgs_plane_bound(c01, c11, c21, dx_c, dy_c, hx, hy)
    zzc, zz_a, rz, sz_sz, hzx = _2dgs_plane_bound(c02, c12, c22, dx_c, dy_c, hx, hy)
    lb_x = _clamp0(zx_a - rx)
    lb_y = _clamp0(zy_a - ry)
    ub_z = zz_a + rz
    s2_hi = cute.Float32(2.0 * math.log(2.0)) * cute.log2(
        op * cute.Float32(1.0 / ALPHA_THRESHOLD)
    ) * cute.Float32(1.0 + _CULL2D_S2_REL) + cute.Float32(_CULL2D_S2_ABS)
    miss_3d = lb_x * lb_x + lb_y * lb_y > s2_hi * (ub_z * ub_z)
    adx = cute.abs(dx_c)
    ady = cute.abs(dy_c)
    ddx = _clamp0(adx - (cute.Float32(_CULL2D_Z_REL) * (adx + cute.Float32(hx)) + cute.Float32(hx)))
    ddy = _clamp0(ady - (cute.Float32(_CULL2D_Z_REL) * (ady + cute.Float32(hy)) + cute.Float32(hy)))
    miss_2d = cute.Float32(FILTER_INV_SQUARE_2DGS) * (ddx * ddx + ddy * ddy) > s2_hi
    hit = not (miss_3d and miss_2d)

    lb_z = zz_a - rz
    z_floor = cute.Float32(0.01) * ub_z
    z_req = cutlass.select_(z_floor > cute.Float32(1e-12), z_floor, cute.Float32(1e-12))
    sxy_sz = sx_sz + sy_sz
    can_ref = (
        hit
        and miss_2d
        and (lb_x > cute.Float32(0.0) or lb_y > cute.Float32(0.0))
        and (lb_z > z_req)
        and (sxy_sz < cute.Float32(1e12) * lb_z)
    )
    if can_ref:
        hxy = c20 * cute.Float32(hy)
        hyy = c21 * cute.Float32(hy)
        hzy = c22 * cute.Float32(hy)
        inv_lb_z = cute.arch.rcp_approx(lb_z)
        r_hi = cute.sqrt(_clamp0(s2_hi))
        e_z = cute.Float32(_CULL2D_Z_REL) * (sz_sz * inv_lb_z)
        e_xy = cute.Float32(3.0 * _CULL2D_Z_REL) * (sxy_sz * inv_lb_z)
        r_tot = r_hi * (cute.Float32(6.0) * e_z + cute.Float32(1.0 + 1e-4)) + e_xy
        thr2 = r_tot * r_tot

        # Four corners in (u, v) = (z0/z2, z1/z2); +hy subtracts hy * k2.
        iz00 = cute.arch.rcp_approx((zzc - hzx) + hzy)
        u00 = ((zxc - hxx) + hxy) * iz00
        v00 = ((zyc - hyx) + hyy) * iz00
        p00 = u00 * u00 + v00 * v00

        iz10 = cute.arch.rcp_approx((zzc + hzx) + hzy)
        u10 = ((zxc + hxx) + hxy) * iz10
        v10 = ((zyc + hyx) + hyy) * iz10
        p10 = u10 * u10 + v10 * v10

        iz11 = cute.arch.rcp_approx((zzc + hzx) - hzy)
        u11 = ((zxc + hxx) - hxy) * iz11
        v11 = ((zyc + hyx) - hyy) * iz11
        p11 = u11 * u11 + v11 * v11

        iz01 = cute.arch.rcp_approx((zzc - hzx) - hzy)
        u01 = ((zxc - hxx) - hxy) * iz01
        v01 = ((zyc - hyx) - hyy) * iz01
        p01 = u01 * u01 + v01 * v01

        all_miss = (
            _2dgs_edge_misses(u00, v00, p00, u10, v10, p10, thr2)
            and _2dgs_edge_misses(u10, v10, p10, u11, v11, p11, thr2)
            and _2dgs_edge_misses(u11, v11, p11, u01, v01, p01, thr2)
            and _2dgs_edge_misses(u01, v01, p01, u00, v00, p00, thr2)
        )
        hit = not all_miss
    return hit


@cute.jit
def _aos_m_to_cofactors_inplace_v4(s_aos: cute.Tensor, sb):
    """Replace 3x3 ray_transform M in 16B-aligned SMEM with (mx, my)-centered cofactors via v4."""
    m00, m01, m02, m10 = _ld_shared_v4_f32(s_aos.iterator + sb)
    m11, m12, m20, m21 = _ld_shared_v4_f32(s_aos.iterator + sb + 4)
    m22, mx, my, _ = _ld_shared_v4_f32(s_aos.iterator + sb + 8)
    hu0 = mx * m20 - m00
    hu1 = mx * m21 - m01
    hu2 = mx * m22 - m02
    hv0 = my * m20 - m10
    hv1 = my * m21 - m11
    hv2 = my * m22 - m12
    _st_shared_v4_f32(
        s_aos.iterator + sb,
        hu1 * hv2 - hu2 * hv1,
        hu2 * hv0 - hu0 * hv2,
        hu0 * hv1 - hu1 * hv0,
        hv1 * m22 - hv2 * m21,
    )
    _st_shared_v4_f32(
        s_aos.iterator + sb + 4,
        hv2 * m20 - hv0 * m22,
        hv0 * m21 - hv1 * m20,
        hu1 * m22 - hu2 * m21,
        hu2 * m20 - hu0 * m22,
    )
    s_aos[sb + 8] = hu0 * m21 - hu1 * m20


@cute.jit
def _compute_cofactors_to_smem_v4(s_aos: cute.Tensor, sb, s_cof: cute.Tensor, cb):
    """Compute centered cofactors from 16B-aligned s_aos[sb] into 16B-aligned s_cof[cb] (stride 12)."""
    m00, m01, m02, m10 = _ld_shared_v4_f32(s_aos.iterator + sb)
    m11, m12, m20, m21 = _ld_shared_v4_f32(s_aos.iterator + sb + 4)
    m22, mx, my, _ = _ld_shared_v4_f32(s_aos.iterator + sb + 8)
    hu0 = mx * m20 - m00
    hu1 = mx * m21 - m01
    hu2 = mx * m22 - m02
    hv0 = my * m20 - m10
    hv1 = my * m21 - m11
    hv2 = my * m22 - m12
    _st_shared_v4_f32(
        s_cof.iterator + cb,
        hu1 * hv2 - hu2 * hv1,
        hu2 * hv0 - hu0 * hv2,
        hu0 * hv1 - hu1 * hv0,
        hv1 * m22 - hv2 * m21,
    )
    _st_shared_v4_f32(
        s_cof.iterator + cb + 4,
        hv2 * m20 - hv0 * m22,
        hv0 * m21 - hv1 * m20,
        hu1 * m22 - hu2 * m21,
        hu2 * m20 - hu0 * m22,
    )
    s_cof[cb + 8] = hu0 * m21 - hu1 * m20


@cute.kernel
def _pack_aos_2dgs_kernel(
    means2d: cute.Tensor,
    ray_transforms: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    normals: cute.Tensor,
    dep_feat: cute.Tensor,
    vis_ids: cute.Tensor,
    vis_count: cute.Tensor,
    radii: cute.Tensor,
    packed_attrs: cute.Tensor,
    n_gauss: int,
    cdim: cutlass.Constexpr,
    aos_stride: cutlass.Constexpr,
    precompute_cofactors: cutlass.Constexpr,
    has_dep_split: cutlass.Constexpr,
    has_compact_vis: cutlass.Constexpr,
    has_radii: cutlass.Constexpr,
    gid_slot: cutlass.Constexpr,
):
    """Pack SoA 2DGS attributes into 16B-aligned AoS tuples with SMEM-staged coalesced v4 stores."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    col_dim: cutlass.Constexpr = cdim - 1 if has_dep_split else cdim
    lim = (
        cute.min(cute.max(vis_count[0], cutlass.Int32(0)), cutlass.Int32(n_gauss))
        if cutlass.const_expr(has_compact_vis)
        else cutlass.Int32(n_gauss)
    )
    cta_base = bidx * 128
    if cta_base < lim:
        out_i = cta_base + tid
        block_rows = cute.min(cutlass.Int32(128), lim - cta_base)
        if cutlass.const_expr(has_compact_vis or not has_radii):
            smem = SmemAllocator()
            s_aos = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout(128 * aos_stride), byte_alignment=16
            )
            if tid < block_rows:
                src_i = vis_ids[out_i] if cutlass.const_expr(has_compact_vis) else out_i
                sb = tid * aos_stride
                gm_b = src_i * 9
                gc_b = src_i * col_dim
                mx = means2d[src_i * 2]
                my = means2d[src_i * 2 + 1]
                if cutlass.const_expr(precompute_cofactors):
                    m00 = ray_transforms[gm_b]
                    m01 = ray_transforms[gm_b + 1]
                    m02 = ray_transforms[gm_b + 2]
                    m10 = ray_transforms[gm_b + 3]
                    m11 = ray_transforms[gm_b + 4]
                    m12 = ray_transforms[gm_b + 5]
                    m20 = ray_transforms[gm_b + 6]
                    m21 = ray_transforms[gm_b + 7]
                    m22 = ray_transforms[gm_b + 8]
                    hu0 = mx * m20 - m00
                    hu1 = mx * m21 - m01
                    hu2 = mx * m22 - m02
                    hv0 = my * m20 - m10
                    hv1 = my * m21 - m11
                    hv2 = my * m22 - m12
                    s_aos[sb] = hu1 * hv2 - hu2 * hv1
                    s_aos[sb + 1] = hu2 * hv0 - hu0 * hv2
                    s_aos[sb + 2] = hu0 * hv1 - hu1 * hv0
                    s_aos[sb + 3] = hv1 * m22 - hv2 * m21
                    s_aos[sb + 4] = hv2 * m20 - hv0 * m22
                    s_aos[sb + 5] = hv0 * m21 - hv1 * m20
                    s_aos[sb + 6] = hu1 * m22 - hu2 * m21
                    s_aos[sb + 7] = hu2 * m20 - hu0 * m22
                    s_aos[sb + 8] = hu0 * m21 - hu1 * m20
                else:
                    for j in cutlass.range_constexpr(9):
                        s_aos[sb + j] = ray_transforms[gm_b + j]
                s_aos[sb + 9] = mx
                s_aos[sb + 10] = my
                s_aos[sb + 11] = opacities[src_i]
                s_aos[sb + 12] = normals[src_i * 3]
                s_aos[sb + 13] = normals[src_i * 3 + 1]
                s_aos[sb + 14] = normals[src_i * 3 + 2]
                for c_i in cutlass.range_constexpr(col_dim):
                    s_aos[sb + 15 + c_i] = colors[gc_b + c_i]
                if cutlass.const_expr(has_dep_split):
                    s_aos[sb + 15 + col_dim] = dep_feat[src_i]
                for pad_i in cutlass.range_constexpr(15 + cdim, aos_stride):
                    s_aos[sb + pad_i] = cute.Float32(0.0)
                if cutlass.const_expr(has_compact_vis and gid_slot >= 0):
                    s_aos[sb + gid_slot] = _i32_as_f32(src_i)
            cute.arch.sync_threads()
            n_vecs = block_rows * (aos_stride // 4)
            g_base_f = cta_base * aos_stride
            v_i = tid
            while v_i < n_vecs:
                o4 = v_i * 4
                _st_global_v4_f32(
                    packed_attrs.iterator + g_base_f + o4,
                    s_aos[o4],
                    s_aos[o4 + 1],
                    s_aos[o4 + 2],
                    s_aos[o4 + 3],
                )
                v_i += 128
        else:
            if out_i < lim:
                if radii[out_i * 2] > 0 and radii[out_i * 2 + 1] > 0:
                    base = out_i * aos_stride
                    gm_b = out_i * 9
                    gc_b = out_i * col_dim
                    mx = means2d[out_i * 2]
                    my = means2d[out_i * 2 + 1]
                    if cutlass.const_expr(precompute_cofactors):
                        m00 = ray_transforms[gm_b]
                        m01 = ray_transforms[gm_b + 1]
                        m02 = ray_transforms[gm_b + 2]
                        m10 = ray_transforms[gm_b + 3]
                        m11 = ray_transforms[gm_b + 4]
                        m12 = ray_transforms[gm_b + 5]
                        m20 = ray_transforms[gm_b + 6]
                        m21 = ray_transforms[gm_b + 7]
                        m22 = ray_transforms[gm_b + 8]
                        hu0 = mx * m20 - m00
                        hu1 = mx * m21 - m01
                        hu2 = mx * m22 - m02
                        hv0 = my * m20 - m10
                        hv1 = my * m21 - m11
                        hv2 = my * m22 - m12
                        _st_global_v4_f32(
                            packed_attrs.iterator + base,
                            hu1 * hv2 - hu2 * hv1,
                            hu2 * hv0 - hu0 * hv2,
                            hu0 * hv1 - hu1 * hv0,
                            hv1 * m22 - hv2 * m21,
                        )
                        _st_global_v4_f32(
                            packed_attrs.iterator + base + 4,
                            hv2 * m20 - hv0 * m22,
                            hv0 * m21 - hv1 * m20,
                            hu1 * m22 - hu2 * m21,
                            hu2 * m20 - hu0 * m22,
                        )
                        _st_global_v4_f32(
                            packed_attrs.iterator + base + 8,
                            hu0 * m21 - hu1 * m20,
                            mx,
                            my,
                            opacities[out_i],
                        )
                    else:
                        _st_global_v4_f32(
                            packed_attrs.iterator + base,
                            ray_transforms[gm_b],
                            ray_transforms[gm_b + 1],
                            ray_transforms[gm_b + 2],
                            ray_transforms[gm_b + 3],
                        )
                        _st_global_v4_f32(
                            packed_attrs.iterator + base + 4,
                            ray_transforms[gm_b + 4],
                            ray_transforms[gm_b + 5],
                            ray_transforms[gm_b + 6],
                            ray_transforms[gm_b + 7],
                        )
                        _st_global_v4_f32(
                            packed_attrs.iterator + base + 8,
                            ray_transforms[gm_b + 8],
                            mx,
                            my,
                            opacities[out_i],
                        )
                    c0_v = colors[gc_b]
                    _st_global_v4_f32(
                        packed_attrs.iterator + base + 12,
                        normals[out_i * 3],
                        normals[out_i * 3 + 1],
                        normals[out_i * 3 + 2],
                        c0_v,
                    )
                    if cutlass.const_expr(aos_stride == 20):
                        c1_v = (
                            dep_feat[out_i]
                            if cutlass.const_expr(has_dep_split and col_dim == 1)
                            else colors[gc_b + 1]
                        )
                        c2_v = cute.Float32(0.0)
                        if cutlass.const_expr(has_dep_split and col_dim == 2):
                            c2_v = dep_feat[out_i]
                        elif cutlass.const_expr(col_dim >= 3):
                            c2_v = colors[gc_b + 2]
                        c3_v = cute.Float32(0.0)
                        if cutlass.const_expr(has_dep_split and col_dim == 3):
                            c3_v = dep_feat[out_i]
                        elif cutlass.const_expr(col_dim == 4):
                            c3_v = colors[gc_b + 3]
                        _st_global_v4_f32(
                            packed_attrs.iterator + base + 16,
                            c1_v,
                            c2_v,
                            c3_v,
                            cute.Float32(0.0),
                        )


@cute.kernel
def _forward_2dgs_fused_256_kernel(
    packed_attrs: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    pair_count: cute.Tensor,
    tile_order: cute.Tensor,
    out_rgb: cute.Tensor,
    out_alpha: cute.Tensor,
    out_normals: cute.Tensor,
    out_distort: cute.Tensor,
    out_median: cute.Tensor,
    out_final_t: cute.Tensor,
    out_accum_wz: cute.Tensor,
    out_last_local: cute.Tensor,
    ckpt_cnt: cute.Tensor,
    ckpt_meta: cute.Tensor,
    ckpt_buf: cute.Tensor,
    tile_lseg: cute.Tensor,
    n_images: int,
    width: int,
    height: int,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    distloss: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
    save_bwd_state: cutlass.Constexpr,
    aos_stride: cutlass.Constexpr,
    use_lpt: cutlass.Constexpr,
    cull: cutlass.Constexpr,
    compute_aux: cutlass.Constexpr,
    compute_median: cutlass.Constexpr,
    split_ckpts: cutlass.Constexpr,
    split_stride: cutlass.Constexpr,
):
    """8-warp 256-thread (1 pix/thread, 8x4 warp block) 2DGS forward with 64-GS cp.async AoS,
    edge-refined culling, and optional 256-row Split-K backward checkpoint emission.
    """
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    if cutlass.const_expr(use_lpt):
        tile_global = cutlass.Int32(tile_order[tile_global])
    lane = tid & 31
    warp = tid >> 5

    fwd_batch: cutlass.Constexpr = 64
    n_vecs: cutlass.Constexpr = aos_stride // 4
    n_ck_ch: cutlass.Constexpr = 1 + cdim + (3 if compute_aux else 0) + (1 if distloss else 0)

    smem = SmemAllocator()
    s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * fwd_batch), byte_alignment=16)
    s_aos = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(2 * fwd_batch * aos_stride), byte_alignment=16
    )
    # s_meta_i: [0]=ci, [1]=tile_global, [2]=last_seg, [3]=start, [4]=end_rel
    s_meta_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8), byte_alignment=16)
    # s_meta_f: [0..7]=warp rect_cx, [8..15]=warp rect_cy
    s_meta_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout(16), byte_alignment=16)

    num_tiles_per_img = tiles_x * tiles_y
    img_id = tile_global // num_tiles_per_img
    tile_local = tile_global - img_id * num_tiles_per_img
    ty = tile_local // tiles_x
    tx = tile_local - ty * tiles_x

    tile_enabled = True
    if cutlass.const_expr(has_mask):
        tile_enabled = masks[tile_global] != 0

    start = cutlass.Int32(offsets[tile_global])
    end = cutlass.Int32(n_isects)
    if tile_global + 1 < n_images * num_tiles_per_img:
        end = cutlass.Int32(offsets[tile_global + 1])
    elif cutlass.const_expr(has_pair_count):
        end = cute.min(
            cute.max(cutlass.Int32(pair_count[0]), cutlass.Int32(0)),
            cutlass.Int32(n_isects),
        )
    if end > cutlass.Int32(n_isects):
        end = cutlass.Int32(n_isects)
    if not tile_enabled or end < start:
        end = start
    end_rel = end - start

    if tid == 0:
        s_meta_i[1] = tile_global
        s_meta_i[2] = cutlass.Int32(0)
        s_meta_i[3] = start
        s_meta_i[4] = end_rel
    if lane == 0:
        s_meta_f[warp] = cute.Float32(tx * 16 + (warp & 1) * 8) + cute.Float32(4.0)
        s_meta_f[8 + warp] = cute.Float32(ty * 16 + (warp >> 1) * 4) + cute.Float32(2.0)
    cute.arch.sync_threads()

    px = tx * 16 + (warp & 1) * 8 + (lane & 7)
    py = ty * 16 + (warp >> 1) * 4 + (lane >> 3)
    in_img = px < width and py < height
    px_f = cute.Float32(px) + cute.Float32(0.5)
    py_f = cute.Float32(py) + cute.Float32(0.5)

    done = not in_img
    last_local = cutlass.Int32(-1)
    T = cute.Float32(1.0)
    acc0 = cute.Float32(0.0)
    acc1 = cute.Float32(0.0)
    acc2 = cute.Float32(0.0)
    acc3 = cute.Float32(0.0)
    n0 = cute.Float32(0.0)
    n1 = cute.Float32(0.0)
    n2 = cute.Float32(0.0)
    med = cute.Float32(0.0)
    distort = cute.Float32(0.0)
    accum_wz = cute.Float32(0.0)

    if end_rel > 0:
        cur = cutlass.Int32(0)
        rel_base = cutlass.Int32(0)
        batch_len = cute.min(cutlass.Int32(fwd_batch), end_rel)

        # 8 warps = 2 halves x 4 sub-warps cooperatively stage 64 AoS records.
        half = warp >> 2
        sub_w = warp & 3
        slot_l = half * 32 + lane
        if slot_l < batch_len:
            g0 = flatten_ids[start + slot_l]
            if sub_w == 0:
                s_gid[slot_l] = g0
            if g0 >= 0:
                sm0 = slot_l * aos_stride
                gm0 = g0 * aos_stride
                _cp_async_16(
                    s_aos.iterator + sm0 + sub_w * 4,
                    packed_attrs.iterator + gm0 + sub_w * 4,
                )
                if cutlass.const_expr(n_vecs > 4):
                    if sub_w == 0:
                        _cp_async_16(
                            s_aos.iterator + sm0 + 16,
                            packed_attrs.iterator + gm0 + 16,
                        )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if cutlass.const_expr(save_bwd_state):
            if tid < batch_len:
                if s_gid[tid] >= 0:
                    _aos_m_to_cofactors_inplace_v4(s_aos, tid * aos_stride)
            cute.arch.sync_threads()

        block_active = True
        while rel_base < end_rel and block_active:
            nxt = cutlass.Int32(1) - cur
            next_rel = rel_base + fwd_batch
            has_next = next_rel < end_rel
            next_len = (
                cute.min(cutlass.Int32(fwd_batch), end_rel - next_rel)
                if has_next
                else cutlass.Int32(0)
            )
            if has_next:
                nxt_off = nxt * fwd_batch
                if slot_l < next_len:
                    g_n = flatten_ids[s_meta_i[3] + next_rel + slot_l]
                    if sub_w == 0:
                        s_gid[nxt_off + slot_l] = g_n
                    if g_n >= 0:
                        sm_n = (nxt_off + slot_l) * aos_stride
                        gm_n = g_n * aos_stride
                        _cp_async_16(
                            s_aos.iterator + sm_n + sub_w * 4,
                            packed_attrs.iterator + gm_n + sub_w * 4,
                        )
                        if cutlass.const_expr(n_vecs > 4):
                            if sub_w == 0:
                                _cp_async_16(
                                    s_aos.iterator + sm_n + 16,
                                    packed_attrs.iterator + gm_n + 16,
                                )
                cute.arch.cp_async_commit_group()

            cur_off = cur * fwd_batch
            for h_idx in cutlass.range_constexpr(2):
                h_off: cutlass.Constexpr = h_idx * 32
                if cute.arch.vote_any_sync(not done):
                    k_l = h_off + lane
                    hit_l = False
                    neg = False
                    if k_l < batch_len:
                        if s_gid[cur_off + k_l] < 0:
                            neg = True
                        elif cutlass.const_expr(cull):
                            sj = (cur_off + k_l) * aos_stride
                            jc00, jc01, jc02, jc10 = _ld_shared_v4_f32(s_aos.iterator + sj)
                            jc11, jc12, jc20, jc21 = _ld_shared_v4_f32(s_aos.iterator + sj + 4)
                            jc22, jmx, jmy, jop = _ld_shared_v4_f32(s_aos.iterator + sj + 8)
                            hit_l = _2dgs_reaches_rect_vals(
                                jc00,
                                jc01,
                                jc02,
                                jc10,
                                jc11,
                                jc12,
                                jc20,
                                jc21,
                                jc22,
                                jmx,
                                jmy,
                                jop,
                                s_meta_f[warp],
                                s_meta_f[8 + warp],
                                3.5,
                                1.5,
                            )
                        else:
                            hit_l = True
                    neg_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(neg))
                    live = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_l))
                    if neg_mask != cutlass.Uint32(0):
                        n_before = cutlass.Int32(cute.arch.clz(cute.arch.brev(neg_mask)))
                        live = live & (
                            (cutlass.Uint32(1) << cutlass.Uint32(n_before)) - cutlass.Uint32(1)
                        )
                    while live != cutlass.Uint32(0) and not done:
                        k_bit = cutlass.Int32(cute.arch.clz(cute.arch.brev(live)))
                        live = live & (live - cutlass.Uint32(1))
                        k = h_off + k_bit
                        sb = (cur_off + k) * aos_stride
                        c00, c01, c02, c10 = _ld_shared_v4_f32(s_aos.iterator + sb)
                        c11, c12, c20, c21 = _ld_shared_v4_f32(s_aos.iterator + sb + 4)
                        c22, mx, my, op = _ld_shared_v4_f32(s_aos.iterator + sb + 8)
                        dx = mx - px_f
                        dy = my - py_f
                        zx = c00 + dx * c10 - dy * c20
                        zy = c01 + dx * c11 - dy * c21
                        zz = c02 + dx * c12 - dy * c22
                        if cute.abs(zz) > cute.Float32(1e-12):
                            inv_zz = cute.arch.rcp_approx(zz)
                            u = zx * inv_zz
                            v = zy * inv_zz
                            gw_3d = u * u + v * v
                            gw_2d = cute.Float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                            sigma = cute.Float32(0.5) * cute.arch.fmin(gw_3d, gw_2d)
                            if sigma >= cute.Float32(0.0):
                                alpha = cute.arch.fmin(
                                    cute.Float32(MAX_ALPHA),
                                    op * cute.exp2(cute.Float32(_NEG_LOG2E) * sigma),
                                )
                                if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                    fac = alpha * T
                                    next_T = T - fac
                                    if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                        done = True
                                    else:
                                        sn0, sn1, sn2, sc0 = _ld_shared_v4_f32(
                                            s_aos.iterator + sb + 12
                                        )
                                        acc0 = acc0 + fac * sc0
                                        z_g = sc0
                                        if cutlass.const_expr(cdim >= 2):
                                            sc1 = s_aos[sb + 16]
                                            acc1 = acc1 + fac * sc1
                                            if cutlass.const_expr(cdim == 2):
                                                z_g = sc1
                                        if cutlass.const_expr(cdim >= 3):
                                            sc2 = s_aos[sb + 17]
                                            acc2 = acc2 + fac * sc2
                                            if cutlass.const_expr(cdim == 3):
                                                z_g = sc2
                                        if cutlass.const_expr(cdim >= 4):
                                            sc3 = s_aos[sb + 18]
                                            acc3 = acc3 + fac * sc3
                                            if cutlass.const_expr(cdim == 4):
                                                z_g = sc3
                                        if cutlass.const_expr(compute_aux):
                                            n0 = n0 + fac * sn0
                                            n1 = n1 + fac * sn1
                                            n2 = n2 + fac * sn2
                                        if cutlass.const_expr(distloss):
                                            fz = fac * z_g
                                            distort = distort + cute.Float32(2.0) * (
                                                fz * (cute.Float32(1.0) - T) - fac * accum_wz
                                            )
                                            accum_wz = accum_wz + fz
                                        if cutlass.const_expr(compute_median):
                                            if T > cute.Float32(0.5):
                                                med = z_g
                                        T = next_T
                                        last_local = rel_base + k
                    if neg_mask != cutlass.Uint32(0):
                        done = True

            if has_next:
                cute.arch.cp_async_wait_group(0)
            block_active = _syncthreads_or(
                cutlass.Int32(0) if done else cutlass.Int32(1)
            ) != cutlass.Int32(0)
            if cutlass.const_expr(split_ckpts > 0):
                if (
                    has_next
                    and block_active
                    and (next_rel & (split_stride - 1)) == cutlass.Int32(0)
                ):
                    if tid == 0:
                        s_meta_i[0] = cute.arch.atomic_add(ckpt_cnt.iterator, cutlass.Int32(1))
                    cute.arch.sync_threads()
                    ci = s_meta_i[0]
                    if ci < split_ckpts:
                        if tid == 0:
                            tg_ck = s_meta_i[1]
                            ckpt_meta[ci * 2] = tg_ck
                            ckpt_meta[ci * 2 + 1] = next_rel
                            s_meta_i[2] = next_rel
                        lpix = (((warp >> 1) * 4 + (lane >> 3)) * 16) + (
                            (warp & 1) * 8 + (lane & 7)
                        )
                        ck_base = ci * (n_ck_ch * 256) + lpix
                        ckpt_buf[ck_base] = T
                        ckpt_buf[ck_base + 256] = acc0
                        if cutlass.const_expr(cdim >= 2):
                            ckpt_buf[ck_base + 512] = acc1
                        if cutlass.const_expr(cdim >= 3):
                            ckpt_buf[ck_base + 768] = acc2
                        if cutlass.const_expr(cdim >= 4):
                            ckpt_buf[ck_base + 1024] = acc3
                        if cutlass.const_expr(compute_aux):
                            ckpt_buf[ck_base + (1 + cdim) * 256] = n0
                            ckpt_buf[ck_base + (2 + cdim) * 256] = n1
                            ckpt_buf[ck_base + (3 + cdim) * 256] = n2
                        if cutlass.const_expr(distloss):
                            ckpt_buf[ck_base + (n_ck_ch - 1) * 256] = distort
            if cutlass.const_expr(save_bwd_state):
                if has_next and block_active:
                    nxt_off_c = nxt * fwd_batch
                    if tid < next_len:
                        if s_gid[nxt_off_c + tid] >= 0:
                            _aos_m_to_cofactors_inplace_v4(s_aos, (nxt_off_c + tid) * aos_stride)
                    cute.arch.sync_threads()
            cur = nxt
            rel_base = next_rel
            batch_len = next_len
            end_rel = s_meta_i[4]

    tg_ep = s_meta_i[1]
    img_ep = tg_ep // (tiles_x * tiles_y)
    px_ep = cutlass.Int32(px_f)
    py_ep = cutlass.Int32(py_f)
    if px_ep < width and py_ep < height:
        pix_idx = (img_ep * height + py_ep) * width + px_ep
        v0 = acc0 + T * backgrounds[img_ep * cdim] if cutlass.const_expr(has_bg) else acc0
        out_rgb[pix_idx * cdim] = v0
        if cutlass.const_expr(cdim >= 2):
            v1 = acc1 + T * backgrounds[img_ep * cdim + 1] if cutlass.const_expr(has_bg) else acc1
            out_rgb[pix_idx * cdim + 1] = v1
        if cutlass.const_expr(cdim >= 3):
            v2 = acc2 + T * backgrounds[img_ep * cdim + 2] if cutlass.const_expr(has_bg) else acc2
            out_rgb[pix_idx * cdim + 2] = v2
        if cutlass.const_expr(cdim >= 4):
            v3 = acc3 + T * backgrounds[img_ep * cdim + 3] if cutlass.const_expr(has_bg) else acc3
            out_rgb[pix_idx * cdim + 3] = v3
        out_alpha[pix_idx] = cute.Float32(1.0) - T
        if cutlass.const_expr(compute_aux):
            out_normals[pix_idx * 3] = n0
            out_normals[pix_idx * 3 + 1] = n1
            out_normals[pix_idx * 3 + 2] = n2
        out_distort[pix_idx] = distort if cutlass.const_expr(distloss) else cute.Float32(0.0)
        if cutlass.const_expr(compute_median):
            out_median[pix_idx] = med
        if cutlass.const_expr(save_bwd_state):
            out_final_t[pix_idx] = T
            out_accum_wz[pix_idx] = accum_wz if cutlass.const_expr(distloss) else cute.Float32(0.0)
            out_last_local[pix_idx] = last_local
    if cutlass.const_expr(split_ckpts > 0):
        if tid == 0:
            tile_lseg[tg_ep] = s_meta_i[2]


@cute.kernel
def _forward_2dgs_kernel(
    means2d: cute.Tensor,  # [M * 2] f32
    ray_transforms: cute.Tensor,  # [M * 9] f32
    colors: cute.Tensor,  # [M * D] f32
    opacities: cute.Tensor,  # [M] f32
    normals: cute.Tensor,  # [M * 3] f32
    offsets: cute.Tensor,  # [I * TH * TW] i32
    flatten_ids: cute.Tensor,  # [n_isects] i32
    backgrounds: cute.Tensor,  # [I * D] f32 (or [1])
    masks: cute.Tensor,  # [I * TH * TW] i8 (or [1])
    pair_count: cute.Tensor,  # [1] i32 (unused when has_pair_count=False)
    out_rgb: cute.Tensor,  # [I * H * W * D] f32
    out_alpha: cute.Tensor,  # [I * H * W] f32
    out_normals: cute.Tensor,  # [I * H * W * 3] f32
    out_distort: cute.Tensor,  # [I * H * W] f32
    out_median: cute.Tensor,  # [I * H * W] f32
    out_final_t: cute.Tensor,  # [I * H * W] f32
    out_accum_wz: cute.Tensor,  # [I * H * W] f32
    out_last_local: cute.Tensor,  # [I * H * W] i32
    n_images: int,
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    distloss: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
    save_bwd_state: cutlass.Constexpr,
    block_sz: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    lane = tid & 31

    num_tiles_per_img = tiles_x * tiles_y
    img_id = tile_global // num_tiles_per_img
    tile_local = tile_global - img_id * num_tiles_per_img
    ty = tile_local // tiles_x
    tx = tile_local - ty * tiles_x

    tile_enabled = True
    if cutlass.const_expr(has_mask):
        tile_enabled = masks[tile_global] != 0

    start = cutlass.Int32(offsets[tile_global])
    end = cutlass.Int32(n_isects)
    if tile_global + 1 < n_images * num_tiles_per_img:
        end = cutlass.Int32(offsets[tile_global + 1])
    elif cutlass.const_expr(has_pair_count):
        end = cute.min(
            cute.max(cutlass.Int32(pair_count[0]), cutlass.Int32(0)),
            cutlass.Int32(n_isects),
        )
    if not tile_enabled:
        end = start

    pixels_per_tile = tile_size * tile_size
    if cutlass.const_expr(pixels_per_tile <= 256):
        smem = SmemAllocator()
        fwd_batch: cutlass.Constexpr = 64 if block_sz >= 64 else block_sz
        s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(fwd_batch))
        s_mx = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_my = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_rt = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch * 9))
        s_nor = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch * 3))
        cache_col = cdim <= 4
        s_col = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(fwd_batch * cdim if cache_col else 1)
        )

        in_tile = tid < pixels_per_tile
        if cutlass.const_expr(tile_size == 16):
            warp = tid // 32
            px = tx * 16 + (warp & 1) * 8 + (lane & 7)
            py = ty * 16 + (warp >> 1) * 4 + (lane >> 3)
        else:
            ly = tid // tile_size
            px = tx * tile_size + (tid - ly * tile_size)
            py = ty * tile_size + ly
        in_image = in_tile and px < width and py < height
        px_f = cute.Float32(px) + 0.5
        py_f = cute.Float32(py) + 0.5

        acc = cute.make_rmem_tensor(cdim, cutlass.Float32)
        for c in cutlass.range_constexpr(cdim):
            acc[c] = cute.Float32(0.0)
        n0 = cute.Float32(0.0)
        n1 = cute.Float32(0.0)
        n2 = cute.Float32(0.0)
        T = cute.Float32(1.0)
        distort = cute.Float32(0.0)
        accum_wz = cute.Float32(0.0)
        med_d = cute.Float32(0.0)
        last_local = cutlass.Int32(-1)
        done = not in_image

        batch_start = start
        block_active = True
        while batch_start < end and block_active:
            batch_len = cute.min(cutlass.Int32(fwd_batch), end - batch_start)
            if tid < batch_len:
                g = flatten_ids[batch_start + tid]
                s_gid[tid] = g
                if g >= 0:
                    s_mx[tid] = means2d[g * 2]
                    s_my[tid] = means2d[g * 2 + 1]
                    s_op[tid] = opacities[g]
                    gm_b = g * 9
                    sm_b = tid * 9
                    m00 = ray_transforms[gm_b]
                    m01 = ray_transforms[gm_b + 1]
                    m02 = ray_transforms[gm_b + 2]
                    m10 = ray_transforms[gm_b + 3]
                    m11 = ray_transforms[gm_b + 4]
                    m12 = ray_transforms[gm_b + 5]
                    m20 = ray_transforms[gm_b + 6]
                    m21 = ray_transforms[gm_b + 7]
                    m22 = ray_transforms[gm_b + 8]
                    # Precompute cofactors: hu x hv = (r0 x r1) + px*(r1 x r2) + py*(r2 x r0)
                    s_rt[sm_b] = m01 * m12 - m02 * m11
                    s_rt[sm_b + 1] = m02 * m10 - m00 * m12
                    s_rt[sm_b + 2] = m00 * m11 - m01 * m10
                    s_rt[sm_b + 3] = m11 * m22 - m12 * m21
                    s_rt[sm_b + 4] = m12 * m20 - m10 * m22
                    s_rt[sm_b + 5] = m10 * m21 - m11 * m20
                    s_rt[sm_b + 6] = m21 * m02 - m22 * m01
                    s_rt[sm_b + 7] = m22 * m00 - m20 * m02
                    s_rt[sm_b + 8] = m20 * m01 - m21 * m00
                    s_nor[tid * 3] = normals[g * 3]
                    s_nor[tid * 3 + 1] = normals[g * 3 + 1]
                    s_nor[tid * 3 + 2] = normals[g * 3 + 2]
                    if cutlass.const_expr(cache_col):
                        gc_b = g * cdim
                        sc_b = tid * cdim
                        for c in cutlass.range_constexpr(cdim):
                            s_col[sc_b + c] = colors[gc_b + c]
            cute.arch.sync_threads()

            if not done:
                k = cutlass.Int32(0)
                while k < batch_len and not done:
                    g = s_gid[k]
                    if g < 0:
                        done = True
                    else:
                        sm_b = k * 9
                        zx = s_rt[sm_b] + px_f * s_rt[sm_b + 3] + py_f * s_rt[sm_b + 6]
                        zy = s_rt[sm_b + 1] + px_f * s_rt[sm_b + 4] + py_f * s_rt[sm_b + 7]
                        zz = s_rt[sm_b + 2] + px_f * s_rt[sm_b + 5] + py_f * s_rt[sm_b + 8]

                        if cute.abs(zz) > cute.Float32(1e-12):
                            inv_zz = cute.Float32(1.0) / zz
                            u = zx * inv_zz
                            v = zy * inv_zz
                            gw_3d = u * u + v * v
                            dx = s_mx[k] - px_f
                            dy = s_my[k] - py_f
                            gw_2d = cute.Float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                            sigma = cute.Float32(0.5) * cute.arch.fmin(gw_3d, gw_2d)
                            if sigma >= cute.Float32(0.0):
                                alpha = cute.arch.fmin(
                                    cute.Float32(MAX_ALPHA),
                                    s_op[k] * cute.exp2(cute.Float32(_NEG_LOG2E) * sigma),
                                )
                                if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                    next_T = T * (cute.Float32(1.0) - alpha)
                                    if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                        done = True
                                    else:
                                        fac = alpha * T
                                        z_g = cute.Float32(0.0)
                                        if cutlass.const_expr(cache_col):
                                            sc_b = k * cdim
                                            for c in cutlass.range_constexpr(cdim):
                                                cv = s_col[sc_b + c]
                                                acc[c] = acc[c] + fac * cv
                                                if cutlass.const_expr(c == cdim - 1):
                                                    z_g = cv
                                        else:
                                            gc_b = g * cdim
                                            for c in cutlass.range_constexpr(cdim):
                                                cv = colors[gc_b + c]
                                                acc[c] = acc[c] + fac * cv
                                                if cutlass.const_expr(c == cdim - 1):
                                                    z_g = cv
                                        n0 = n0 + fac * s_nor[k * 3]
                                        n1 = n1 + fac * s_nor[k * 3 + 1]
                                        n2 = n2 + fac * s_nor[k * 3 + 2]
                                        if cutlass.const_expr(distloss):
                                            distort = distort + cute.Float32(2.0) * (
                                                fac * z_g * (cute.Float32(1.0) - T) - fac * accum_wz
                                            )
                                            accum_wz = accum_wz + fac * z_g
                                        if T > cute.Float32(0.5):
                                            med_d = z_g
                                        T = next_T
                                        last_local = (batch_start - start) + k
                    k += 1

            block_active = _syncthreads_or(
                cutlass.Int32(0) if done else cutlass.Int32(1)
            ) != cutlass.Int32(0)
            batch_start += fwd_batch

        if in_image:
            pix_idx = (img_id * height + py) * width + px
            for c in cutlass.range_constexpr(cdim):
                val = acc[c]
                if cutlass.const_expr(has_bg):
                    val = val + T * backgrounds[img_id * cdim + c]
                out_rgb[pix_idx * cdim + c] = val
            out_alpha[pix_idx] = cute.Float32(1.0) - T
            out_normals[pix_idx * 3] = n0
            out_normals[pix_idx * 3 + 1] = n1
            out_normals[pix_idx * 3 + 2] = n2
            out_distort[pix_idx] = distort
            out_median[pix_idx] = med_d
            if cutlass.const_expr(save_bwd_state):
                out_final_t[pix_idx] = T
                out_accum_wz[pix_idx] = accum_wz
                out_last_local[pix_idx] = last_local
    else:
        for local in range(tid, pixels_per_tile, block_sz):
            ly = local // tile_size
            px = tx * tile_size + (local - ly * tile_size)
            py = ty * tile_size + ly
            if px < width and py < height:
                pix_idx = (img_id * height + py) * width + px
                px_f = cute.Float32(px) + 0.5
                py_f = cute.Float32(py) + 0.5
                acc = cute.make_rmem_tensor(cdim, cutlass.Float32)
                for c in cutlass.range_constexpr(cdim):
                    acc[c] = cute.Float32(0.0)
                n0 = cute.Float32(0.0)
                n1 = cute.Float32(0.0)
                n2 = cute.Float32(0.0)
                T = cute.Float32(1.0)
                distort = cute.Float32(0.0)
                accum_wz = cute.Float32(0.0)
                med_d = cute.Float32(0.0)
                last_local = cutlass.Int32(-1)
                idx = start
                done = False
                while idx < end and not done:
                    g = flatten_ids[idx]
                    if g < 0:
                        done = True
                    else:
                        base_m = g * 9
                        m00 = ray_transforms[base_m]
                        m01 = ray_transforms[base_m + 1]
                        m02 = ray_transforms[base_m + 2]
                        m10 = ray_transforms[base_m + 3]
                        m11 = ray_transforms[base_m + 4]
                        m12 = ray_transforms[base_m + 5]
                        m20 = ray_transforms[base_m + 6]
                        m21 = ray_transforms[base_m + 7]
                        m22 = ray_transforms[base_m + 8]
                        hu0 = px_f * m20 - m00
                        hu1 = px_f * m21 - m01
                        hu2 = px_f * m22 - m02
                        hv0 = py_f * m20 - m10
                        hv1 = py_f * m21 - m11
                        hv2 = py_f * m22 - m12
                        zx = hu1 * hv2 - hu2 * hv1
                        zy = hu2 * hv0 - hu0 * hv2
                        zz = hu0 * hv1 - hu1 * hv0
                        if cute.abs(zz) > cute.Float32(1e-12):
                            inv_zz = cute.Float32(1.0) / zz
                            u = zx * inv_zz
                            v = zy * inv_zz
                            gw_3d = u * u + v * v
                            dx = means2d[g * 2] - px_f
                            dy = means2d[g * 2 + 1] - py_f
                            gw_2d = cute.Float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                            sigma = cute.Float32(0.5) * cute.min(gw_3d, gw_2d)
                            if sigma >= cute.Float32(0.0):
                                alpha = cute.arch.fmin(
                                    cute.Float32(MAX_ALPHA),
                                    opacities[g] * cute.exp2(cute.Float32(_NEG_LOG2E) * sigma),
                                )
                                if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                    next_T = T * (cute.Float32(1.0) - alpha)
                                    if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                        done = True
                                    else:
                                        fac = alpha * T
                                        for c in cutlass.range_constexpr(cdim):
                                            acc[c] = acc[c] + fac * colors[g * cdim + c]
                                        n0 = n0 + fac * normals[g * 3]
                                        n1 = n1 + fac * normals[g * 3 + 1]
                                        n2 = n2 + fac * normals[g * 3 + 2]
                                        z_g = colors[g * cdim + (cdim - 1)]
                                        if cutlass.const_expr(distloss):
                                            distort = distort + cute.Float32(2.0) * (
                                                fac * z_g * (cute.Float32(1.0) - T) - fac * accum_wz
                                            )
                                            accum_wz = accum_wz + fac * z_g
                                        if T > cute.Float32(0.5):
                                            med_d = z_g
                                        T = next_T
                                        last_local = idx - start
                    idx += 1

                for c in cutlass.range_constexpr(cdim):
                    val = acc[c]
                    if cutlass.const_expr(has_bg):
                        val = val + T * backgrounds[img_id * cdim + c]
                    out_rgb[pix_idx * cdim + c] = val
                out_alpha[pix_idx] = cute.Float32(1.0) - T
                out_normals[pix_idx * 3] = n0
                out_normals[pix_idx * 3 + 1] = n1
                out_normals[pix_idx * 3 + 2] = n2
                out_distort[pix_idx] = distort
                out_median[pix_idx] = med_d
                if cutlass.const_expr(save_bwd_state):
                    out_final_t[pix_idx] = T
                    out_accum_wz[pix_idx] = accum_wz
                    out_last_local[pix_idx] = last_local


@cute.jit
def launch_forward_2dgs(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    ray_transforms: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    normals: cute.Tensor,
    dep_feat: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    pair_count: cute.Tensor,
    tile_order: cute.Tensor,
    vis_ids: cute.Tensor,
    vis_count: cute.Tensor,
    radii: cute.Tensor,
    out_rgb: cute.Tensor,
    out_alpha: cute.Tensor,
    out_normals: cute.Tensor,
    out_distort: cute.Tensor,
    out_median: cute.Tensor,
    out_final_t: cute.Tensor,
    out_accum_wz: cute.Tensor,
    out_last_local: cute.Tensor,
    out_packed: cute.Tensor,
    out_ckpt_cnt: cute.Tensor,
    out_ckpt_meta: cute.Tensor,
    out_ckpt_buf: cute.Tensor,
    out_tile_lseg: cute.Tensor,
    *,
    n_gauss: int,
    n_images: int,
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    distloss: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
    save_bwd_state: cutlass.Constexpr,
    use_aos: cutlass.Constexpr,
    aos_stride: cutlass.Constexpr,
    use_lpt: cutlass.Constexpr,
    cull: cutlass.Constexpr,
    has_dep_split: cutlass.Constexpr = False,
    has_compact_vis: cutlass.Constexpr = False,
    has_radii: cutlass.Constexpr = False,
    gid_slot: cutlass.Constexpr = -1,
    compute_aux: cutlass.Constexpr = True,
    compute_median: cutlass.Constexpr = True,
    split_ckpts: cutlass.Constexpr = 0,
    split_stride: cutlass.Constexpr = _BWD_SPLIT_STRIDE_2DGS,
):
    if cutlass.const_expr(use_aos) and n_gauss > 0 and n_isects > 0:
        _pack_aos_2dgs_kernel(
            means2d,
            ray_transforms,
            colors,
            opacities,
            normals,
            dep_feat,
            vis_ids,
            vis_count,
            radii,
            out_packed,
            n_gauss,
            cdim,
            aos_stride,
            not save_bwd_state,
            has_dep_split,
            has_compact_vis,
            has_radii,
            gid_slot,
        ).launch(grid=[(n_gauss + 127) // 128, 1, 1], block=[128, 1, 1], stream=stream)
        if cutlass.const_expr(split_ckpts > 0):
            _zero_i32_one_kernel(out_ckpt_cnt).launch(
                grid=[1, 1, 1], block=[1, 1, 1], stream=stream
            )
        _forward_2dgs_fused_256_kernel(
            out_packed,
            offsets,
            flatten_ids,
            backgrounds,
            masks,
            pair_count,
            tile_order,
            out_rgb,
            out_alpha,
            out_normals,
            out_distort,
            out_median,
            out_final_t,
            out_accum_wz,
            out_last_local,
            out_ckpt_cnt,
            out_ckpt_meta,
            out_ckpt_buf,
            out_tile_lseg,
            n_images,
            width,
            height,
            tiles_x,
            tiles_y,
            n_isects,
            cdim,
            has_bg,
            has_mask,
            distloss,
            has_pair_count,
            save_bwd_state,
            aos_stride,
            use_lpt,
            cull,
            compute_aux,
            compute_median,
            split_ckpts,
            split_stride,
        ).launch(grid=[n_images * tiles_x * tiles_y, 1, 1], block=[256, 1, 1], stream=stream)
    else:
        block_sz: cutlass.Constexpr = min(256, ((tile_size * tile_size + 31) // 32) * 32)
        _forward_2dgs_kernel(
            means2d,
            ray_transforms,
            colors,
            opacities,
            normals,
            offsets,
            flatten_ids,
            backgrounds,
            masks,
            pair_count,
            out_rgb,
            out_alpha,
            out_normals,
            out_distort,
            out_median,
            out_final_t,
            out_accum_wz,
            out_last_local,
            n_images,
            width,
            height,
            tile_size,
            tiles_x,
            tiles_y,
            n_isects,
            cdim,
            has_bg,
            has_mask,
            distloss,
            has_pair_count,
            save_bwd_state,
            block_sz,
        ).launch(grid=[n_images * tiles_x * tiles_y, 1, 1], block=[block_sz, 1, 1], stream=stream)
