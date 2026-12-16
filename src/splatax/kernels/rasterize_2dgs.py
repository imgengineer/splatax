# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL 2DGS tile-sorted forward & backward surfel rasterizer with AoS cp.async."""

from __future__ import annotations

import functools
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from cutlass.memory import SmemAllocator
from jax import Array

from .._constants import (
    ALPHA_THRESHOLD,
    FILTER_INV_SQUARE_2DGS,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from .._math import _normalize_backgrounds, _normalize_tile_masks
from ..pallas._vma import vary_outputs, vma_bwd, vma_fwd
from . import half2
from ._common import (
    _NEG_LOG2E,
    _cp_async_16,
    _f32_as_i32,
    _i32_as_f32,
    _ld_shared_v4_f32,
    _red_add_gpu,
    _st_global_v4_f32,
    _st_shared_v4_f32,
    _syncthreads_or,
    _warp_sum,
    _zero_vec4,
)
from .rasterize import _lpt_tile_order, _should_use_lpt

# Split-K backward for 2DGS: interior checkpoint every 256 pairs of a tile.
_BWD_SPLIT_STRIDE_2DGS = 256
_BWD_MAX_CKPTS_CAP_2DGS = 16_384
_BWD_SPLIT_MIN_ISECTS_2DGS = 16 * _BWD_SPLIT_STRIDE_2DGS


def _bwd_split_ckpts_2dgs(tile_size: int, cdim: int, use_aos: bool, n_isects: int) -> int:
    """Checkpoint slots for Split-K 2DGS backward (0 = disabled)."""
    stride = _BWD_SPLIT_STRIDE_2DGS
    if (
        stride <= 0
        or (not use_aos)
        or tile_size != 16
        or cdim > 4
        or n_isects < _BWD_SPLIT_MIN_ISECTS_2DGS
    ):
        return 0
    return min(n_isects // stride, _BWD_MAX_CKPTS_CAP_2DGS)


@cute.kernel
def _zero_i32_one_kernel(buf: cute.Tensor):
    buf[0] = cutlass.Int32(0)


def _aos_gid_slot_2dgs(cdim: int, aos_stride: int) -> int:
    """Free padding slot inside a 2DGS AoS record used to store the original surfel index."""
    return aos_stride - 1 if 15 + cdim < aos_stride else -1


def _should_use_aos_2dgs(
    tile_size: int,
    cdim: int,
    m_count: int,
    n_isects: int,
    save_bwd_state: bool,
) -> bool:
    """Gate AoS packing for 16x16 2DGS tiles with cdim <= 4."""
    return (
        tile_size == 16
        and cdim <= 4
        and m_count > 0
        and n_isects > 0
        and (save_bwd_state or n_isects >= 2 * m_count)
    )


def _use_lpt_2dgs(
    tile_size: int, n_tiles: int, cdim: int, m_count: int, n_isects: int, save_bwd_state: bool
) -> bool:
    """Longest-first tile order for the fused AoS kernels (see `_should_use_lpt`)."""
    return _should_use_aos_2dgs(
        tile_size, cdim, m_count, n_isects, save_bwd_state
    ) and _should_use_lpt(tile_size, n_tiles, n_isects)


def _tile_order_2dgs(
    off_a: Array,
    pc_a: Array,
    tile_size: int,
    n_tiles: int,
    cdim: int,
    m_count: int,
    n_isects: int,
    has_pair_count: bool,
    save_bwd_state: bool,
) -> Array:
    """`_lpt_tile_order` when `_use_lpt_2dgs`, else a one-element placeholder."""
    if _use_lpt_2dgs(tile_size, n_tiles, cdim, m_count, n_isects, save_bwd_state):
        return _lpt_tile_order(off_a, pc_a, n_isects, has_pair_count)
    return jnp.zeros((1,), dtype=jnp.int32)


@cute.jit
def _sum_4w_field(
    s_wgrad: cute.Tensor,
    w0,
    w1,
    w2,
    w3,
    f_idx: cutlass.Constexpr,
    h0,
    h1,
    h2,
    h3,
):
    """Combine 4 per-warp SMEM gradient slots for one field."""
    return (
        (s_wgrad[w0 + f_idx] if h0 != 0 else cute.Float32(0.0))
        + (s_wgrad[w1 + f_idx] if h1 != 0 else cute.Float32(0.0))
        + (s_wgrad[w2 + f_idx] if h2 != 0 else cute.Float32(0.0))
        + (s_wgrad[w3 + f_idx] if h3 != 0 else cute.Float32(0.0))
    )


@cute.jit
def _flush_4w_field(
    ptr_out,
    s_wgrad: cute.Tensor,
    w0,
    w1,
    w2,
    w3,
    f_idx: cutlass.Constexpr,
    h0,
    h1,
    h2,
    h3,
):
    """Combine 4 per-warp SMEM gradient slots for one field and emit red.gpu if nonzero."""
    v = _sum_4w_field(s_wgrad, w0, w1, w2, w3, f_idx, h0, h1, h2, h3)
    if v != 0.0:
        _red_add_gpu(ptr_out, v)


# Slack keeping `_2dgs_reaches_rect` conservative against float32 rounding (as in the Pallas
# backend): relative slack on the range of each cofactor plane, and relative and absolute slack on
# the squared-radius threshold.
_CULL2D_Z_REL = 1.0e-5
_CULL2D_S2_REL = 1.0e-4
_CULL2D_S2_ABS = 2.0e-3
# Test hook: False makes the fused kernels walk every staged surfel, as before culling.
_CULL_2DGS = True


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
def _zero_2dgs_grads_kernel(
    g_means2d: cute.Tensor,
    g_rt: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_normals: cute.Tensor,
    g_densify: cute.Tensor,
    g_dep: cute.Tensor,
    g_bg: cute.Tensor,
    n_gauss: int,
    bg_elems: int,
    col_dim: cutlass.Constexpr,
    has_dep_split: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    z = cute.Float32(0.0)
    if n_gauss > 0:
        _zero_vec4(g_means2d, n_gauss * 2, i, z)
        _zero_vec4(g_rt, n_gauss * 9, i, z)
        _zero_vec4(g_colors, n_gauss * col_dim, i, z)
        _zero_vec4(g_opacities, n_gauss, i, z)
        _zero_vec4(g_normals, n_gauss * 3, i, z)
        _zero_vec4(g_densify, n_gauss * 2, i, z)
        if cutlass.const_expr(has_dep_split):
            _zero_vec4(g_dep, n_gauss, i, z)
        elif i == 0:
            g_dep[0] = z
    if cutlass.const_expr(has_bg):
        _zero_vec4(g_bg, bg_elems, i, z)
    else:
        if i == 0:
            g_bg[0] = z


@cute.kernel
def _zero_2dgs_grads_vis_kernel(
    g_means2d: cute.Tensor,
    g_rt: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_normals: cute.Tensor,
    g_densify: cute.Tensor,
    g_dep: cute.Tensor,
    g_bg: cute.Tensor,
    radii: cute.Tensor,
    n_gauss: int,
    bg_elems: int,
    col_dim: cutlass.Constexpr,
    has_dep_split: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
):
    """Warp-gated vectorized 2DGS gradient zeroing (one warp per 32-row group).

    ``g_opacities`` is zeroed everywhere because dense opacity regularizers read every active row.
    """
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tid & 31
    grp = bidx * 8 + (tid >> 5)
    z = cute.Float32(0.0)

    if lane < 8:
        _zero_vec4(g_opacities, n_gauss, grp * 8 + lane, z)

    any_vis = False
    if cutlass.const_expr(has_vis_words):
        if grp * 32 < n_gauss:
            any_vis = radii[grp] != cutlass.Int32(0)
    else:
        row = grp * 32 + lane
        vis_l = False
        if row < n_gauss:
            vis_l = (radii[row * 2] > 0) and (radii[row * 2 + 1] > 0)
        any_vis = cute.arch.vote_any_sync(vis_l)

    if any_vis:
        # 32 rows * 9 floats = 288 floats = 72 vec4s
        k = lane
        while k < 72:
            _zero_vec4(g_rt, n_gauss * 9, grp * 72 + k, z)
            k += 32
        # 32 rows * col_dim floats = 8 * col_dim vec4s (<= 32 vec4s since col_dim <= 4)
        c_vecs: cutlass.Constexpr = 8 * col_dim
        if lane < c_vecs:
            _zero_vec4(g_colors, n_gauss * col_dim, grp * c_vecs + lane, z)
        # 32 rows * 3 floats = 96 floats = 24 vec4s
        if lane < 24:
            _zero_vec4(g_normals, n_gauss * 3, grp * 24 + lane, z)
        # 32 rows * 2 floats = 64 floats = 16 vec4s
        if lane < 16:
            _zero_vec4(g_means2d, n_gauss * 2, grp * 16 + lane, z)
            _zero_vec4(g_densify, n_gauss * 2, grp * 16 + lane, z)
        if cutlass.const_expr(has_dep_split):
            if lane < 8:
                _zero_vec4(g_dep, n_gauss, grp * 8 + lane, z)

    if bidx == 0:
        if cutlass.const_expr(has_bg):
            k_bg = tid
            while k_bg < bg_elems:
                g_bg[k_bg] = z
                k_bg += 256
        elif tid == 0:
            g_bg[0] = z
        if cutlass.const_expr(not has_dep_split):
            if tid == 0:
                g_dep[0] = z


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


@cute.kernel
def _backward_2dgs_kernel(
    means2d: cute.Tensor,
    ray_transforms: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    normals: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    accum_wz_buf: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    v_rnor: cute.Tensor,
    v_dist: cute.Tensor,
    g_means2d: cute.Tensor,
    g_rt: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_normals: cute.Tensor,
    g_densify: cute.Tensor,
    g_bg: cute.Tensor,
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
    absgrad: cutlass.Constexpr,
    block_sz: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid // 32
    n_warps = block_sz // 32

    smem = SmemAllocator()
    s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(block_sz))
    s_mx = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_my = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_rt = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz * 9))
    s_nor = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz * 3))
    cache_col = cdim <= 4
    s_col = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(block_sz * cdim if cache_col else 1)
    )
    s_wmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(max(n_warps, 1)))

    num_tiles_per_img = tiles_x * tiles_y
    img_id = tile_global // num_tiles_per_img
    tile_local = tile_global - img_id * num_tiles_per_img
    ty = tile_local // tiles_x
    tx = tile_local - ty * tiles_x

    tile_enabled = True
    if cutlass.const_expr(has_mask):
        tile_enabled = masks[tile_global] != 0

    pixels_per_tile = tile_size * tile_size
    in_tile = tid < pixels_per_tile
    if cutlass.const_expr(tile_size == 16):
        px = tx * 16 + (warp & 1) * 8 + (lane & 7)
        py = ty * 16 + (warp >> 1) * 4 + (lane >> 3)
    else:
        ly = tid // tile_size
        px = tx * tile_size + (tid - ly * tile_size)
        py = ty * tile_size + ly
    in_image = in_tile and px < width and py < height
    pix_idx = (img_id * height + py) * width + px

    start = cutlass.Int32(offsets[tile_global])
    my_last = cutlass.Int32(-1)
    T_final = cute.Float32(1.0)
    accum_wz = cute.Float32(0.0)
    v_a = cute.Float32(0.0)
    v_d = cute.Float32(0.0)
    bg_dot = cute.Float32(0.0)
    vn0 = cute.Float32(0.0)
    vn1 = cute.Float32(0.0)
    vn2 = cute.Float32(0.0)
    buf_n0 = cute.Float32(0.0)
    buf_n1 = cute.Float32(0.0)
    buf_n2 = cute.Float32(0.0)
    suf_w = cute.Float32(0.0)
    suf_wz = cute.Float32(0.0)
    buf_dist = cute.Float32(0.0)

    vr = cute.make_rmem_tensor(cdim, cutlass.Float32)
    buf = cute.make_rmem_tensor(cdim, cutlass.Float32)
    for c in cutlass.range_constexpr(cdim):
        vr[c] = cute.Float32(0.0)
        buf[c] = cute.Float32(0.0)

    if in_image:
        my_last = last_local_buf[pix_idx] if tile_enabled else cutlass.Int32(-1)
        T_final = final_t[pix_idx]
        v_a = v_alpha[pix_idx]
        if cutlass.const_expr(distloss):
            accum_wz = accum_wz_buf[pix_idx]
            v_d = v_dist[pix_idx]
        vn0 = v_rnor[pix_idx * 3]
        vn1 = v_rnor[pix_idx * 3 + 1]
        vn2 = v_rnor[pix_idx * 3 + 2]
        for c in cutlass.range_constexpr(cdim):
            g_c = v_rgb[pix_idx * cdim + c]
            vr[c] = g_c
            if cutlass.const_expr(has_bg):
                bg_dot += backgrounds[img_id * cdim + c] * g_c

    if cutlass.const_expr(has_bg):
        for c in cutlass.range_constexpr(cdim):
            bg_grad = T_final * vr[c] if in_image else cute.Float32(0.0)
            bg_grad = _warp_sum(bg_grad)
            if lane == 0 and bg_grad != 0.0:
                _red_add_gpu(g_bg.iterator + img_id * cdim + c, bg_grad)

    warp_max_last = cute.arch.warp_redux_sync(my_last, "max")
    if lane == 0:
        s_wmax[warp] = warp_max_last
    cute.arch.sync_threads()
    block_max_last = cutlass.Int32(-1)
    for w_i in cutlass.range_constexpr(n_warps):
        block_max_last = cute.max(block_max_last, s_wmax[w_i])

    T = T_final
    px_f = cute.Float32(px) + 0.5
    py_f = cute.Float32(py) + 0.5

    chunk_end = block_max_last + 1
    while chunk_end > 0:
        chunk_start = cute.max(cutlass.Int32(0), chunk_end - block_sz)
        chunk_len = chunk_end - chunk_start
        if tid < chunk_len:
            g = flatten_ids[start + chunk_start + tid]
            s_gid[tid] = g
            if g >= 0:
                s_mx[tid] = means2d[g * 2]
                s_my[tid] = means2d[g * 2 + 1]
                s_op[tid] = opacities[g]
                gm_b = g * 9
                sm_b = tid * 9
                for m_i in cutlass.range_constexpr(9):
                    s_rt[sm_b + m_i] = ray_transforms[gm_b + m_i]
                s_nor[tid * 3] = normals[g * 3]
                s_nor[tid * 3 + 1] = normals[g * 3 + 1]
                s_nor[tid * 3 + 2] = normals[g * 3 + 2]
                if cutlass.const_expr(cache_col):
                    gc_b = g * cdim
                    sc_b = tid * cdim
                    for c in cutlass.range_constexpr(cdim):
                        s_col[sc_b + c] = colors[gc_b + c]
        cute.arch.sync_threads()

        if chunk_start <= warp_max_last:
            k = cute.min(chunk_len - 1, warp_max_last - chunk_start)
            while k >= 0:
                step = chunk_start + k
                g = s_gid[k]
                hit = False
                use_3d = False
                inv_zz = cute.Float32(0.0)
                u = cute.Float32(0.0)
                v = cute.Float32(0.0)
                dx = cute.Float32(0.0)
                dy = cute.Float32(0.0)
                hu0 = cute.Float32(0.0)
                hu1 = cute.Float32(0.0)
                hu2 = cute.Float32(0.0)
                hv0 = cute.Float32(0.0)
                hv1 = cute.Float32(0.0)
                hv2 = cute.Float32(0.0)
                m20 = cute.Float32(0.0)
                m21 = cute.Float32(0.0)
                m22 = cute.Float32(0.0)
                vis = cute.Float32(0.0)
                raw_alpha = cute.Float32(0.0)
                alpha = cute.Float32(0.0)

                if g >= 0 and in_image and step <= my_last:
                    sm_b = k * 9
                    m00 = s_rt[sm_b]
                    m01 = s_rt[sm_b + 1]
                    m02 = s_rt[sm_b + 2]
                    m10 = s_rt[sm_b + 3]
                    m11 = s_rt[sm_b + 4]
                    m12 = s_rt[sm_b + 5]
                    m20 = s_rt[sm_b + 6]
                    m21 = s_rt[sm_b + 7]
                    m22 = s_rt[sm_b + 8]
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
                        dx = s_mx[k] - px_f
                        dy = s_my[k] - py_f
                        gw_2d = cute.Float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                        use_3d = gw_3d <= gw_2d
                        sigma = cute.Float32(0.5) * (gw_3d if use_3d else gw_2d)
                        if sigma >= cute.Float32(0.0):
                            vis = cute.exp2(cute.Float32(_NEG_LOG2E) * sigma)
                            raw_alpha = s_op[k] * vis
                            alpha = cute.min(cute.Float32(MAX_ALPHA), raw_alpha)
                            if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                hit = True

                # Skip all 20 warp shuffles & 20 atomics if 0 of 32 lanes hit g!
                if cute.arch.vote_any_sync(hit):
                    g_mx = cute.Float32(0.0)
                    g_my = cute.Float32(0.0)
                    g_dx = cute.Float32(0.0)
                    g_dy = cute.Float32(0.0)
                    g_op = cute.Float32(0.0)
                    gn0 = cute.Float32(0.0)
                    gn1 = cute.Float32(0.0)
                    gn2 = cute.Float32(0.0)
                    gm = cute.make_rmem_tensor(9, cutlass.Float32)
                    for m_i in cutlass.range_constexpr(9):
                        gm[m_i] = cute.Float32(0.0)
                    gc_local = cute.make_rmem_tensor(cdim, cutlass.Float32)
                    for c in cutlass.range_constexpr(cdim):
                        gc_local[c] = cute.Float32(0.0)

                    if hit:
                        ra = cute.arch.rcp_approx(
                            cute.max(cute.Float32(MIN_ONE_MINUS_ALPHA), cute.Float32(1.0) - alpha)
                        )
                        T_b = T * ra
                        fac = alpha * T_b
                        va_term = T_final * ra * (v_a - bg_dot)
                        z_g = cute.Float32(0.0)
                        if cutlass.const_expr(cache_col):
                            sc_b = k * cdim
                            for c in cutlass.range_constexpr(cdim):
                                col_c = s_col[sc_b + c]
                                gc_local[c] = fac * vr[c]
                                va_term += (col_c * T_b - buf[c] * ra) * vr[c]
                                buf[c] += col_c * fac
                                if cutlass.const_expr(c == cdim - 1):
                                    z_g = col_c
                        else:
                            gc_b = g * cdim
                            for c in cutlass.range_constexpr(cdim):
                                col_c = colors[gc_b + c]
                                gc_local[c] = fac * vr[c]
                                va_term += (col_c * T_b - buf[c] * ra) * vr[c]
                                buf[c] += col_c * fac
                                if cutlass.const_expr(c == cdim - 1):
                                    z_g = col_c

                        nor0 = s_nor[k * 3]
                        nor1 = s_nor[k * 3 + 1]
                        nor2 = s_nor[k * 3 + 2]
                        gn0 = fac * vn0
                        gn1 = fac * vn1
                        gn2 = fac * vn2
                        va_term += (
                            (nor0 * T_b - buf_n0 * ra) * vn0
                            + (nor1 * T_b - buf_n1 * ra) * vn1
                            + (nor2 * T_b - buf_n2 * ra) * vn2
                        )
                        buf_n0 += nor0 * fac
                        buf_n1 += nor1 * fac
                        buf_n2 += nor2 * fac

                        if cutlass.const_expr(distloss):
                            pref_w = cute.Float32(1.0) - T_b
                            pref_wz = accum_wz - suf_wz - fac * z_g
                            dD_dw = cute.Float32(2.0) * (
                                z_g * pref_w - pref_wz + suf_wz - z_g * suf_w
                            )
                            dD_dz = cute.Float32(2.0) * fac * (pref_w - suf_w)
                            va_term += v_d * (T_b * dD_dw - ra * buf_dist)
                            gc_local[cdim - 1] = gc_local[cdim - 1] + v_d * dD_dz
                            suf_w += fac
                            suf_wz += fac * z_g
                            buf_dist += fac * dD_dw

                        T = T_b
                        if raw_alpha <= cute.Float32(MAX_ALPHA):
                            g_op = vis * va_term
                            v_sigma = -raw_alpha * va_term
                            if use_3d:
                                v_u = v_sigma * u
                                v_v = v_sigma * v
                                v_zx = v_u * inv_zz
                                v_zy = v_v * inv_zz
                                v_zz = -(v_u * u + v_v * v) * inv_zz
                                v_hu0 = hv1 * v_zz - hv2 * v_zy
                                v_hu1 = hv2 * v_zx - hv0 * v_zz
                                v_hu2 = hv0 * v_zy - hv1 * v_zx
                                v_hv0 = v_zy * hu2 - v_zz * hu1
                                v_hv1 = v_zz * hu0 - v_zx * hu2
                                v_hv2 = v_zx * hu1 - v_zy * hu0
                                gm[0] = -v_hu0
                                gm[1] = -v_hu1
                                gm[2] = -v_hu2
                                gm[3] = -v_hv0
                                gm[4] = -v_hv1
                                gm[5] = -v_hv2
                                gm[6] = px_f * v_hu0 + py_f * v_hv0
                                gm[7] = px_f * v_hu1 + py_f * v_hv1
                                gm[8] = px_f * v_hu2 + py_f * v_hv2
                                v_px = v_hu0 * m20 + v_hu1 * m21 + v_hu2 * m22
                                v_py = v_hv0 * m20 + v_hv1 * m21 + v_hv2 * m22
                                g_dx = -v_px
                                g_dy = -v_py
                            else:
                                g_mx = v_sigma * cute.Float32(FILTER_INV_SQUARE_2DGS) * dx
                                g_my = v_sigma * cute.Float32(FILTER_INV_SQUARE_2DGS) * dy
                                g_dx = g_mx
                                g_dy = g_my
                            if cutlass.const_expr(absgrad):
                                g_dx = cute.abs(g_dx)
                                g_dy = cute.abs(g_dy)

                    g_mx = _warp_sum(g_mx)
                    g_my = _warp_sum(g_my)
                    g_dx = _warp_sum(g_dx)
                    g_dy = _warp_sum(g_dy)
                    g_op = _warp_sum(g_op)
                    gn0 = _warp_sum(gn0)
                    gn1 = _warp_sum(gn1)
                    gn2 = _warp_sum(gn2)
                    for m_i in cutlass.range_constexpr(9):
                        gm[m_i] = _warp_sum(gm[m_i])
                    for c in cutlass.range_constexpr(cdim):
                        gc_local[c] = _warp_sum(gc_local[c])
                    if lane == 0:
                        if g_mx != 0.0:
                            _red_add_gpu(g_means2d.iterator + g * 2, g_mx)
                        if g_my != 0.0:
                            _red_add_gpu(g_means2d.iterator + g * 2 + 1, g_my)
                        if g_dx != 0.0:
                            _red_add_gpu(g_densify.iterator + g * 2, g_dx)
                        if g_dy != 0.0:
                            _red_add_gpu(g_densify.iterator + g * 2 + 1, g_dy)
                        if g_op != 0.0:
                            _red_add_gpu(g_opacities.iterator + g, g_op)
                        if gn0 != 0.0:
                            _red_add_gpu(g_normals.iterator + g * 3, gn0)
                        if gn1 != 0.0:
                            _red_add_gpu(g_normals.iterator + g * 3 + 1, gn1)
                        if gn2 != 0.0:
                            _red_add_gpu(g_normals.iterator + g * 3 + 2, gn2)
                        for m_i in cutlass.range_constexpr(9):
                            if gm[m_i] != 0.0:
                                _red_add_gpu(g_rt.iterator + g * 9 + m_i, gm[m_i])
                        for c in cutlass.range_constexpr(cdim):
                            if gc_local[c] != 0.0:
                                _red_add_gpu(g_colors.iterator + g * cdim + c, gc_local[c])
                k -= 1

        cute.arch.sync_threads()
        chunk_end = chunk_start


@cute.kernel
def _backward_2dgs_fused_kernel(
    packed_attrs: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    accum_wz_buf: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    v_rnor: cute.Tensor,
    v_dist: cute.Tensor,
    tile_order: cute.Tensor,
    ckpt_cnt: cute.Tensor,
    ckpt_meta: cute.Tensor,
    ckpt_buf: cute.Tensor,
    tile_lseg: cute.Tensor,
    rgb_out: cute.Tensor,
    nor_out: cute.Tensor,
    dist_out: cute.Tensor,
    g_means2d: cute.Tensor,
    g_rt: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_normals: cute.Tensor,
    g_densify: cute.Tensor,
    g_dep: cute.Tensor,
    g_bg: cute.Tensor,
    n_images: int,
    width: int,
    height: int,
    tiles_x: int,
    tiles_y: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    distloss: cutlass.Constexpr,
    absgrad: cutlass.Constexpr,
    aos_stride: cutlass.Constexpr,
    has_normal_grad: cutlass.Constexpr = True,
    has_alpha_grad: cutlass.Constexpr = True,
    use_lpt: cutlass.Constexpr = False,
    cull: cutlass.Constexpr = True,
    has_compact_vis: cutlass.Constexpr = False,
    gid_slot: cutlass.Constexpr = -1,
    has_dep_split: cutlass.Constexpr = False,
    split_ckpts: cutlass.Constexpr = 0,
    split_stride: cutlass.Constexpr = _BWD_SPLIT_STRIDE_2DGS,
    ckpt_has_nor: cutlass.Constexpr = True,
    ckpt_has_dist: cutlass.Constexpr = False,
):
    """4-warp 2-pixel/lane 16x16 2DGS bwd: 256-row Split-K + scalar back-dot + v4 SMEM cofactors."""
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5
    n_tiles = n_images * tiles_x * tiles_y

    tile_global = bid
    is_tile_blk = True
    seg_lo = cutlass.Int32(0)
    seg_hi = cutlass.Int32(1 << 30)
    ck_slot = cutlass.Int32(-1)
    skip_blk = False
    if cutlass.const_expr(split_ckpts > 0):
        is_tile_blk = bid < n_tiles
        if is_tile_blk:
            if cutlass.const_expr(use_lpt):
                tile_global = cutlass.Int32(tile_order[bid])
            seg_lo = cutlass.Int32(tile_lseg[tile_global])
        else:
            ci = bid - n_tiles
            if ci < cute.min(cutlass.Int32(ckpt_cnt[0]), cutlass.Int32(split_ckpts)):
                tile_global = cutlass.Int32(ckpt_meta[ci * 2])
                seg_hi = cutlass.Int32(ckpt_meta[ci * 2 + 1])
                seg_lo = seg_hi - split_stride
                ck_slot = ci
            else:
                skip_blk = True
    elif cutlass.const_expr(use_lpt):
        tile_global = cutlass.Int32(tile_order[bid])

    chunk_sz: cutlass.Constexpr = 32
    cof_stride: cutlass.Constexpr = 12
    n_vecs: cutlass.Constexpr = aos_stride // 4
    n_ck_ch: cutlass.Constexpr = 1 + cdim + (3 if ckpt_has_nor else 0) + (1 if ckpt_has_dist else 0)
    # Core fields: [g_mx, g_my, g_op, gm[0..8], gc[0..cdim-1]] = 12 + cdim
    dx_off: cutlass.Constexpr = 12 + cdim
    nor_off: cutlass.Constexpr = dx_off + (2 if absgrad else 0)
    n_fields: cutlass.Constexpr = nor_off + (3 if has_normal_grad else 0)
    wgrad_stride: cutlass.Constexpr = n_fields | 1
    need_tf_vabg: cutlass.Constexpr = has_bg or has_alpha_grad

    smem = SmemAllocator()
    s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * chunk_sz), byte_alignment=16)
    s_aos = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(2 * chunk_sz * aos_stride), byte_alignment=16
    )
    s_cof = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(chunk_sz * cof_stride), byte_alignment=16
    )
    s_wgrad = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(4 * chunk_sz * wgrad_stride), byte_alignment=16
    )
    s_whit_mask = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(4), byte_alignment=16)
    s_wmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4), byte_alignment=16)
    # Block/warp metadata in SMEM to keep live register pressure low across the inner loop.
    s_bmeta_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout(16), byte_alignment=16)
    s_bmeta_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), byte_alignment=16)
    s_tfva = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(256 if need_tf_vabg else 1), byte_alignment=16
    )

    if not skip_blk:
        num_tiles_per_img = tiles_x * tiles_y
        img_id = tile_global // num_tiles_per_img
        tile_local = tile_global - img_id * num_tiles_per_img
        ty = tile_local // tiles_x
        tx = tile_local - ty * tiles_x

        tile_enabled = True
        if cutlass.const_expr(has_mask):
            tile_enabled = masks[tile_global] != 0

        start = cutlass.Int32(offsets[tile_global])
        wx_base = tx * 16 + (warp & 1) * 8
        wy_base = ty * 16 + (warp >> 1) * 8
        if tid == 0:
            s_bmeta_i[0] = start
            s_bmeta_i[1] = seg_lo
        if lane == 0:
            s_bmeta_f[warp] = cute.Float32(wx_base) + cute.Float32(4.0)
            s_bmeta_f[4 + warp] = cute.Float32(wy_base) + cute.Float32(4.0)

        bg_sz: cutlass.Constexpr = cdim if has_bg else 1
        bg_reg = cute.make_rmem_tensor(bg_sz, cutlass.Float32)
        bg_acc = cute.make_rmem_tensor(bg_sz, cutlass.Float32)
        if cutlass.const_expr(has_bg):
            for c in cutlass.range_constexpr(cdim):
                bg_reg[c] = backgrounds[img_id * cdim + c]
                bg_acc[c] = cute.Float32(0.0)

        px = wx_base + (lane & 7)
        py0 = wy_base + (lane >> 3) * 2
        px_f = cute.Float32(px) + cute.Float32(0.5)
        py0_f = cute.Float32(py0) + cute.Float32(0.5)

        last_a = cute.make_rmem_tensor(2, cutlass.Int32)
        T_a = cute.make_rmem_tensor(2, cutlass.Float32)
        # Collapsed scalar dot(v_rgb, behind_rgb) + dot(v_nor, behind_nor) per pixel (-12 live regs).
        bs_a = cute.make_rmem_tensor(2, cutlass.Float32)
        n_sz: cutlass.Constexpr = 2 if has_normal_grad else 1
        vn0_a = cute.make_rmem_tensor(n_sz, cutlass.Float32)
        vn1_a = cute.make_rmem_tensor(n_sz, cutlass.Float32)
        vn2_a = cute.make_rmem_tensor(n_sz, cutlass.Float32)
        vr = cute.make_rmem_tensor((2, cdim), cutlass.Float32)
        d_sz: cutlass.Constexpr = 2 if distloss else 1
        awz_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)
        vd_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)
        sw_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)
        swz_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)
        bd_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)

        my_max = cutlass.Int32(-1)
        for p in cutlass.range_constexpr(2):
            py = py0 + p
            bs_a[p] = cute.Float32(0.0)
            if cutlass.const_expr(distloss):
                sw_a[p] = cute.Float32(0.0)
                swz_a[p] = cute.Float32(0.0)
                bd_a[p] = cute.Float32(0.0)
            if px < width and py < height:
                pix_idx = (img_id * height + py) * width + px
                raw_ll = last_local_buf[pix_idx] if tile_enabled else cutlass.Int32(-1)
                tf = final_t[pix_idx]
                T_a[p] = tf
                cot_mag = cute.Float32(0.0)
                if cutlass.const_expr(has_normal_grad):
                    vn0_v = v_rnor[pix_idx * 3]
                    vn1_v = v_rnor[pix_idx * 3 + 1]
                    vn2_v = v_rnor[pix_idx * 3 + 2]
                    vn0_a[p] = vn0_v
                    vn1_a[p] = vn1_v
                    vn2_a[p] = vn2_v
                    cot_mag = cot_mag + cute.abs(vn0_v) + cute.abs(vn1_v) + cute.abs(vn2_v)
                bg_dot = cute.Float32(0.0)
                for c in cutlass.range_constexpr(cdim):
                    g_c = v_rgb[pix_idx * cdim + c]
                    vr[p, c] = g_c
                    cot_mag = cot_mag + cute.abs(g_c)
                    if cutlass.const_expr(has_bg):
                        bg_dot = bg_dot + bg_reg[c] * g_c
                        if is_tile_blk:
                            bg_acc[c] = bg_acc[c] + tf * g_c
                if cutlass.const_expr(has_alpha_grad):
                    va_v = v_alpha[pix_idx]
                    cot_mag = cot_mag + cute.abs(va_v)
                    s_tfva[p * 128 + tid] = tf * (va_v - bg_dot)
                elif cutlass.const_expr(has_bg):
                    s_tfva[p * 128 + tid] = -tf * bg_dot
                if cutlass.const_expr(distloss):
                    awz_a[p] = accum_wz_buf[pix_idx]
                    vd_v = v_dist[pix_idx]
                    vd_a[p] = vd_v
                    cot_mag = cot_mag + cute.abs(vd_v)
                if cot_mag == cute.Float32(0.0):
                    raw_ll = cutlass.Int32(-1)
                if cutlass.const_expr(split_ckpts > 0):
                    if raw_ll < seg_lo:
                        last_a[p] = cutlass.Int32(-1)
                    elif ck_slot >= 0 and raw_ll >= seg_hi:
                        lpix = (py - ty * 16) * 16 + (px - tx * 16)
                        ck_base = ck_slot * (n_ck_ch * 256) + lpix
                        ck_t = ckpt_buf[ck_base]
                        T_a[p] = ck_t
                        ib_s = cute.Float32(0.0)
                        pwz = cute.Float32(0.0)
                        for c in cutlass.range_constexpr(cdim):
                            out_c = rgb_out[pix_idx * cdim + c]
                            if cutlass.const_expr(has_bg):
                                out_c = out_c - tf * bg_reg[c]
                            ck_c = ckpt_buf[ck_base + (1 + c) * 256]
                            ib_s = ib_s + (out_c - ck_c) * vr[p, c]
                            if cutlass.const_expr(distloss and c == cdim - 1):
                                pwz = ck_c
                        if cutlass.const_expr(has_normal_grad and ckpt_has_nor):
                            ib_s = (
                                ib_s
                                + (nor_out[pix_idx * 3] - ckpt_buf[ck_base + (1 + cdim) * 256])
                                * vn0_a[p]
                                + (nor_out[pix_idx * 3 + 1] - ckpt_buf[ck_base + (2 + cdim) * 256])
                                * vn1_a[p]
                                + (nor_out[pix_idx * 3 + 2] - ckpt_buf[ck_base + (3 + cdim) * 256])
                                * vn2_a[p]
                            )
                        bs_a[p] = ib_s
                        if cutlass.const_expr(distloss and ckpt_has_dist):
                            ck_dist = ckpt_buf[ck_base + (n_ck_ch - 1) * 256]
                            isw = ck_t - tf
                            iswz = awz_a[p] - pwz
                            pw = cute.Float32(1.0) - ck_t
                            cross = pw * iswz - pwz * isw
                            od = dist_out[pix_idx]
                            sw_a[p] = isw
                            swz_a[p] = iswz
                            bd_a[p] = cute.Float32(2.0) * ((od - ck_dist) - cross)
                        last_a[p] = seg_hi - cutlass.Int32(1)
                    else:
                        last_a[p] = raw_ll
                else:
                    last_a[p] = raw_ll
                my_max = cute.max(my_max, last_a[p])
            else:
                last_a[p] = cutlass.Int32(-1)
                T_a[p] = cute.Float32(1.0)
                if cutlass.const_expr(need_tf_vabg):
                    s_tfva[p * 128 + tid] = cute.Float32(0.0)
                if cutlass.const_expr(has_normal_grad):
                    vn0_a[p] = cute.Float32(0.0)
                    vn1_a[p] = cute.Float32(0.0)
                    vn2_a[p] = cute.Float32(0.0)
                for c in cutlass.range_constexpr(cdim):
                    vr[p, c] = cute.Float32(0.0)
                if cutlass.const_expr(distloss):
                    awz_a[p] = cute.Float32(0.0)
                    vd_a[p] = cute.Float32(0.0)

        if cutlass.const_expr(has_bg):
            if is_tile_blk:
                for c in cutlass.range_constexpr(cdim):
                    bg_grad = _warp_sum(bg_acc[c])
                    if lane == 0 and bg_grad != 0.0:
                        _red_add_gpu(g_bg.iterator + img_id * cdim + c, bg_grad)

        warp_max = cute.arch.warp_redux_sync(my_max, "max")
        top_max = cute.arch.warp_redux_sync(
            cutlass.select_(lane < 16, my_max, cutlass.Int32(-1)), "max"
        )
        bot_max = cute.arch.warp_redux_sync(
            cutlass.select_(lane >= 16, my_max, cutlass.Int32(-1)), "max"
        )
        if lane == 0:
            s_wmax[warp] = warp_max
            s_bmeta_i[4 + warp] = top_max
            s_bmeta_i[8 + warp] = bot_max
            s_bmeta_i[12 + warp] = warp_max
        cute.arch.sync_threads()
        block_max = cute.max(cute.max(s_wmax[0], s_wmax[1]), cute.max(s_wmax[2], s_wmax[3]))

        gc_local = cute.make_rmem_tensor(cdim, cutlass.Float32)
        gm = cute.make_rmem_tensor(9, cutlass.Float32)

        chunk_end = block_max + 1
        if chunk_end > s_bmeta_i[1]:
            cur = cutlass.Int32(0)
            chunk_start = cute.max(s_bmeta_i[1], chunk_end - chunk_sz)
            chunk_len = chunk_end - chunk_start

            if lane < chunk_len:
                g0 = flatten_ids[s_bmeta_i[0] + chunk_start + lane]
                if warp == 0:
                    s_gid[lane] = g0
                if g0 >= 0:
                    sm0 = lane * aos_stride
                    gm0 = g0 * aos_stride
                    _cp_async_16(
                        s_aos.iterator + sm0 + warp * 4,
                        packed_attrs.iterator + gm0 + warp * 4,
                    )
                    if cutlass.const_expr(n_vecs > 4):
                        if warp == 0:
                            _cp_async_16(
                                s_aos.iterator + sm0 + 16,
                                packed_attrs.iterator + gm0 + 16,
                            )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            while chunk_end > s_bmeta_i[1]:
                nxt = cutlass.Int32(1) - cur
                cur_off = cur * chunk_sz
                seg_lo_w = s_bmeta_i[1]
                next_end = chunk_start
                has_next = next_end > seg_lo_w
                next_start = cute.max(seg_lo_w, next_end - chunk_sz) if has_next else seg_lo_w
                next_len = next_end - next_start if has_next else cutlass.Int32(0)

                # Single cofactor compute site at loop top (overlaps Warp 0 with prev flush).
                if tid < chunk_len:
                    if s_gid[cur_off + tid] >= 0:
                        _compute_cofactors_to_smem_v4(
                            s_aos, (cur_off + tid) * aos_stride, s_cof, tid * cof_stride
                        )
                cute.arch.sync_threads()

                if has_next:
                    nxt_off = nxt * chunk_sz
                    if lane < next_len:
                        g_n = flatten_ids[s_bmeta_i[0] + next_start + lane]
                        if warp == 0:
                            s_gid[nxt_off + lane] = g_n
                        if g_n >= 0:
                            sm_n = (nxt_off + lane) * aos_stride
                            gm_n = g_n * aos_stride
                            _cp_async_16(
                                s_aos.iterator + sm_n + warp * 4,
                                packed_attrs.iterator + gm_n + warp * 4,
                            )
                            if cutlass.const_expr(n_vecs > 4):
                                if warp == 0:
                                    _cp_async_16(
                                        s_aos.iterator + sm_n + 16,
                                        packed_attrs.iterator + gm_n + 16,
                                    )
                    cute.arch.cp_async_commit_group()

                warp_hit_mask = cutlass.Uint32(0)
                w_max_c = s_bmeta_i[12 + warp]
                if chunk_start <= w_max_c:
                    step_l = chunk_start + lane
                    hit_t = False
                    hit_b = False
                    t_max_c = s_bmeta_i[4 + warp]
                    b_max_c = s_bmeta_i[8 + warp]
                    if lane < chunk_len and step_l <= w_max_c:
                        if s_gid[cur_off + lane] >= 0:
                            if cutlass.const_expr(cull):
                                sj = (cur_off + lane) * aos_stride
                                cj = lane * cof_stride
                                jc00, jc01, jc02, jc10 = _ld_shared_v4_f32(s_cof.iterator + cj)
                                jc11, jc12, jc20, jc21 = _ld_shared_v4_f32(s_cof.iterator + cj + 4)
                                jc22 = s_cof[cj + 8]
                                _, jmx, jmy, jop = _ld_shared_v4_f32(s_aos.iterator + sj + 8)
                                rcx = s_bmeta_f[warp]
                                rcy = s_bmeta_f[4 + warp]
                                hit_t = step_l <= t_max_c and _2dgs_reaches_rect_vals(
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
                                    rcx,
                                    rcy - cute.Float32(2.0),
                                    3.5,
                                    1.5,
                                )
                                hit_b = step_l <= b_max_c and _2dgs_reaches_rect_vals(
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
                                    rcx,
                                    rcy + cute.Float32(2.0),
                                    3.5,
                                    1.5,
                                )
                            else:
                                hit_t = step_l <= t_max_c
                                hit_b = step_l <= b_max_c
                    live_t = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_t))
                    live_b = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_b))
                    mine = cutlass.select_(lane >= 16, live_b, live_t)
                    live = live_t | live_b
                    while live != cutlass.Uint32(0):
                        k = cutlass.Int32(31) - cutlass.Int32(cute.arch.clz(live))
                        bit_k = cutlass.Uint32(1) << cutlass.Uint32(k)
                        live = live ^ bit_k
                        step = chunk_start + k
                        for c in cutlass.range_constexpr(cdim):
                            gc_local[c] = cute.Float32(0.0)
                        for m_i in cutlass.range_constexpr(9):
                            gm[m_i] = cute.Float32(0.0)
                        g_mx = cute.Float32(0.0)
                        g_my = cute.Float32(0.0)
                        g_dx = cute.Float32(0.0)
                        g_dy = cute.Float32(0.0)
                        g_op = cute.Float32(0.0)
                        gn0 = cute.Float32(0.0)
                        gn1 = cute.Float32(0.0)
                        gn2 = cute.Float32(0.0)
                        any_p = False

                        if (mine & bit_k) != cutlass.Uint32(0) and (
                            step <= last_a[0] or step <= last_a[1]
                        ):
                            sb = (cur_off + k) * aos_stride
                            cb = k * cof_stride
                            c00, c01, c02, c10 = _ld_shared_v4_f32(s_cof.iterator + cb)
                            c11, c12, c20, c21 = _ld_shared_v4_f32(s_cof.iterator + cb + 4)
                            c22 = s_cof[cb + 8]
                            _, mx, my, op = _ld_shared_v4_f32(s_aos.iterator + sb + 8)
                            dx = mx - px_f
                            dx2 = dx * dx
                            dy0 = my - py0_f

                            zx0 = c00 + dx * c10 - dy0 * c20
                            zy0 = c01 + dx * c11 - dy0 * c21
                            zz0 = c02 + dx * c12 - dy0 * c22

                            for p in cutlass.range_constexpr(2):
                                if step <= last_a[p]:
                                    py_f = py0_f + cute.Float32(float(p))
                                    zx = zx0 if cutlass.const_expr(p == 0) else (zx0 + c20)
                                    zy = zy0 if cutlass.const_expr(p == 0) else (zy0 + c21)
                                    zz = zz0 if cutlass.const_expr(p == 0) else (zz0 + c22)
                                    if cute.abs(zz) > cute.Float32(1e-12):
                                        inv_zz = cute.arch.rcp_approx(zz)
                                        u = zx * inv_zz
                                        v = zy * inv_zz
                                        gw_3d = u * u + v * v
                                        dy = (
                                            dy0
                                            if cutlass.const_expr(p == 0)
                                            else (dy0 - cute.Float32(1.0))
                                        )
                                        gw_2d = cute.Float32(FILTER_INV_SQUARE_2DGS) * (
                                            dx2 + dy * dy
                                        )
                                        use_3d = gw_3d <= gw_2d
                                        sigma = cute.Float32(0.5) * (gw_3d if use_3d else gw_2d)
                                        if sigma >= cute.Float32(0.0):
                                            vis = cute.exp2(cute.Float32(_NEG_LOG2E) * sigma)
                                            raw_a = op * vis
                                            alpha = cute.arch.fmin(cute.Float32(MAX_ALPHA), raw_a)
                                            if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                                any_p = True
                                                ra = cute.arch.rcp_approx(
                                                    cute.arch.fmax(
                                                        cute.Float32(MIN_ONE_MINUS_ALPHA),
                                                        cute.Float32(1.0) - alpha,
                                                    )
                                                )
                                                T_b = T_a[p] * ra
                                                T_a[p] = T_b
                                                fac = alpha * T_b
                                                va_term = (
                                                    s_tfva[p * 128 + tid] * ra
                                                    if cutlass.const_expr(need_tf_vabg)
                                                    else cute.Float32(0.0)
                                                )
                                                nor0, nor1, nor2, cc0 = _ld_shared_v4_f32(
                                                    s_aos.iterator + sb + 12
                                                )
                                                dot_c = cc0 * vr[p, 0]
                                                gc_local[0] = gc_local[0] + fac * vr[p, 0]
                                                z_g = cc0
                                                for c in cutlass.range_constexpr(1, cdim):
                                                    cc = s_aos[sb + 15 + c]
                                                    vc = vr[p, c]
                                                    gc_local[c] = gc_local[c] + fac * vc
                                                    dot_c = dot_c + cc * vc
                                                    if cutlass.const_expr(c == cdim - 1):
                                                        z_g = cc
                                                if cutlass.const_expr(has_normal_grad):
                                                    vn0 = vn0_a[p]
                                                    vn1 = vn1_a[p]
                                                    vn2 = vn2_a[p]
                                                    gn0 = gn0 + fac * vn0
                                                    gn1 = gn1 + fac * vn1
                                                    gn2 = gn2 + fac * vn2
                                                    dot_c = (
                                                        dot_c + nor0 * vn0 + nor1 * vn1 + nor2 * vn2
                                                    )
                                                va_term = va_term + (dot_c * T_b - bs_a[p] * ra)
                                                bs_a[p] = bs_a[p] + dot_c * fac

                                                if cutlass.const_expr(distloss):
                                                    pref_w = cute.Float32(1.0) - T_b
                                                    pref_wz = awz_a[p] - swz_a[p] - fac * z_g
                                                    dD_dw = cute.Float32(2.0) * (
                                                        z_g * pref_w
                                                        - pref_wz
                                                        + swz_a[p]
                                                        - z_g * sw_a[p]
                                                    )
                                                    dD_dz = (
                                                        cute.Float32(2.0) * fac * (pref_w - sw_a[p])
                                                    )
                                                    va_term = va_term + vd_a[p] * (
                                                        T_b * dD_dw - ra * bd_a[p]
                                                    )
                                                    gc_local[cdim - 1] = (
                                                        gc_local[cdim - 1] + vd_a[p] * dD_dz
                                                    )
                                                    sw_a[p] = sw_a[p] + fac
                                                    swz_a[p] = swz_a[p] + fac * z_g
                                                    bd_a[p] = bd_a[p] + fac * dD_dw

                                                if raw_a <= cute.Float32(MAX_ALPHA):
                                                    g_op = g_op + vis * va_term
                                                    v_sigma = -raw_a * va_term
                                                    if use_3d:
                                                        m00, m01, m02, m10 = _ld_shared_v4_f32(
                                                            s_aos.iterator + sb
                                                        )
                                                        m11, m12, m20, m21 = _ld_shared_v4_f32(
                                                            s_aos.iterator + sb + 4
                                                        )
                                                        m22 = s_aos[sb + 8]
                                                        hu0 = px_f * m20 - m00
                                                        hu1 = px_f * m21 - m01
                                                        hu2 = px_f * m22 - m02
                                                        hv0 = py_f * m20 - m10
                                                        hv1 = py_f * m21 - m11
                                                        hv2 = py_f * m22 - m12
                                                        v_u = v_sigma * u
                                                        v_v = v_sigma * v
                                                        v_zx = v_u * inv_zz
                                                        v_zy = v_v * inv_zz
                                                        v_zz = -(v_u * u + v_v * v) * inv_zz
                                                        v_hu0 = hv1 * v_zz - hv2 * v_zy
                                                        v_hu1 = hv2 * v_zx - hv0 * v_zz
                                                        v_hu2 = hv0 * v_zy - hv1 * v_zx
                                                        v_hv0 = v_zy * hu2 - v_zz * hu1
                                                        v_hv1 = v_zz * hu0 - v_zx * hu2
                                                        v_hv2 = v_zx * hu1 - v_zy * hu0
                                                        gm[0] = gm[0] - v_hu0
                                                        gm[1] = gm[1] - v_hu1
                                                        gm[2] = gm[2] - v_hu2
                                                        gm[3] = gm[3] - v_hv0
                                                        gm[4] = gm[4] - v_hv1
                                                        gm[5] = gm[5] - v_hv2
                                                        gm[6] = gm[6] + px_f * v_hu0 + py_f * v_hv0
                                                        gm[7] = gm[7] + px_f * v_hu1 + py_f * v_hv1
                                                        gm[8] = gm[8] + px_f * v_hu2 + py_f * v_hv2
                                                        if cutlass.const_expr(absgrad):
                                                            pdx = -(
                                                                v_hu0 * m20
                                                                + v_hu1 * m21
                                                                + v_hu2 * m22
                                                            )
                                                            pdy = -(
                                                                v_hv0 * m20
                                                                + v_hv1 * m21
                                                                + v_hv2 * m22
                                                            )
                                                            g_dx = g_dx + cute.abs(pdx)
                                                            g_dy = g_dy + cute.abs(pdy)
                                                    else:
                                                        pmx = (
                                                            v_sigma
                                                            * cute.Float32(FILTER_INV_SQUARE_2DGS)
                                                            * dx
                                                        )
                                                        pmy = (
                                                            v_sigma
                                                            * cute.Float32(FILTER_INV_SQUARE_2DGS)
                                                            * dy
                                                        )
                                                        g_mx = g_mx + pmx
                                                        g_my = g_my + pmy
                                                        if cutlass.const_expr(absgrad):
                                                            g_dx = g_dx + cute.abs(pmx)
                                                            g_dy = g_dy + cute.abs(pmy)

                        if cute.arch.vote_any_sync(any_p):
                            warp_hit_mask = warp_hit_mask | bit_k
                            all_vals = [
                                g_mx,
                                g_my,
                                g_op,
                                gm[0],
                                gm[1],
                                gm[2],
                                gm[3],
                                gm[4],
                                gm[5],
                                gm[6],
                                gm[7],
                                gm[8],
                            ]
                            for c in cutlass.range_constexpr(cdim):
                                all_vals.append(gc_local[c])
                            if cutlass.const_expr(absgrad):
                                all_vals.append(g_dx)
                                all_vals.append(g_dy)
                            if cutlass.const_expr(has_normal_grad):
                                all_vals.append(gn0)
                                all_vals.append(gn1)
                                all_vals.append(gn2)

                            vals_a = all_vals[:16]
                            for _ in cutlass.range_constexpr(len(vals_a), 16):
                                vals_a.append(cute.Float32(0.0))
                            red_a = half2.warp_sums(vals_a, lane)

                            wslot = warp * chunk_sz + k
                            if (lane & 1) == 0:
                                f_a = lane >> 1
                                if f_a < n_fields:
                                    s_wgrad[wslot * wgrad_stride + f_a] = red_a

                            if cutlass.const_expr(n_fields > 16):
                                vals_b = all_vals[16:]
                                for _ in cutlass.range_constexpr(len(vals_b), 8):
                                    vals_b.append(cute.Float32(0.0))
                                red_b = half2.warp_sums(vals_b, lane)
                                if (lane & 3) == 0:
                                    f_b = 16 + (lane >> 2)
                                    if f_b < n_fields:
                                        s_wgrad[wslot * wgrad_stride + f_b] = red_b

                if lane == 0:
                    s_whit_mask[warp] = warp_hit_mask
                if has_next:
                    cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                if lane < chunk_len:
                    bit_l = cutlass.Uint32(1) << cutlass.Uint32(lane)
                    h0 = (
                        cutlass.Int32(1)
                        if (s_whit_mask[0] & bit_l) != cutlass.Uint32(0)
                        else cutlass.Int32(0)
                    )
                    h1 = (
                        cutlass.Int32(1)
                        if (s_whit_mask[1] & bit_l) != cutlass.Uint32(0)
                        else cutlass.Int32(0)
                    )
                    h2 = (
                        cutlass.Int32(1)
                        if (s_whit_mask[2] & bit_l) != cutlass.Uint32(0)
                        else cutlass.Int32(0)
                    )
                    h3 = (
                        cutlass.Int32(1)
                        if (s_whit_mask[3] & bit_l) != cutlass.Uint32(0)
                        else cutlass.Int32(0)
                    )
                    if h0 != 0 or h1 != 0 or h2 != 0 or h3 != 0:
                        g_out = s_gid[cur_off + lane]
                        if g_out >= 0:
                            if cutlass.const_expr(has_compact_vis and gid_slot >= 0):
                                g_out = _f32_as_i32(s_aos[(cur_off + lane) * aos_stride + gid_slot])
                            w0 = lane * wgrad_stride
                            w1 = (chunk_sz + lane) * wgrad_stride
                            w2 = (2 * chunk_sz + lane) * wgrad_stride
                            w3 = (3 * chunk_sz + lane) * wgrad_stride
                            if warp == 0:
                                mx_v = _sum_4w_field(s_wgrad, w0, w1, w2, w3, 0, h0, h1, h2, h3)
                                my_v = _sum_4w_field(s_wgrad, w0, w1, w2, w3, 1, h0, h1, h2, h3)
                                if mx_v != 0.0:
                                    _red_add_gpu(g_means2d.iterator + g_out * 2, mx_v)
                                if my_v != 0.0:
                                    _red_add_gpu(g_means2d.iterator + g_out * 2 + 1, my_v)
                                _flush_4w_field(
                                    g_opacities.iterator + g_out,
                                    s_wgrad,
                                    w0,
                                    w1,
                                    w2,
                                    w3,
                                    2,
                                    h0,
                                    h1,
                                    h2,
                                    h3,
                                )
                                if cutlass.const_expr(absgrad):
                                    _flush_4w_field(
                                        g_densify.iterator + g_out * 2,
                                        s_wgrad,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        dx_off,
                                        h0,
                                        h1,
                                        h2,
                                        h3,
                                    )
                                    _flush_4w_field(
                                        g_densify.iterator + g_out * 2 + 1,
                                        s_wgrad,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        dx_off + 1,
                                        h0,
                                        h1,
                                        h2,
                                        h3,
                                    )
                                else:
                                    sb_o = (cur_off + lane) * aos_stride
                                    m20_o = s_aos[sb_o + 6]
                                    m21_o = s_aos[sb_o + 7]
                                    m22_o = s_aos[sb_o + 8]
                                    gm0_v = _sum_4w_field(
                                        s_wgrad, w0, w1, w2, w3, 3, h0, h1, h2, h3
                                    )
                                    gm1_v = _sum_4w_field(
                                        s_wgrad, w0, w1, w2, w3, 4, h0, h1, h2, h3
                                    )
                                    gm2_v = _sum_4w_field(
                                        s_wgrad, w0, w1, w2, w3, 5, h0, h1, h2, h3
                                    )
                                    gm3_v = _sum_4w_field(
                                        s_wgrad, w0, w1, w2, w3, 6, h0, h1, h2, h3
                                    )
                                    gm4_v = _sum_4w_field(
                                        s_wgrad, w0, w1, w2, w3, 7, h0, h1, h2, h3
                                    )
                                    gm5_v = _sum_4w_field(
                                        s_wgrad, w0, w1, w2, w3, 8, h0, h1, h2, h3
                                    )
                                    dx_v = mx_v + gm0_v * m20_o + gm1_v * m21_o + gm2_v * m22_o
                                    dy_v = my_v + gm3_v * m20_o + gm4_v * m21_o + gm5_v * m22_o
                                    if dx_v != 0.0:
                                        _red_add_gpu(g_densify.iterator + g_out * 2, dx_v)
                                    if dy_v != 0.0:
                                        _red_add_gpu(g_densify.iterator + g_out * 2 + 1, dy_v)
                            elif warp == 1:
                                for f_i in cutlass.range_constexpr(5):
                                    _flush_4w_field(
                                        g_rt.iterator + g_out * 9 + f_i,
                                        s_wgrad,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        3 + f_i,
                                        h0,
                                        h1,
                                        h2,
                                        h3,
                                    )
                            elif warp == 2:
                                for f_i in cutlass.range_constexpr(5, 9):
                                    _flush_4w_field(
                                        g_rt.iterator + g_out * 9 + f_i,
                                        s_wgrad,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        3 + f_i,
                                        h0,
                                        h1,
                                        h2,
                                        h3,
                                    )
                                if cutlass.const_expr(has_normal_grad):
                                    for n_i in cutlass.range_constexpr(3):
                                        _flush_4w_field(
                                            g_normals.iterator + g_out * 3 + n_i,
                                            s_wgrad,
                                            w0,
                                            w1,
                                            w2,
                                            w3,
                                            nor_off + n_i,
                                            h0,
                                            h1,
                                            h2,
                                            h3,
                                        )
                            else:
                                col_dim_b: cutlass.Constexpr = cdim - 1 if has_dep_split else cdim
                                for c in cutlass.range_constexpr(col_dim_b):
                                    _flush_4w_field(
                                        g_colors.iterator + g_out * col_dim_b + c,
                                        s_wgrad,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        12 + c,
                                        h0,
                                        h1,
                                        h2,
                                        h3,
                                    )
                                if cutlass.const_expr(has_dep_split):
                                    _flush_4w_field(
                                        g_dep.iterator + g_out,
                                        s_wgrad,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        12 + col_dim_b,
                                        h0,
                                        h1,
                                        h2,
                                        h3,
                                    )

                cur = nxt
                chunk_end = next_end
                chunk_start = next_start
                chunk_len = next_len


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


@cute.jit
def launch_backward_2dgs(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    ray_transforms: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    normals: cute.Tensor,
    packed_attrs: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    accum_wz_buf: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    v_rnor: cute.Tensor,
    v_dist: cute.Tensor,
    tile_order: cute.Tensor,
    radii: cute.Tensor,
    ckpt_cnt: cute.Tensor,
    ckpt_meta: cute.Tensor,
    ckpt_buf: cute.Tensor,
    tile_lseg: cute.Tensor,
    rgb_out: cute.Tensor,
    nor_out: cute.Tensor,
    dist_out: cute.Tensor,
    g_means2d: cute.Tensor,
    g_rt: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_normals: cute.Tensor,
    g_densify: cute.Tensor,
    g_dep: cute.Tensor,
    g_bg: cute.Tensor,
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
    absgrad: cutlass.Constexpr,
    use_aos: cutlass.Constexpr,
    aos_stride: cutlass.Constexpr,
    has_normal_grad: cutlass.Constexpr = True,
    has_alpha_grad: cutlass.Constexpr = True,
    use_lpt: cutlass.Constexpr = False,
    cull: cutlass.Constexpr = True,
    has_compact_vis: cutlass.Constexpr = False,
    gid_slot: cutlass.Constexpr = -1,
    has_dep_split: cutlass.Constexpr = False,
    skip_invisible_zero: cutlass.Constexpr = False,
    has_vis_words: cutlass.Constexpr = False,
    split_ckpts: cutlass.Constexpr = 0,
    split_stride: cutlass.Constexpr = _BWD_SPLIT_STRIDE_2DGS,
    ckpt_has_nor: cutlass.Constexpr = True,
    ckpt_has_dist: cutlass.Constexpr = False,
):
    col_dim_l: cutlass.Constexpr = cdim - 1 if has_dep_split else cdim
    n_z = max(n_gauss, 1)
    bg_z = max(n_images * cdim, 1) if cutlass.const_expr(has_bg) else 1
    if cutlass.const_expr(skip_invisible_zero and col_dim_l <= 4) and n_gauss > 0:
        _zero_2dgs_grads_vis_kernel(
            g_means2d,
            g_rt,
            g_colors,
            g_opacities,
            g_normals,
            g_densify,
            g_dep,
            g_bg,
            radii,
            n_gauss,
            bg_z,
            col_dim_l,
            has_dep_split,
            has_bg,
            has_vis_words,
        ).launch(grid=[(n_gauss + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
    else:
        max_z = max(n_z * max(9, col_dim_l), bg_z)
        z_grid = max(((max_z + 3) // 4 + 255) // 256, 1)
        _zero_2dgs_grads_kernel(
            g_means2d,
            g_rt,
            g_colors,
            g_opacities,
            g_normals,
            g_densify,
            g_dep,
            g_bg,
            n_z,
            bg_z,
            col_dim_l,
            has_dep_split,
            has_bg,
        ).launch(grid=[z_grid, 1, 1], block=[256, 1, 1], stream=stream)

    if n_isects > 0 or has_bg:
        if cutlass.const_expr(use_aos):
            bwd_grid = n_images * tiles_x * tiles_y + (
                split_ckpts if cutlass.const_expr(split_ckpts > 0) else 0
            )
            _backward_2dgs_fused_kernel(
                packed_attrs,
                offsets,
                flatten_ids,
                backgrounds,
                masks,
                final_t,
                accum_wz_buf,
                last_local_buf,
                v_rgb,
                v_alpha,
                v_rnor,
                v_dist,
                tile_order,
                ckpt_cnt,
                ckpt_meta,
                ckpt_buf,
                tile_lseg,
                rgb_out,
                nor_out,
                dist_out,
                g_means2d,
                g_rt,
                g_colors,
                g_opacities,
                g_normals,
                g_densify,
                g_dep,
                g_bg,
                n_images,
                width,
                height,
                tiles_x,
                tiles_y,
                cdim,
                has_bg,
                has_mask,
                distloss,
                absgrad,
                aos_stride,
                has_normal_grad,
                has_alpha_grad,
                use_lpt,
                cull,
                has_compact_vis,
                gid_slot,
                has_dep_split,
                split_ckpts,
                split_stride,
                ckpt_has_nor,
                ckpt_has_dist,
            ).launch(grid=[bwd_grid, 1, 1], block=[128, 1, 1], stream=stream)
        else:
            block_sz: cutlass.Constexpr = ((tile_size * tile_size + 31) // 32) * 32
            _backward_2dgs_kernel(
                means2d,
                ray_transforms,
                colors,
                opacities,
                normals,
                offsets,
                flatten_ids,
                backgrounds,
                masks,
                final_t,
                accum_wz_buf,
                last_local_buf,
                v_rgb,
                v_alpha,
                v_rnor,
                v_dist,
                g_means2d,
                g_rt,
                g_colors,
                g_opacities,
                g_normals,
                g_densify,
                g_bg,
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
                absgrad,
                block_sz,
            ).launch(
                grid=[n_images * tiles_x * tiles_y, 1, 1], block=[block_sz, 1, 1], stream=stream
            )


@functools.lru_cache(maxsize=256)
def _get_rast2d_fwd_call(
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
    has_pair_count: bool,
    save_bwd_state: bool,
    has_dep_split: bool = False,
    has_compact_vis: bool = False,
    has_radii: bool = False,
    compute_aux: bool = True,
    skip_median: bool = False,
    split_ckpts: int = 0,
):
    from cutlass.jax import cutlass_call

    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    use_aos = (
        has_compact_vis
        or has_dep_split
        or _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, save_bwd_state)
    )
    eff_aux = compute_aux or (not use_aos)
    eff_med = (compute_aux and not skip_median) or (not use_aos)
    aos_stride = 16 if cdim == 1 else 20
    gid_slot = _aos_gid_slot_2dgs(cdim, aos_stride) if has_compact_vis else -1
    packed_elems = max(m_count, 1) * aos_stride if use_aos else 1
    use_lpt = use_aos and _should_use_lpt(tile_size, n_imgs * tw * th, n_isects)
    eff_split = split_ckpts if (use_aos and save_bwd_state) else 0
    n_ck_ch = 1 + cdim + (3 if eff_aux else 0) + (1 if distloss else 0)
    ck_buf_elems = eff_split * n_ck_ch * 256 if eff_split > 0 else 1
    lseg_elems = n_imgs * tw * th if eff_split > 0 else 1
    return cutlass_call(
        launch_forward_2dgs,
        compile_key=launch_forward_2dgs,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels * 3 if eff_aux else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels if eff_med else 1,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.int32),
            jax.ShapeDtypeStruct((packed_elems,), jnp.float32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((max(eff_split, 1) * 2,), jnp.int32),
            jax.ShapeDtypeStruct((ck_buf_elems,), jnp.float32),
            jax.ShapeDtypeStruct((lseg_elems,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_gauss=m_count,
        n_images=n_imgs,
        width=width,
        height=height,
        tile_size=tile_size,
        tiles_x=tw,
        tiles_y=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        distloss=distloss,
        has_pair_count=has_pair_count,
        save_bwd_state=save_bwd_state,
        use_aos=use_aos,
        aos_stride=aos_stride,
        use_lpt=use_lpt,
        cull=_CULL_2DGS,
        has_dep_split=has_dep_split,
        has_compact_vis=has_compact_vis,
        has_radii=has_radii,
        gid_slot=gid_slot,
        compute_aux=eff_aux,
        compute_median=eff_med,
        split_ckpts=eff_split,
        split_stride=_BWD_SPLIT_STRIDE_2DGS,
    )


@functools.lru_cache(maxsize=256)
def _get_rast2d_bwd_call(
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
    has_dep_split: bool = False,
    has_compact_vis: bool = False,
    skip_invisible_zero: bool = False,
    has_vis_words: bool = False,
    split_ckpts: int = 0,
    ckpt_has_nor: bool = True,
    ckpt_has_dist: bool = False,
):
    from cutlass.jax import cutlass_call

    m_alloc = max(m_count, 1)
    col_dim = cdim - 1 if has_dep_split else cdim
    use_aos = (
        has_compact_vis
        or has_dep_split
        or _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, True)
    )
    aos_stride = 16 if cdim == 1 else 20
    gid_slot = _aos_gid_slot_2dgs(cdim, aos_stride) if has_compact_vis else -1
    use_lpt = use_aos and _should_use_lpt(tile_size, n_imgs * tw * th, n_isects)
    eff_split = split_ckpts if use_aos else 0
    return cutlass_call(
        launch_backward_2dgs,
        compile_key=launch_backward_2dgs,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((m_alloc * 2,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 9,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * col_dim,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 3,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 2,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc if has_dep_split else 1,), jnp.float32),
            jax.ShapeDtypeStruct((n_imgs * cdim if has_bg else 1,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_gauss=m_alloc if m_count > 0 else 0,
        n_images=n_imgs,
        width=width,
        height=height,
        tile_size=tile_size,
        tiles_x=tw,
        tiles_y=th,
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
        use_lpt=use_lpt,
        cull=_CULL_2DGS,
        has_compact_vis=has_compact_vis,
        gid_slot=gid_slot,
        has_dep_split=has_dep_split,
        skip_invisible_zero=skip_invisible_zero,
        has_vis_words=has_vis_words,
        split_ckpts=eff_split,
        split_stride=_BWD_SPLIT_STRIDE_2DGS,
        ckpt_has_nor=ckpt_has_nor,
        ckpt_has_dist=ckpt_has_dist,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=tuple(range(15, 36)),
)
@vary_outputs
def _rast2d_cute_op(
    m2d,
    rt,
    col,
    opa,
    nor,
    den,
    dep_f,
    bg,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    vis_ids_a,
    vis_cnt_a,
    rad_a,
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
    has_dep_split: bool,
    has_compact_vis: bool,
    has_radii: bool,
    skip_invisible_zero: bool,
    has_vis_words: bool,
    compute_aux: bool,
    skip_median: bool,
):
    del den, absgrad, skip_invisible_zero, has_vis_words
    fwd = _get_rast2d_fwd_call(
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
        has_pair_count,
        False,
        has_dep_split,
        has_compact_vis,
        has_radii,
        compute_aux,
        skip_median,
        0,
    )
    use_aos = (
        has_compact_vis
        or has_dep_split
        or _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, False)
    )
    eff_aux = compute_aux or (not use_aos)
    eff_med = (compute_aux and not skip_median) or (not use_aos)
    order = (
        _lpt_tile_order(off_a, pc_a, n_isects, has_pair_count)
        if (use_aos and _should_use_lpt(tile_size, n_imgs * tw * th, n_isects))
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    rgb, alpha, rnor, distort, med, *_ = fwd(
        m2d.reshape(-1),
        rt.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        nor.reshape(-1),
        dep_f.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        order,
        vis_ids_a,
        vis_cnt_a,
        rad_a,
    )
    z0_f32 = jnp.zeros((), dtype=jnp.float32)
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3)
        if eff_aux
        else jnp.broadcast_to(z0_f32, (n_imgs, height, width, 3)),
        distort.reshape(n_imgs, height, width, 1),
        med.reshape(n_imgs, height, width, 1)
        if eff_med
        else jnp.broadcast_to(z0_f32, (n_imgs, height, width, 1)),
    )


def _rast2d_cute_fwd(
    m2d,
    rt,
    col,
    opa,
    nor,
    den,
    dep_f,
    bg,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    vis_ids_a,
    vis_cnt_a,
    rad_a,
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
    has_dep_split,
    has_compact_vis,
    has_radii,
    skip_invisible_zero,
    has_vis_words,
    compute_aux,
    skip_median,
):
    del den, absgrad, skip_invisible_zero, has_vis_words
    m2d = m2d.value
    rt = rt.value
    col = col.value
    opa = opa.value
    nor = nor.value
    dep_f = dep_f.value
    bg = bg.value
    off_a = off_a.value
    fid_a = fid_a.value
    msk_a = msk_a.value
    pc_a = pc_a.value
    vis_ids_a = vis_ids_a.value
    vis_cnt_a = vis_cnt_a.value
    rad_a = rad_a.value
    use_aos = (
        has_compact_vis
        or has_dep_split
        or _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, True)
    )
    eff_aux = compute_aux or (not use_aos)
    eff_med = (compute_aux and not skip_median) or (not use_aos)
    split_ckpts = _bwd_split_ckpts_2dgs(tile_size, cdim, use_aos, n_isects)
    fwd = _get_rast2d_fwd_call(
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
        has_pair_count,
        True,
        has_dep_split,
        has_compact_vis,
        has_radii,
        compute_aux,
        skip_median,
        split_ckpts,
    )
    order = (
        _lpt_tile_order(off_a, pc_a, n_isects, has_pair_count)
        if (use_aos and _should_use_lpt(tile_size, n_imgs * tw * th, n_isects))
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    (
        rgb,
        alpha,
        rnor,
        distort,
        med,
        final_t,
        accum_wz,
        last_local,
        packed_attrs,
        ckpt_cnt,
        ckpt_meta,
        ckpt_buf,
        tile_lseg,
    ) = fwd(
        m2d.reshape(-1),
        rt.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        nor.reshape(-1),
        dep_f.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        order,
        vis_ids_a,
        vis_cnt_a,
        rad_a,
    )
    dummy1 = jnp.zeros((1,), dtype=jnp.float32)
    dummy_i = jnp.zeros((1,), dtype=jnp.int32)
    if use_aos:
        saved_soa = (dummy1, dummy1, dummy1, dummy1, dummy1)
    else:
        saved_soa = (m2d, rt, col, opa, nor)
        packed_attrs = dummy1
    if split_ckpts > 0:
        split_res = (
            rgb,
            rnor,
            distort if distloss else dummy1,
            ckpt_cnt,
            ckpt_meta,
            ckpt_buf,
            tile_lseg,
        )
    else:
        split_res = (dummy1, dummy1, dummy1, dummy_i, dummy_i, dummy1, dummy_i)
    z0_f32 = jnp.zeros((), dtype=jnp.float32)
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3)
        if eff_aux
        else jnp.broadcast_to(z0_f32, (n_imgs, height, width, 3)),
        distort.reshape(n_imgs, height, width, 1),
        med.reshape(n_imgs, height, width, 1)
        if eff_med
        else jnp.broadcast_to(z0_f32, (n_imgs, height, width, 1)),
    ), (
        *saved_soa,
        packed_attrs,
        bg,
        off_a,
        fid_a,
        msk_a,
        final_t,
        accum_wz,
        last_local,
        order,
        rad_a,
        *split_res,
    )


def _rast2d_cute_bwd(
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
    has_dep_split,
    has_compact_vis,
    has_radii,
    skip_invisible_zero,
    has_vis_words,
    compute_aux,
    skip_median,
    res,
    cotangents,
):
    del has_pair_count, has_radii, skip_median
    (
        m2d,
        rt,
        col,
        opa,
        nor,
        packed_attrs,
        bg,
        off_a,
        fid_a,
        msk_a,
        final_t,
        accum_wz,
        last_local,
        order,
        rad_a,
        rgb_out,
        nor_out,
        dist_out,
        ckpt_cnt,
        ckpt_meta,
        ckpt_buf,
        tile_lseg,
    ) = res
    v_rgb, v_alpha, v_rnor, v_dist, _v_med = cotangents
    SymZero = jax.custom_derivatives.SymbolicZero
    use_aos = (
        has_compact_vis
        or has_dep_split
        or _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, True)
    )
    eff_aux = compute_aux or (not use_aos)
    has_normal_grad = eff_aux and (not isinstance(v_rnor, SymZero))
    has_alpha_grad = not isinstance(v_alpha, SymZero)
    eff_distloss = distloss and (not isinstance(v_dist, SymZero))
    n_pix = n_imgs * height * width
    v_rgb_arr = (
        jnp.zeros((n_pix * cdim,), dtype=jnp.float32)
        if isinstance(v_rgb, SymZero)
        else v_rgb.astype(jnp.float32).reshape(-1)
    )
    v_alpha_arr = (
        jnp.zeros((1 if use_aos else n_pix,), dtype=jnp.float32)
        if not has_alpha_grad
        else v_alpha.astype(jnp.float32).reshape(-1)
    )
    v_rnor_arr = (
        jnp.zeros((1 if use_aos else n_pix * 3,), dtype=jnp.float32)
        if not has_normal_grad
        else v_rnor.astype(jnp.float32).reshape(-1)
    )
    v_dist_arr = (
        jnp.zeros((1 if (use_aos or not eff_distloss) else n_pix,), dtype=jnp.float32)
        if not eff_distloss
        else v_dist.astype(jnp.float32).reshape(-1)
    )
    m_alloc = max(m_count, 1)
    col_dim = cdim - 1 if has_dep_split else cdim
    split_ckpts = _bwd_split_ckpts_2dgs(tile_size, cdim, use_aos, n_isects)
    bwd = _get_rast2d_bwd_call(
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
        eff_distloss,
        absgrad,
        has_normal_grad,
        has_alpha_grad,
        has_dep_split,
        has_compact_vis,
        skip_invisible_zero,
        has_vis_words,
        split_ckpts,
        eff_aux,
        distloss,
    )
    gm, grt, gcol, gop, gnor, gden, gdep, gbg = bwd(
        m2d.reshape(-1),
        rt.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        nor.reshape(-1),
        packed_attrs,
        off_a,
        fid_a,
        bg,
        msk_a,
        final_t,
        accum_wz,
        last_local,
        v_rgb_arr,
        v_alpha_arr,
        v_rnor_arr,
        v_dist_arr,
        order,
        rad_a,
        ckpt_cnt,
        ckpt_meta,
        ckpt_buf,
        tile_lseg,
        rgb_out,
        nor_out,
        dist_out,
    )
    return (
        gm.reshape(m_alloc, 2),
        grt.reshape(m_alloc, 3, 3),
        gcol.reshape(m_alloc, col_dim),
        gop.reshape(m_alloc),
        gnor.reshape(m_alloc, 3),
        gden.reshape(m_alloc, 2),
        gdep.reshape(m_alloc) if has_dep_split else jnp.zeros((1,), dtype=jnp.float32),
        gbg if has_bg else jnp.zeros_like(bg),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_rast2d_cute_op.defvjp(vma_fwd(_rast2d_cute_fwd), vma_bwd(_rast2d_cute_bwd), symbolic_zeros=True)


def rasterize_2dgs_cute(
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
    compact_vis: tuple[Array, Array] | None = None,
    radii: Array | None = None,
    skip_invisible_zero: bool = False,
    skip_aux_outputs: bool = False,
    skip_median: bool = False,
    depth_feature: Array | None = None,
    vis_words: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    """CuTe GPU 2DGS rasterizer with SMEM batching, compact AoS, Split-K bwd, and exact VJP."""
    batch_img_shape = isect_offsets.shape[:-2]
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    M = int(opacities.size)
    n_isects = int(flatten_ids.shape[0])
    D_in = int(colors.shape[-1])
    D = D_in + (0 if depth_feature is None else 1)
    if n_imgs == 0 or image_width == 0 or image_height == 0 or TH == 0 or TW == 0:
        out_hw = (*batch_img_shape, image_height, image_width)
        return (
            jnp.zeros((*out_hw, D), dtype=jnp.float32),
            jnp.zeros((*out_hw, 1), dtype=jnp.float32),
            jnp.zeros((*out_hw, 3), dtype=jnp.float32),
            jnp.zeros((*out_hw, 1), dtype=jnp.float32),
            jnp.zeros((*out_hw, 1), dtype=jnp.float32),
        )

    can_dep_split = (
        depth_feature is not None and tile_size == 16 and D <= 4 and M > 0 and n_isects > 0
    )
    if depth_feature is not None and not can_dep_split:
        colors = jnp.concatenate(
            [colors, jnp.asarray(depth_feature)[..., None].astype(colors.dtype)], axis=-1
        )
        depth_feature = None
        D_in = D

    m2d_flat = means2d.astype(jnp.float32).reshape(-1, 2)
    rt_flat = ray_transforms.astype(jnp.float32).reshape(-1, 3, 3)
    col_flat = colors.astype(jnp.float32).reshape(-1, D_in)
    opa_flat = opacities.astype(jnp.float32).reshape(-1)
    nor_flat = normals.astype(jnp.float32).reshape(-1, 3)
    den_flat = densify.astype(jnp.float32).reshape(-1, 2)

    m2d_safe = jnp.zeros((1, 2), dtype=jnp.float32) if M == 0 else m2d_flat
    rt_safe = jnp.zeros((1, 3, 3), dtype=jnp.float32) if M == 0 else rt_flat
    col_safe = jnp.zeros((1, D_in), dtype=jnp.float32) if M == 0 else col_flat
    opa_safe = jnp.zeros((1,), dtype=jnp.float32) if M == 0 else opa_flat
    nor_safe = jnp.zeros((1, 3), dtype=jnp.float32) if M == 0 else nor_flat
    den_safe = jnp.zeros((1, 2), dtype=jnp.float32) if M == 0 else den_flat
    dep_safe = (
        depth_feature.astype(jnp.float32).reshape(-1)
        if (can_dep_split and depth_feature is not None)
        else jnp.zeros((1,), dtype=jnp.float32)
    )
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
        else _normalize_backgrounds(backgrounds, batch_img_shape, n_imgs, D, jnp.float32).reshape(
            -1
        )
    )
    has_mask = masks is not None
    mask_arg = (
        jnp.zeros((1,), dtype=jnp.int8)
        if not has_mask
        else _normalize_tile_masks(masks, batch_img_shape, n_imgs, TH, TW, jnp.int8).reshape(-1)
    )
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )

    aos_stride = 16 if D == 1 else 20
    has_compact_vis = (
        compact_vis is not None
        and tile_size == 16
        and _aos_gid_slot_2dgs(D, aos_stride) >= 0
        and M > 0
        and n_isects > 0
    )
    if has_compact_vis:
        assert compact_vis is not None
        vis_ids_arg = compact_vis[0].astype(jnp.int32).reshape(-1)
        vis_cnt_arg = jnp.asarray(compact_vis[1], dtype=jnp.int32).reshape(1)
    else:
        vis_ids_arg = jnp.zeros((1,), dtype=jnp.int32)
        vis_cnt_arg = jnp.zeros((1,), dtype=jnp.int32)

    has_vis_words = (
        skip_invisible_zero
        and vis_words is not None
        and M > 0
        and int(vis_words.size) == (M + 31) // 32
    )
    has_radii_arr = radii is not None and M > 0 and int(radii.size) == M * 2
    eff_skip_inv_zero = bool(skip_invisible_zero and (has_vis_words or has_radii_arr))
    if has_vis_words:
        assert vis_words is not None
        rad_arg = vis_words.astype(jnp.int32).reshape(-1)
        has_radii_pack = False
    elif has_radii_arr:
        assert radii is not None
        rad_arg = radii.astype(jnp.int32).reshape(-1)
        has_radii_pack = not has_compact_vis
    else:
        rad_arg = jnp.zeros((1,), dtype=jnp.int32)
        has_radii_pack = False

    rgb, alpha, rnor, distort, med = _rast2d_cute_op(
        m2d_safe,
        rt_safe,
        col_safe,
        opa_safe,
        nor_safe,
        den_safe,
        dep_safe,
        bg_arg,
        offsets_1d,
        fids_safe,
        mask_arg,
        pc_arg,
        vis_ids_arg,
        vis_cnt_arg,
        rad_arg,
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
        can_dep_split,
        has_compact_vis,
        has_radii_pack,
        eff_skip_inv_zero,
        has_vis_words,
        not skip_aux_outputs,
        skip_median,
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, D),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
        rnor.reshape(*batch_img_shape, image_height, image_width, 3),
        distort.reshape(*batch_img_shape, image_height, image_width, 1),
        med.reshape(*batch_img_shape, image_height, image_width, 1),
    )


__all__ = ["rasterize_2dgs_cute"]
