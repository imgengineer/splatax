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
    _red_add_gpu,
    _st_global_v4_f32,
    _syncthreads_or,
    _warp_sum,
    _zero_vec4,
)
from .rasterize import _lpt_tile_order, _should_use_lpt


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
    """``|z|`` of the plane ``k0 + dx k1 - dy k2`` at the rectangle centre, and its half-range
    over the rectangle widened by ``_CULL2D_Z_REL`` of the terms' magnitude."""
    a1 = cute.abs(k1)
    a2 = cute.abs(k2)
    r = a1 * cute.Float32(hx) + a2 * cute.Float32(hy)
    size = a1 * cute.abs(dx_c) + a2 * cute.abs(dy_c) + cute.abs(k0) + r
    return cute.abs(k0 + dx_c * k1 - dy_c * k2), r + cute.Float32(_CULL2D_Z_REL) * size


@cute.jit
def _2dgs_reaches_rect(
    s_aos: cute.Tensor, sb, mx, my, op, cx, cy, hx: cutlass.Constexpr, hy: cutlass.Constexpr
):
    """False only if the surfel at ``s_aos[sb]`` (cofactor form) cannot reach
    ``ALPHA_THRESHOLD`` at any pixel centre within ``(cx +- hx, cy +- hy)``.

    The kernels evaluate ``z_i = c0i + dx c1i - dy c2i`` with ``(dx, dy) = (mx - px, my - py)``
    and blend only where ``min((z_0^2 + z_1^2) / z_2^2, FILTER_INV_SQUARE_2DGS (dx^2 + dy^2))``
    is at most ``2 ln(op / ALPHA_THRESHOLD)``. Each ``z_i`` is affine in ``(dx, dy)``, so over
    the rectangle it stays within ``z_i(centre) +- r_i``, which bounds the first term from below.
    This is the box test of the Pallas backend's ``_mlir_2dgs_reaches_rect`` (without its edge
    refinement). NaN or infinite inputs never cull.
    """
    dx_c = mx - cx
    dy_c = my - cy
    zx, rx = _2dgs_plane_bound(s_aos[sb], s_aos[sb + 3], s_aos[sb + 6], dx_c, dy_c, hx, hy)
    zy, ry = _2dgs_plane_bound(s_aos[sb + 1], s_aos[sb + 4], s_aos[sb + 7], dx_c, dy_c, hx, hy)
    zz, rz = _2dgs_plane_bound(s_aos[sb + 2], s_aos[sb + 5], s_aos[sb + 8], dx_c, dy_c, hx, hy)
    lb_x = _clamp0(zx - rx)
    lb_y = _clamp0(zy - ry)
    ub_z = zz + rz
    s2_hi = cute.Float32(2.0 * math.log(2.0)) * cute.log2(
        op * cute.Float32(1.0 / ALPHA_THRESHOLD)
    ) * cute.Float32(1.0 + _CULL2D_S2_REL) + cute.Float32(_CULL2D_S2_ABS)
    miss_3d = lb_x * lb_x + lb_y * lb_y > s2_hi * (ub_z * ub_z)
    adx = cute.abs(dx_c)
    ady = cute.abs(dy_c)
    ddx = _clamp0(adx - (cute.Float32(_CULL2D_Z_REL) * (adx + cute.Float32(hx)) + cute.Float32(hx)))
    ddy = _clamp0(ady - (cute.Float32(_CULL2D_Z_REL) * (ady + cute.Float32(hy)) + cute.Float32(hy)))
    miss_2d = cute.Float32(FILTER_INV_SQUARE_2DGS) * (ddx * ddx + ddy * ddy) > s2_hi
    return not (miss_3d and miss_2d)


@cute.jit
def _aos_m_to_cofactors_inplace(s_aos: cute.Tensor, sb):
    """Replace 3x3 ray_transform M in SMEM with (mx, my)-centered cofactors in place."""
    m00 = s_aos[sb]
    m01 = s_aos[sb + 1]
    m02 = s_aos[sb + 2]
    m10 = s_aos[sb + 3]
    m11 = s_aos[sb + 4]
    m12 = s_aos[sb + 5]
    m20 = s_aos[sb + 6]
    m21 = s_aos[sb + 7]
    m22 = s_aos[sb + 8]
    mx = s_aos[sb + 9]
    my = s_aos[sb + 10]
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


@cute.jit
def _compute_cofactors_to_smem(s_aos: cute.Tensor, sb, s_cof: cute.Tensor, cb):
    """Compute Gaussian-center (mx, my)-shifted cofactors from s_aos[sb..+10] into s_cof[cb..+8].

    With dx = mx - px and dy = my - py:
      z(px, py) = (hu_m x hv_m) + dx * (hv_m x r2) - dy * (hu_m x r2)
    """
    m00 = s_aos[sb]
    m01 = s_aos[sb + 1]
    m02 = s_aos[sb + 2]
    m10 = s_aos[sb + 3]
    m11 = s_aos[sb + 4]
    m12 = s_aos[sb + 5]
    m20 = s_aos[sb + 6]
    m21 = s_aos[sb + 7]
    m22 = s_aos[sb + 8]
    mx = s_aos[sb + 9]
    my = s_aos[sb + 10]
    hu0 = mx * m20 - m00
    hu1 = mx * m21 - m01
    hu2 = mx * m22 - m02
    hv0 = my * m20 - m10
    hv1 = my * m21 - m11
    hv2 = my * m22 - m12
    s_cof[cb] = hu1 * hv2 - hu2 * hv1
    s_cof[cb + 1] = hu2 * hv0 - hu0 * hv2
    s_cof[cb + 2] = hu0 * hv1 - hu1 * hv0
    s_cof[cb + 3] = hv1 * m22 - hv2 * m21
    s_cof[cb + 4] = hv2 * m20 - hv0 * m22
    s_cof[cb + 5] = hv0 * m21 - hv1 * m20
    s_cof[cb + 6] = hu1 * m22 - hu2 * m21
    s_cof[cb + 7] = hu2 * m20 - hu0 * m22
    s_cof[cb + 8] = hu0 * m21 - hu1 * m20


@cute.kernel
def _pack_aos_2dgs_kernel(
    means2d: cute.Tensor,
    ray_transforms: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    normals: cute.Tensor,
    packed_attrs: cute.Tensor,
    n_gauss: int,
    cdim: cutlass.Constexpr,
    aos_stride: cutlass.Constexpr,
    precompute_cofactors: cutlass.Constexpr,
):
    """Pack SoA 2DGS attributes into 16B-aligned AoS tuples (16 or 20 float32s per Gaussian)."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    if i < n_gauss:
        base = i * aos_stride
        gm_b = i * 9
        gc_b = i * cdim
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
            mx = means2d[i * 2]
            my = means2d[i * 2 + 1]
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
                opacities[i],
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
                means2d[i * 2],
                means2d[i * 2 + 1],
                opacities[i],
            )
        _st_global_v4_f32(
            packed_attrs.iterator + base + 12,
            normals[i * 3],
            normals[i * 3 + 1],
            normals[i * 3 + 2],
            colors[gc_b],
        )
        if cutlass.const_expr(aos_stride == 20):
            c2 = colors[gc_b + 2] if cutlass.const_expr(cdim >= 3) else cute.Float32(0.0)
            c3 = colors[gc_b + 3] if cutlass.const_expr(cdim == 4) else cute.Float32(0.0)
            _st_global_v4_f32(
                packed_attrs.iterator + base + 16,
                colors[gc_b + 1],
                c2,
                c3,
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
    g_bg: cute.Tensor,
    n_gauss: int,
    bg_elems: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    z = cute.Float32(0.0)
    if n_gauss > 0:
        _zero_vec4(g_means2d, n_gauss * 2, i, z)
        _zero_vec4(g_rt, n_gauss * 9, i, z)
        _zero_vec4(g_colors, n_gauss * cdim, i, z)
        _zero_vec4(g_opacities, n_gauss, i, z)
        _zero_vec4(g_normals, n_gauss * 3, i, z)
        _zero_vec4(g_densify, n_gauss * 2, i, z)
    if cutlass.const_expr(has_bg):
        _zero_vec4(g_bg, bg_elems, i, z)
    else:
        if i == 0:
            g_bg[0] = z


@cute.kernel
def _forward_2dgs_multipix_kernel(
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
):
    """4-warp 2-pixel/lane 16x16 2DGS forward kernel with double-buffered cp.async AoS.

    With ``use_lpt``, block ``b`` renders tile ``tile_order[b]``. With ``cull``, each half-warp
    skips the surfels that `_2dgs_reaches_rect` rules out for its 8x4 pixels.
    """
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    if cutlass.const_expr(use_lpt):
        tile_global = cutlass.Int32(tile_order[tile_global])
    lane = tid & 31
    warp = tid // 32

    fwd_batch: cutlass.Constexpr = 32
    n_vecs: cutlass.Constexpr = aos_stride // 4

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

    smem = SmemAllocator()
    s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * fwd_batch), byte_alignment=16)
    s_aos = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(2 * fwd_batch * aos_stride), byte_alignment=16
    )

    px = tx * 16 + (warp & 1) * 8 + (lane & 7)
    py0 = ty * 16 + (warp >> 1) * 8 + (lane >> 3) * 2
    px_f = cute.Float32(px) + cute.Float32(0.5)
    py0_f = cute.Float32(py0) + cute.Float32(0.5)
    # Centre of the warp's 8x8 pixel centres.
    rect_cx = cute.Float32(tx * 16 + (warp & 1) * 8) + cute.Float32(4.0)
    rect_cy = cute.Float32(ty * 16 + (warp >> 1) * 8) + cute.Float32(4.0)

    in_img_a = cute.make_rmem_tensor(2, cutlass.Int32)
    done_a = cute.make_rmem_tensor(2, cutlass.Int32)
    last_a = cute.make_rmem_tensor(2, cutlass.Int32)
    T_a = cute.make_rmem_tensor(2, cutlass.Float32)
    n0_a = cute.make_rmem_tensor(2, cutlass.Float32)
    n1_a = cute.make_rmem_tensor(2, cutlass.Float32)
    n2_a = cute.make_rmem_tensor(2, cutlass.Float32)
    med_a = cute.make_rmem_tensor(2, cutlass.Float32)
    dl_sz: cutlass.Constexpr = 2 if distloss else 1
    distort_a = cute.make_rmem_tensor(dl_sz, cutlass.Float32)
    accum_wz_a = cute.make_rmem_tensor(dl_sz, cutlass.Float32)
    acc = cute.make_rmem_tensor((2, cdim), cutlass.Float32)

    for p in cutlass.range_constexpr(2):
        py = py0 + p
        in_img = px < width and py < height
        in_img_a[p] = cutlass.Int32(1) if in_img else cutlass.Int32(0)
        done_a[p] = cutlass.Int32(0) if in_img else cutlass.Int32(1)
        last_a[p] = cutlass.Int32(-1)
        T_a[p] = cute.Float32(1.0)
        n0_a[p] = cute.Float32(0.0)
        n1_a[p] = cute.Float32(0.0)
        n2_a[p] = cute.Float32(0.0)
        med_a[p] = cute.Float32(0.0)
        if cutlass.const_expr(distloss):
            distort_a[p] = cute.Float32(0.0)
            accum_wz_a[p] = cute.Float32(0.0)
        for c in cutlass.range_constexpr(cdim):
            acc[p, c] = cute.Float32(0.0)

    batch_start = start
    if batch_start < end:
        cur = cutlass.Int32(0)
        batch_len = cute.min(cutlass.Int32(fwd_batch), end - batch_start)
        if lane < batch_len:
            g0 = flatten_ids[batch_start + lane]
            if warp == 0:
                s_gid[lane] = g0
            if g0 >= 0:
                sm0 = lane * aos_stride
                gm0 = g0 * aos_stride
                for v in cutlass.range_constexpr(n_vecs):
                    if v % 4 == warp:
                        _cp_async_16(
                            s_aos.iterator + sm0 + v * 4,
                            packed_attrs.iterator + gm0 + v * 4,
                        )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if cutlass.const_expr(save_bwd_state):
            if tid < batch_len:
                if s_gid[tid] >= 0:
                    _aos_m_to_cofactors_inplace(s_aos, tid * aos_stride)
            cute.arch.sync_threads()

        block_active = True
        while batch_start < end and block_active:
            nxt = cutlass.Int32(1) - cur
            next_start = batch_start + fwd_batch
            has_next = next_start < end
            next_len = (
                cute.min(cutlass.Int32(fwd_batch), end - next_start)
                if has_next
                else cutlass.Int32(0)
            )
            if has_next:
                nxt_off = nxt * fwd_batch
                if lane < next_len:
                    g_n = flatten_ids[next_start + lane]
                    if warp == 0:
                        s_gid[nxt_off + lane] = g_n
                    if g_n >= 0:
                        sm_n = (nxt_off + lane) * aos_stride
                        gm_n = g_n * aos_stride
                        for v in cutlass.range_constexpr(n_vecs):
                            if v % 4 == warp:
                                _cp_async_16(
                                    s_aos.iterator + sm_n + v * 4,
                                    packed_attrs.iterator + gm_n + v * 4,
                                )
                cute.arch.cp_async_commit_group()

            cur_off = cur * fwd_batch
            if cute.arch.vote_any_sync(done_a[0] == 0 or done_a[1] == 0):
                # Lane j tests staged surfel j against the warp's top and bottom 8x4 halves
                # (lanes 0-15 shade the top one); each half-warp then walks only its hits.
                hit_t = False
                hit_b = False
                neg = False
                if lane < batch_len:
                    if s_gid[cur_off + lane] < 0:
                        neg = True
                    elif cutlass.const_expr(cull):
                        sj = (cur_off + lane) * aos_stride
                        mx_j = s_aos[sj + 9]
                        my_j = s_aos[sj + 10]
                        op_j = s_aos[sj + 11]
                        hit_t = _2dgs_reaches_rect(
                            s_aos,
                            sj,
                            mx_j,
                            my_j,
                            op_j,
                            rect_cx,
                            rect_cy - cute.Float32(2.0),
                            3.5,
                            1.5,
                        )
                        hit_b = _2dgs_reaches_rect(
                            s_aos,
                            sj,
                            mx_j,
                            my_j,
                            op_j,
                            rect_cx,
                            rect_cy + cute.Float32(2.0),
                            3.5,
                            1.5,
                        )
                    else:
                        hit_t = True
                        hit_b = True
                neg_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(neg))
                live_t = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_t))
                live_b = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_b))
                live = cutlass.select_(lane >= 16, live_b, live_t)
                if neg_mask != cutlass.Uint32(0):
                    # A negative id ends every pixel's list: blend only the surfels staged
                    # before the first one, then stop.
                    n_before = cutlass.Int32(cute.arch.clz(cute.arch.brev(neg_mask)))
                    live = live & (
                        (cutlass.Uint32(1) << cutlass.Uint32(n_before)) - cutlass.Uint32(1)
                    )
                while live != cutlass.Uint32(0) and (done_a[0] == 0 or done_a[1] == 0):
                    k = cutlass.Int32(cute.arch.clz(cute.arch.brev(live)))
                    live = live & (live - cutlass.Uint32(1))
                    sb = (cur_off + k) * aos_stride
                    mx = s_aos[sb + 9]
                    my = s_aos[sb + 10]
                    op = s_aos[sb + 11]
                    dx = mx - px_f
                    dx2 = dx * dx
                    dy0 = my - py0_f

                    c00 = s_aos[sb]
                    c01 = s_aos[sb + 1]
                    c02 = s_aos[sb + 2]
                    c10 = s_aos[sb + 3]
                    c11 = s_aos[sb + 4]
                    c12 = s_aos[sb + 5]
                    c20 = s_aos[sb + 6]
                    c21 = s_aos[sb + 7]
                    c22 = s_aos[sb + 8]
                    zx0 = c00 + dx * c10 - dy0 * c20
                    zy0 = c01 + dx * c11 - dy0 * c21
                    zz0 = c02 + dx * c12 - dy0 * c22

                    for p in cutlass.range_constexpr(2):
                        if done_a[p] == 0:
                            zx = zx0 if cutlass.const_expr(p == 0) else (zx0 + c20)
                            zy = zy0 if cutlass.const_expr(p == 0) else (zy0 + c21)
                            zz = zz0 if cutlass.const_expr(p == 0) else (zz0 + c22)
                            if cute.abs(zz) > cute.Float32(1e-12):
                                inv_zz = cute.arch.rcp_approx(zz)
                                u = zx * inv_zz
                                v = zy * inv_zz
                                gw_3d = u * u + v * v
                                dy = (
                                    dy0 if cutlass.const_expr(p == 0) else (dy0 - cute.Float32(1.0))
                                )
                                gw_2d = cute.Float32(FILTER_INV_SQUARE_2DGS) * (dx2 + dy * dy)
                                sigma = cute.Float32(0.5) * cute.arch.fmin(gw_3d, gw_2d)
                                if sigma >= cute.Float32(0.0):
                                    alpha = cute.arch.fmin(
                                        cute.Float32(MAX_ALPHA),
                                        op * cute.exp2(cute.Float32(_NEG_LOG2E) * sigma),
                                    )
                                    if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                        cur_T = T_a[p]
                                        next_T = cur_T * (cute.Float32(1.0) - alpha)
                                        if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                            done_a[p] = cutlass.Int32(1)
                                        else:
                                            fac = alpha * cur_T
                                            z_g = cute.Float32(0.0)
                                            for c in cutlass.range_constexpr(cdim):
                                                cv = s_aos[sb + 15 + c]
                                                acc[p, c] = acc[p, c] + fac * cv
                                                if cutlass.const_expr(c == cdim - 1):
                                                    z_g = cv
                                            n0_a[p] = n0_a[p] + fac * s_aos[sb + 12]
                                            n1_a[p] = n1_a[p] + fac * s_aos[sb + 13]
                                            n2_a[p] = n2_a[p] + fac * s_aos[sb + 14]
                                            if cutlass.const_expr(distloss):
                                                distort_a[p] = distort_a[p] + cute.Float32(2.0) * (
                                                    fac * z_g * (cute.Float32(1.0) - cur_T)
                                                    - fac * accum_wz_a[p]
                                                )
                                                accum_wz_a[p] = accum_wz_a[p] + fac * z_g
                                            if cur_T > cute.Float32(0.5):
                                                med_a[p] = z_g
                                            T_a[p] = next_T
                                            last_a[p] = (batch_start - start) + k
                if neg_mask != cutlass.Uint32(0):
                    done_a[0] = cutlass.Int32(1)
                    done_a[1] = cutlass.Int32(1)

            if has_next:
                cute.arch.cp_async_wait_group(0)
            any_alive = cutlass.Int32(1) if (done_a[0] == 0 or done_a[1] == 0) else cutlass.Int32(0)
            block_active = _syncthreads_or(any_alive) != cutlass.Int32(0)
            if cutlass.const_expr(save_bwd_state):
                if has_next and block_active:
                    nxt_off_c = nxt * fwd_batch
                    if tid < next_len:
                        if s_gid[nxt_off_c + tid] >= 0:
                            _aos_m_to_cofactors_inplace(s_aos, (nxt_off_c + tid) * aos_stride)
                    cute.arch.sync_threads()
            cur = nxt
            batch_start = next_start
            batch_len = next_len

    for p in cutlass.range_constexpr(2):
        if in_img_a[p] != 0:
            pix_idx = (img_id * height + (py0 + p)) * width + px
            tp = T_a[p]
            for c in cutlass.range_constexpr(cdim):
                val = acc[p, c]
                if cutlass.const_expr(has_bg):
                    val = val + tp * backgrounds[img_id * cdim + c]
                out_rgb[pix_idx * cdim + c] = val
            out_alpha[pix_idx] = cute.Float32(1.0) - tp
            out_normals[pix_idx * 3] = n0_a[p]
            out_normals[pix_idx * 3 + 1] = n1_a[p]
            out_normals[pix_idx * 3 + 2] = n2_a[p]
            out_distort[pix_idx] = (
                distort_a[p] if cutlass.const_expr(distloss) else cute.Float32(0.0)
            )
            out_median[pix_idx] = med_a[p]
            if cutlass.const_expr(save_bwd_state):
                out_final_t[pix_idx] = tp
                out_accum_wz[pix_idx] = (
                    accum_wz_a[p] if cutlass.const_expr(distloss) else cute.Float32(0.0)
                )
                out_last_local[pix_idx] = last_a[p]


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
    g_means2d: cute.Tensor,
    g_rt: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_normals: cute.Tensor,
    g_densify: cute.Tensor,
    g_bg: cute.Tensor,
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
):
    """4-warp 2-pixel/lane 16x16 2DGS bwd: cp.async AoS + SMEM cofactors + linearized flush.

    With ``use_lpt``, block ``b`` handles tile ``tile_order[b]``. With ``cull``, each lane
    evaluates its pixels only for the surfels that `_2dgs_reaches_rect` lets reach its 8x4 half.
    """
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    if cutlass.const_expr(use_lpt):
        tile_global = cutlass.Int32(tile_order[tile_global])
    lane = tid & 31
    warp = tid // 32

    chunk_sz: cutlass.Constexpr = 32
    n_vecs: cutlass.Constexpr = aos_stride // 4
    # Core fields: [g_mx, g_my, g_op, gm[0..8], gc[0..cdim-1]] = 12 + cdim (16 for RGBD)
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
        cutlass.Float32, cute.make_layout(2 * chunk_sz * 9), byte_alignment=16
    )
    s_wgrad = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(4 * chunk_sz * wgrad_stride), byte_alignment=16
    )
    s_whit = smem.allocate_tensor(
        cutlass.Int32, cute.make_layout(2 * 4 * chunk_sz), byte_alignment=16
    )
    s_wmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4))

    # Block has 128 threads == 4 * chunk_sz; clear slot 0 before the pre-chunk sync_threads().
    s_whit[tid] = cutlass.Int32(0)

    num_tiles_per_img = tiles_x * tiles_y
    img_id = tile_global // num_tiles_per_img
    tile_local = tile_global - img_id * num_tiles_per_img
    ty = tile_local // tiles_x
    tx = tile_local - ty * tiles_x

    tile_enabled = True
    if cutlass.const_expr(has_mask):
        tile_enabled = masks[tile_global] != 0

    start = cutlass.Int32(offsets[tile_global])
    bg_sz: cutlass.Constexpr = cdim if has_bg else 1
    bg_reg = cute.make_rmem_tensor(bg_sz, cutlass.Float32)
    bg_acc = cute.make_rmem_tensor(bg_sz, cutlass.Float32)
    if cutlass.const_expr(has_bg):
        for c in cutlass.range_constexpr(cdim):
            bg_reg[c] = backgrounds[img_id * cdim + c]
            bg_acc[c] = cute.Float32(0.0)

    px = tx * 16 + (warp & 1) * 8 + (lane & 7)
    py0 = ty * 16 + (warp >> 1) * 8 + (lane >> 3) * 2
    px_f = cute.Float32(px) + cute.Float32(0.5)
    py0_f = cute.Float32(py0) + cute.Float32(0.5)

    last_a = cute.make_rmem_tensor(2, cutlass.Int32)
    T_a = cute.make_rmem_tensor(2, cutlass.Float32)
    tf_vabg_a = cute.make_rmem_tensor(2 if need_tf_vabg else 1, cutlass.Float32)
    n_sz: cutlass.Constexpr = 2 if has_normal_grad else 1
    vn0_a = cute.make_rmem_tensor(n_sz, cutlass.Float32)
    vn1_a = cute.make_rmem_tensor(n_sz, cutlass.Float32)
    vn2_a = cute.make_rmem_tensor(n_sz, cutlass.Float32)
    bn0_a = cute.make_rmem_tensor(n_sz, cutlass.Float32)
    bn1_a = cute.make_rmem_tensor(n_sz, cutlass.Float32)
    bn2_a = cute.make_rmem_tensor(n_sz, cutlass.Float32)
    vr = cute.make_rmem_tensor((2, cdim), cutlass.Float32)
    buf = cute.make_rmem_tensor((2, cdim), cutlass.Float32)
    d_sz: cutlass.Constexpr = 2 if distloss else 1
    awz_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)
    vd_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)
    sw_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)
    swz_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)
    bd_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)

    my_max = cutlass.Int32(-1)
    for p in cutlass.range_constexpr(2):
        py = py0 + p
        if px < width and py < height:
            pix_idx = (img_id * height + py) * width + px
            ll = last_local_buf[pix_idx] if tile_enabled else cutlass.Int32(-1)
            last_a[p] = ll
            my_max = cute.max(my_max, ll)
            tf = final_t[pix_idx]
            T_a[p] = tf
            if cutlass.const_expr(has_normal_grad):
                vn0_a[p] = v_rnor[pix_idx * 3]
                vn1_a[p] = v_rnor[pix_idx * 3 + 1]
                vn2_a[p] = v_rnor[pix_idx * 3 + 2]
            bg_dot = cute.Float32(0.0)
            for c in cutlass.range_constexpr(cdim):
                g_c = v_rgb[pix_idx * cdim + c]
                vr[p, c] = g_c
                if cutlass.const_expr(has_bg):
                    bg_dot = bg_dot + bg_reg[c] * g_c
                    bg_acc[c] = bg_acc[c] + tf * g_c
            if cutlass.const_expr(has_alpha_grad):
                tf_vabg_a[p] = tf * (v_alpha[pix_idx] - bg_dot)
            elif cutlass.const_expr(has_bg):
                tf_vabg_a[p] = -tf * bg_dot
            if cutlass.const_expr(distloss):
                awz_a[p] = accum_wz_buf[pix_idx]
                vd_a[p] = v_dist[pix_idx]
        else:
            last_a[p] = cutlass.Int32(-1)
            T_a[p] = cute.Float32(1.0)
            if cutlass.const_expr(need_tf_vabg):
                tf_vabg_a[p] = cute.Float32(0.0)
            if cutlass.const_expr(has_normal_grad):
                vn0_a[p] = cute.Float32(0.0)
                vn1_a[p] = cute.Float32(0.0)
                vn2_a[p] = cute.Float32(0.0)
            for c in cutlass.range_constexpr(cdim):
                vr[p, c] = cute.Float32(0.0)
            if cutlass.const_expr(distloss):
                awz_a[p] = cute.Float32(0.0)
                vd_a[p] = cute.Float32(0.0)
        if cutlass.const_expr(has_normal_grad):
            bn0_a[p] = cute.Float32(0.0)
            bn1_a[p] = cute.Float32(0.0)
            bn2_a[p] = cute.Float32(0.0)
        for c in cutlass.range_constexpr(cdim):
            buf[p, c] = cute.Float32(0.0)
        if cutlass.const_expr(distloss):
            sw_a[p] = cute.Float32(0.0)
            swz_a[p] = cute.Float32(0.0)
            bd_a[p] = cute.Float32(0.0)

    if cutlass.const_expr(has_bg):
        for c in cutlass.range_constexpr(cdim):
            bg_grad = _warp_sum(bg_acc[c])
            if lane == 0 and bg_grad != 0.0:
                _red_add_gpu(g_bg.iterator + img_id * cdim + c, bg_grad)

    warp_max = cute.arch.warp_redux_sync(my_max, "max")
    # Last contributing step of the warp's top (lanes 0-15) and bottom 8x4 halves.
    top_max = cute.arch.warp_redux_sync(
        cutlass.select_(lane < 16, my_max, cutlass.Int32(-1)), "max"
    )
    bot_max = cute.arch.warp_redux_sync(
        cutlass.select_(lane >= 16, my_max, cutlass.Int32(-1)), "max"
    )
    # Centre of the warp's 8x8 pixel centres.
    rect_cx = cute.Float32(tx * 16 + (warp & 1) * 8) + cute.Float32(4.0)
    rect_cy = cute.Float32(ty * 16 + (warp >> 1) * 8) + cute.Float32(4.0)
    if lane == 0:
        s_wmax[warp] = warp_max
    cute.arch.sync_threads()
    block_max = cute.max(cute.max(s_wmax[0], s_wmax[1]), cute.max(s_wmax[2], s_wmax[3]))

    gc_local = cute.make_rmem_tensor(cdim, cutlass.Float32)
    gm = cute.make_rmem_tensor(9, cutlass.Float32)

    chunk_end = block_max + 1
    if chunk_end > 0:
        cur = cutlass.Int32(0)
        chunk_start = cute.max(cutlass.Int32(0), chunk_end - chunk_sz)
        chunk_len = chunk_end - chunk_start

        if lane < chunk_len:
            g0 = flatten_ids[start + chunk_start + lane]
            if warp == 0:
                s_gid[lane] = g0
            if g0 >= 0:
                sm0 = lane * aos_stride
                gm0 = g0 * aos_stride
                for v in cutlass.range_constexpr(n_vecs):
                    if v % 4 == warp:
                        _cp_async_16(
                            s_aos.iterator + sm0 + v * 4,
                            packed_attrs.iterator + gm0 + v * 4,
                        )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if tid < chunk_len:
            if s_gid[tid] >= 0:
                _compute_cofactors_to_smem(s_aos, tid * aos_stride, s_cof, tid * 9)
        cute.arch.sync_threads()

        while chunk_end > 0:
            nxt = cutlass.Int32(1) - cur
            next_end = chunk_start
            has_next = next_end > 0
            next_start = (
                cute.max(cutlass.Int32(0), next_end - chunk_sz) if has_next else cutlass.Int32(0)
            )
            next_len = next_end - next_start if has_next else cutlass.Int32(0)

            if has_next:
                nxt_off = nxt * chunk_sz
                s_whit[nxt * 128 + tid] = cutlass.Int32(0)
                if lane < next_len:
                    g_n = flatten_ids[start + next_start + lane]
                    if warp == 0:
                        s_gid[nxt_off + lane] = g_n
                    if g_n >= 0:
                        sm_n = (nxt_off + lane) * aos_stride
                        gm_n = g_n * aos_stride
                        for v in cutlass.range_constexpr(n_vecs):
                            if v % 4 == warp:
                                _cp_async_16(
                                    s_aos.iterator + sm_n + v * 4,
                                    packed_attrs.iterator + gm_n + v * 4,
                                )
                cute.arch.cp_async_commit_group()

            cur_off = cur * chunk_sz
            cur_wh = cur * 128
            cur_cof_base = cur * chunk_sz * 9
            if chunk_start <= warp_max:
                # Lane j tests staged surfel j against the warp's top and bottom 8x4 halves.
                step_l = chunk_start + lane
                hit_t = False
                hit_b = False
                if lane < chunk_len and step_l <= warp_max:
                    if s_gid[cur_off + lane] >= 0:
                        if cutlass.const_expr(cull):
                            sj = (cur_off + lane) * aos_stride
                            cj = cur_cof_base + lane * 9
                            mx_j = s_aos[sj + 9]
                            my_j = s_aos[sj + 10]
                            op_j = s_aos[sj + 11]
                            hit_t = step_l <= top_max and _2dgs_reaches_rect(
                                s_cof,
                                cj,
                                mx_j,
                                my_j,
                                op_j,
                                rect_cx,
                                rect_cy - cute.Float32(2.0),
                                3.5,
                                1.5,
                            )
                            hit_b = step_l <= bot_max and _2dgs_reaches_rect(
                                s_cof,
                                cj,
                                mx_j,
                                my_j,
                                op_j,
                                rect_cx,
                                rect_cy + cute.Float32(2.0),
                                3.5,
                                1.5,
                            )
                        else:
                            hit_t = step_l <= top_max
                            hit_b = step_l <= bot_max
                live_t = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_t))
                live_b = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_b))
                mine = cutlass.select_(lane >= 16, live_b, live_t)
                live = live_t | live_b
                # Walk the surviving surfels in reverse order. The warp walks them together (the
                # gradients are reduced across it); each lane evaluates its pixels only for the
                # surfels that can reach its half.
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
                        cb = cur_cof_base + k * 9
                        mx = s_aos[sb + 9]
                        my = s_aos[sb + 10]
                        op = s_aos[sb + 11]
                        dx = mx - px_f
                        dx2 = dx * dx
                        dy0 = my - py0_f

                        c20 = s_cof[cb + 6]
                        c21 = s_cof[cb + 7]
                        c22 = s_cof[cb + 8]
                        zx0 = s_cof[cb] + dx * s_cof[cb + 3] - dy0 * c20
                        zy0 = s_cof[cb + 1] + dx * s_cof[cb + 4] - dy0 * c21
                        zz0 = s_cof[cb + 2] + dx * s_cof[cb + 5] - dy0 * c22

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
                                    gw_2d = cute.Float32(FILTER_INV_SQUARE_2DGS) * (dx2 + dy * dy)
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
                                                tf_vabg_a[p] * ra
                                                if cutlass.const_expr(need_tf_vabg)
                                                else cute.Float32(0.0)
                                            )
                                            z_g = cute.Float32(0.0)
                                            for c in cutlass.range_constexpr(cdim):
                                                cc = s_aos[sb + 15 + c]
                                                vc = vr[p, c]
                                                gc_local[c] = gc_local[c] + fac * vc
                                                va_term = va_term + (cc * T_b - buf[p, c] * ra) * vc
                                                buf[p, c] = buf[p, c] + cc * fac
                                                if cutlass.const_expr(c == cdim - 1):
                                                    z_g = cc
                                            if cutlass.const_expr(has_normal_grad):
                                                nor0 = s_aos[sb + 12]
                                                nor1 = s_aos[sb + 13]
                                                nor2 = s_aos[sb + 14]
                                                vn0 = vn0_a[p]
                                                vn1 = vn1_a[p]
                                                vn2 = vn2_a[p]
                                                gn0 = gn0 + fac * vn0
                                                gn1 = gn1 + fac * vn1
                                                gn2 = gn2 + fac * vn2
                                                va_term = va_term + (
                                                    (nor0 * T_b - bn0_a[p] * ra) * vn0
                                                    + (nor1 * T_b - bn1_a[p] * ra) * vn1
                                                    + (nor2 * T_b - bn2_a[p] * ra) * vn2
                                                )
                                                bn0_a[p] = bn0_a[p] + nor0 * fac
                                                bn1_a[p] = bn1_a[p] + nor1 * fac
                                                bn2_a[p] = bn2_a[p] + nor2 * fac

                                            if cutlass.const_expr(distloss):
                                                pref_w = cute.Float32(1.0) - T_b
                                                pref_wz = awz_a[p] - swz_a[p] - fac * z_g
                                                dD_dw = cute.Float32(2.0) * (
                                                    z_g * pref_w
                                                    - pref_wz
                                                    + swz_a[p]
                                                    - z_g * sw_a[p]
                                                )
                                                dD_dz = cute.Float32(2.0) * fac * (pref_w - sw_a[p])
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
                                                    m20 = s_aos[sb + 6]
                                                    m21 = s_aos[sb + 7]
                                                    m22 = s_aos[sb + 8]
                                                    hu0 = px_f * m20 - s_aos[sb]
                                                    hu1 = px_f * m21 - s_aos[sb + 1]
                                                    hu2 = px_f * m22 - s_aos[sb + 2]
                                                    hv0 = py_f * m20 - s_aos[sb + 3]
                                                    hv1 = py_f * m21 - s_aos[sb + 4]
                                                    hv2 = py_f * m22 - s_aos[sb + 5]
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
                                                            v_hu0 * m20 + v_hu1 * m21 + v_hu2 * m22
                                                        )
                                                        pdy = -(
                                                            v_hv0 * m20 + v_hv1 * m21 + v_hv2 * m22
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
                        if lane == 0:
                            s_whit[cur_wh + wslot] = cutlass.Int32(1)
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

            if has_next:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            if lane < chunk_len:
                h0 = s_whit[cur_wh + lane]
                h1 = s_whit[cur_wh + chunk_sz + lane]
                h2 = s_whit[cur_wh + 2 * chunk_sz + lane]
                h3 = s_whit[cur_wh + 3 * chunk_sz + lane]
                if h0 != 0 or h1 != 0 or h2 != 0 or h3 != 0:
                    g_out = s_gid[cur_off + lane]
                    if g_out >= 0:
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
                                gm0_v = _sum_4w_field(s_wgrad, w0, w1, w2, w3, 3, h0, h1, h2, h3)
                                gm1_v = _sum_4w_field(s_wgrad, w0, w1, w2, w3, 4, h0, h1, h2, h3)
                                gm2_v = _sum_4w_field(s_wgrad, w0, w1, w2, w3, 5, h0, h1, h2, h3)
                                gm3_v = _sum_4w_field(s_wgrad, w0, w1, w2, w3, 6, h0, h1, h2, h3)
                                gm4_v = _sum_4w_field(s_wgrad, w0, w1, w2, w3, 7, h0, h1, h2, h3)
                                gm5_v = _sum_4w_field(s_wgrad, w0, w1, w2, w3, 8, h0, h1, h2, h3)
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
                            for c in cutlass.range_constexpr(cdim):
                                _flush_4w_field(
                                    g_colors.iterator + g_out * cdim + c,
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

            if has_next:
                # Overlap next-chunk cofactor compute (warp 0) with flush above -> 2 barriers/chunk!
                nxt_off_c = nxt * chunk_sz
                if tid < next_len:
                    if s_gid[nxt_off_c + tid] >= 0:
                        _compute_cofactors_to_smem(
                            s_aos,
                            (nxt_off_c + tid) * aos_stride,
                            s_cof,
                            (nxt * chunk_sz + tid) * 9,
                        )
                cute.arch.sync_threads()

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
    out_packed: cute.Tensor,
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
):
    if cutlass.const_expr(use_aos) and n_gauss > 0 and n_isects > 0:
        _pack_aos_2dgs_kernel(
            means2d,
            ray_transforms,
            colors,
            opacities,
            normals,
            out_packed,
            n_gauss,
            cdim,
            aos_stride,
            not save_bwd_state,
        ).launch(grid=[(n_gauss + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
        _forward_2dgs_multipix_kernel(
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
        ).launch(grid=[n_images * tiles_x * tiles_y, 1, 1], block=[128, 1, 1], stream=stream)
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
    g_means2d: cute.Tensor,
    g_rt: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_normals: cute.Tensor,
    g_densify: cute.Tensor,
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
):
    n_z = max(n_gauss, 1)
    bg_z = max(n_images * cdim, 1) if cutlass.const_expr(has_bg) else 1
    max_z = max(n_z * max(9, cdim), bg_z)
    z_grid = max(((max_z + 3) // 4 + 255) // 256, 1)
    _zero_2dgs_grads_kernel(
        g_means2d,
        g_rt,
        g_colors,
        g_opacities,
        g_normals,
        g_densify,
        g_bg,
        n_z,
        bg_z,
        cdim,
        has_bg,
    ).launch(grid=[z_grid, 1, 1], block=[256, 1, 1], stream=stream)

    if n_isects > 0 or has_bg:
        if cutlass.const_expr(use_aos):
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
                g_means2d,
                g_rt,
                g_colors,
                g_opacities,
                g_normals,
                g_densify,
                g_bg,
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
            ).launch(grid=[n_images * tiles_x * tiles_y, 1, 1], block=[128, 1, 1], stream=stream)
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
):
    from cutlass.jax import cutlass_call

    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    use_aos = _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, save_bwd_state)
    aos_stride = 16 if cdim == 1 else 20
    packed_elems = max(m_count, 1) * aos_stride if use_aos else 1
    use_lpt = _use_lpt_2dgs(tile_size, n_imgs * tw * th, cdim, m_count, n_isects, save_bwd_state)
    return cutlass_call(
        launch_forward_2dgs,
        compile_key=launch_forward_2dgs,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels * 3,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.int32),
            jax.ShapeDtypeStruct((packed_elems,), jnp.float32),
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
):
    from cutlass.jax import cutlass_call

    m_alloc = max(m_count, 1)
    use_aos = _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, True)
    aos_stride = 16 if cdim == 1 else 20
    use_lpt = _use_lpt_2dgs(tile_size, n_imgs * tw * th, cdim, m_count, n_isects, True)
    return cutlass_call(
        launch_backward_2dgs,
        compile_key=launch_backward_2dgs,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((m_alloc * 2,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 9,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 3,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 2,), jnp.float32),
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
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24),
)
@vary_outputs
def _rast2d_cute_op(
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
    del den, absgrad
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
    )
    order = _tile_order_2dgs(
        off_a, pc_a, tile_size, n_imgs * tw * th, cdim, m_count, n_isects, has_pair_count, False
    )
    rgb, alpha, rnor, distort, med, _, _, _, _ = fwd(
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
        order,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3),
        distort.reshape(n_imgs, height, width, 1),
        med.reshape(n_imgs, height, width, 1),
    )


def _rast2d_cute_fwd(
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
    del den, absgrad
    m2d = m2d.value
    rt = rt.value
    col = col.value
    opa = opa.value
    nor = nor.value
    bg = bg.value
    off_a = off_a.value
    fid_a = fid_a.value
    msk_a = msk_a.value
    pc_a = pc_a.value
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
    )
    order = _tile_order_2dgs(
        off_a, pc_a, tile_size, n_imgs * tw * th, cdim, m_count, n_isects, has_pair_count, True
    )
    rgb, alpha, rnor, distort, med, final_t, accum_wz, last_local, packed_attrs = fwd(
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
        order,
    )
    use_aos = _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, True)
    dummy1 = jnp.zeros((1,), dtype=jnp.float32)
    if use_aos:
        saved_soa = (dummy1, dummy1, dummy1, dummy1, dummy1)
    else:
        saved_soa = (m2d, rt, col, opa, nor)
        packed_attrs = dummy1
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3),
        distort.reshape(n_imgs, height, width, 1),
        med.reshape(n_imgs, height, width, 1),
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
    res,
    cotangents,
):
    del has_pair_count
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
    ) = res
    v_rgb, v_alpha, v_rnor, v_dist, _v_med = cotangents
    SymZero = jax.custom_derivatives.SymbolicZero
    has_normal_grad = not isinstance(v_rnor, SymZero)
    has_alpha_grad = not isinstance(v_alpha, SymZero)
    eff_distloss = distloss and (not isinstance(v_dist, SymZero))
    n_pix = n_imgs * height * width
    v_rgb_arr = (
        jnp.zeros((n_pix * cdim,), dtype=jnp.float32)
        if isinstance(v_rgb, SymZero)
        else v_rgb.astype(jnp.float32).reshape(-1)
    )
    use_aos = _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, True)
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
    )
    gm, grt, gcol, gop, gnor, gden, gbg = bwd(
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
) -> tuple[Array, Array, Array, Array, Array]:
    """CuTe GPU 2DGS rasterizer with SMEM batching, warp-vote skip, and exact custom_vjp."""
    batch_img_shape = isect_offsets.shape[:-2]
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    D = int(colors.shape[-1])
    M = int(opacities.size)
    n_isects = int(flatten_ids.shape[0])
    if n_imgs == 0 or image_width == 0 or image_height == 0 or TH == 0 or TW == 0:
        out_hw = (*batch_img_shape, image_height, image_width)
        return (
            jnp.zeros((*out_hw, D), dtype=jnp.float32),
            jnp.zeros((*out_hw, 1), dtype=jnp.float32),
            jnp.zeros((*out_hw, 3), dtype=jnp.float32),
            jnp.zeros((*out_hw, 1), dtype=jnp.float32),
            jnp.zeros((*out_hw, 1), dtype=jnp.float32),
        )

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

    rgb, alpha, rnor, distort, med = _rast2d_cute_op(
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


__all__ = ["rasterize_2dgs_cute"]
