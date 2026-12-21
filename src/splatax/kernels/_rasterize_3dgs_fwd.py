# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL 3DGS forward rasterization, LPT ordering, culling, and AoS-pack kernels."""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.memory import SmemAllocator

from .._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    SH_C0,
    TRANSMITTANCE_THRESHOLD,
)
from ._common import (
    _C1,
    _C2_0,
    _C2_2,
    _C2_2B,
    _C2_4,
    _C3_0,
    _C3_1,
    _C3_2A,
    _C3_2B,
    _C3_3A,
    _C3_3B,
    _NEG_LOG2E,
    _cp_async_16,
    _i32_as_f32,
    _ld_global_v2_f32,
    _ld_global_v2_i32,
    _ld_shared_v4_f32,
    _st_global_v4_f32,
    _syncthreads_or,
)

_LPT_WARPS = 32


@cute.jit
def _lpt_bucket(offsets: cute.Tensor, tile, n_tiles: int, end_cap):
    """Half-octave bucket of a tile's pair count: 0 for the longest tiles, 31 for empty ones."""
    st = cute.min(cutlass.Int32(offsets[tile]), end_cap)
    en = end_cap
    if tile + 1 < n_tiles:
        en = cute.min(cutlass.Int32(offsets[tile + 1]), end_cap)
    ln = cute.max(en - st, cutlass.Int32(0))
    safe = cute.max(ln, cutlass.Int32(2))
    msb = cutlass.Int32(31) - cutlass.Int32(cute.arch.clz(safe))
    half = (safe >> (msb - 1)) & 1
    b = cutlass.Int32(30) - cute.min(cutlass.Int32(30), 2 * msb + half - 2)
    if ln <= 2:
        b = cutlass.Int32(30)
    if ln <= 0:
        b = cutlass.Int32(31)
    return b


@cute.kernel
def _lpt_tile_order_kernel(
    offsets: cute.Tensor,
    pair_count: cute.Tensor,
    out_order: cute.Tensor,
    n_tiles: int,
    n_isects: int,
    steps: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
):
    """One block of 32 warps sorts the tiles into 32 buckets by pair count (counting sort).

    Each warp owns ``32 * steps`` consecutive tiles: it counts them per bucket, warp 0 turns the
    counts into offsets, and each warp scatters its tiles in order, so the order is the same in
    every run and tiles keep their raster order within a bucket (as the Pallas backend's
    ``mgpu_build_tile_order_lpt``, without its serpentine traversal).
    """
    tid, _, _ = cute.arch.thread_idx()
    lane = tid & 31
    warp = tid >> 5
    smem = SmemAllocator()
    s_cnt = smem.allocate_tensor(
        cutlass.Int32, cute.make_layout(_LPT_WARPS * 32), byte_alignment=16
    )
    s_off = smem.allocate_tensor(cutlass.Int32, cute.make_layout(32), byte_alignment=16)
    end_cap = cutlass.Int32(n_isects)
    if cutlass.const_expr(has_pair_count):
        end_cap = cute.min(
            cute.max(cutlass.Int32(pair_count[0]), cutlass.Int32(0)), cutlass.Int32(n_isects)
        )
    start = warp * (32 * steps)
    limit = cute.min(start + 32 * steps, n_tiles)
    s_cnt[tid] = cutlass.Int32(0)
    cute.arch.sync_threads()

    for i in cutlass.range_constexpr(steps):
        pos = start + i * 32 + lane
        if pos < limit:
            b = _lpt_bucket(offsets, pos, n_tiles, end_cap)
            cute.arch.atomic_add(s_cnt.iterator + warp * 32 + b, cutlass.Int32(1), scope="cta")
    cute.arch.sync_threads()

    # Warp 0, lane = bucket: offsets of each warp within the bucket, then bucket starts.
    if warp == 0:
        total = cutlass.Int32(0)
        for w in cutlass.range_constexpr(_LPT_WARPS):
            cnt = s_cnt[w * 32 + lane]
            s_cnt[w * 32 + lane] = total
            total = total + cnt
        incl = total
        for d in cutlass.range_constexpr(5):
            up = cute.arch.shuffle_sync_up(incl, 1 << d)
            if lane >= (1 << d):
                incl = incl + up
        s_off[lane] = incl - total
    cute.arch.sync_threads()

    below = cutlass.Uint32(cute.arch.lanemask_lt())
    for i in cutlass.range_constexpr(steps):
        pos = start + i * 32 + lane
        in_t = pos < limit
        b = cutlass.Int32(-1)
        if in_t:
            b = _lpt_bucket(offsets, pos, n_tiles, end_cap)
        peers = cutlass.Uint32(cute.arch.match_sync(-1, b))
        lower = peers & below
        slot = warp * 32 + (b & 31)
        prefix = s_cnt[slot]
        cute.arch.sync_warp()
        if in_t and lower == cutlass.Uint32(0):
            s_cnt[slot] = prefix + cutlass.Int32(cute.arch.popc(peers))
        cute.arch.sync_warp()
        if in_t:
            out_order[s_off[b] + prefix + cutlass.Int32(cute.arch.popc(lower))] = pos


@cute.jit
def launch_lpt_tile_order(
    stream: cuda.CUstream,
    offsets: cute.Tensor,
    pair_count: cute.Tensor,
    out_order: cute.Tensor,
    *,
    n_tiles: int,
    n_isects: int,
    steps: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
):
    _lpt_tile_order_kernel(
        offsets, pair_count, out_order, n_tiles, n_isects, steps, has_pair_count
    ).launch(grid=[1, 1, 1], block=[_LPT_WARPS * 32, 1, 1], stream=stream)


@cute.kernel
def _pack_aos_3dgs_kernel(
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    packed_attrs: cute.Tensor,
    radii: cute.Tensor,  # [n_gauss * 2] i32 or vis_words [cdiv(n_gauss, 32)] i32
    n_gauss: int,
    cdim: cutlass.Constexpr,
    aos_stride: cutlass.Constexpr,
    has_radii: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
):
    """Pack SoA rasterizer inputs into 16B-aligned AoS tuples (8 or 12 float32s per Gaussian).

    A 12-float record also carries the Gaussian's `_cull_limit` in slot `_AOS_CULL_SLOT`. With
    ``has_vis_words`` or ``has_radii``, culled rows are skipped without reading their attributes.
    """
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    keep = i < n_gauss
    if cutlass.const_expr(has_vis_words):
        if keep:
            w = cutlass.Uint32(radii[i >> 5])
            keep = ((w >> cutlass.Uint32(i & 31)) & cutlass.Uint32(1)) != cutlass.Uint32(0)
    elif cutlass.const_expr(has_radii):
        if keep:
            r0, r1 = _ld_global_v2_i32(radii.iterator + i * 2)
            keep = r0 > 0 and r1 > 0
    if keep:
        base = i * aos_stride
        c_base = i * cdim
        c0 = conics[i * 3]
        c1 = conics[i * 3 + 1]
        _st_global_v4_f32(
            packed_attrs.iterator + base,
            means2d[i * 2],
            means2d[i * 2 + 1],
            c0,
            c1,
        )
        if cutlass.const_expr(aos_stride == 8):
            c0_v = colors[c_base]
            c1_v = colors[c_base + 1] if cutlass.const_expr(cdim == 2) else cute.Float32(0.0)
            _st_global_v4_f32(
                packed_attrs.iterator + base + 4,
                conics[i * 3 + 2],
                opacities[i],
                c0_v,
                c1_v,
            )
        else:
            c3_v = colors[c_base + 3] if cutlass.const_expr(cdim == 4) else cute.Float32(0.0)
            c2 = conics[i * 3 + 2]
            op = opacities[i]
            _st_global_v4_f32(
                packed_attrs.iterator + base + 4,
                c2,
                op,
                colors[c_base],
                colors[c_base + 1],
            )
            _st_global_v4_f32(
                packed_attrs.iterator + base + 8,
                colors[c_base + 2],
                c3_v,
                _cull_limit(c0, c1, c2, op),
                cute.Float32(0.0),
            )


@cute.kernel
def _pack_aos_3dgs_compact_kernel(
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    vis_order: cute.Tensor,
    vis_count: cute.Tensor,
    packed_attrs: cute.Tensor,
    n_gauss: int,
    cdim: cutlass.Constexpr,
):
    """SMEM-staged coalesced compact AoS pack (12-float record, slot 11 = bitcast gid)."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lim = cute.min(cute.max(vis_count[0], cutlass.Int32(0)), cutlass.Int32(n_gauss))
    vid_base = bidx * 256
    if vid_base < lim:
        n_rows_cta = cute.min(cutlass.Int32(256), lim - vid_base)
        smem = SmemAllocator()
        s_out = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256 * 12), byte_alignment=16)
        if tid < n_rows_cta:
            gid = vis_order[vid_base + tid]
            mx, my = _ld_global_v2_f32(means2d.iterator + gid * 2)
            g3 = gid * 3
            c0 = conics[g3]
            c1 = conics[g3 + 1]
            c2 = conics[g3 + 2]
            op = opacities[gid]
            cb = gid * cdim
            ob = tid * 12
            s_out[ob] = mx
            s_out[ob + 1] = my
            s_out[ob + 2] = c0
            s_out[ob + 3] = c1
            s_out[ob + 4] = c2
            s_out[ob + 5] = op
            s_out[ob + 6] = colors[cb]
            s_out[ob + 7] = colors[cb + 1]
            s_out[ob + 8] = colors[cb + 2]
            s_out[ob + 9] = colors[cb + 3] if cutlass.const_expr(cdim == 4) else cute.Float32(0.0)
            s_out[ob + _AOS_CULL_SLOT] = _cull_limit(c0, c1, c2, op)
            s_out[ob + _AOS_GID_SLOT] = _i32_as_f32(gid)
        cute.arch.sync_threads()
        n_v4 = n_rows_cta * 3
        for p in cutlass.range_constexpr(3):
            idx4 = p * 256 + tid
            if idx4 < n_v4:
                v0, v1, v2, v3 = _ld_shared_v4_f32(s_out.iterator + idx4 * 4)
                _st_global_v4_f32(packed_attrs.iterator + vid_base * 12 + idx4 * 4, v0, v1, v2, v3)


@cute.kernel
def _pack_aos_3dgs_sh3_kernel(
    means2d: cute.Tensor,
    conics: cute.Tensor,
    sh0: cute.Tensor,
    opacities: cute.Tensor,
    vis_order: cute.Tensor,
    vis_count: cute.Tensor,
    means: cute.Tensor,
    viewmat: cute.Tensor,
    shN: cute.Tensor,
    active_deg: cute.Tensor,
    packed_attrs: cute.Tensor,
    n_gauss: int,
):
    """Fused compact AoS + degree-3 SH evaluation (1 thread/visible row, 256 rows/CTA, 0 barriers)."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lim = cute.min(cute.max(vis_count[0], cutlass.Int32(0)), cutlass.Int32(n_gauss))
    cta_base = bidx * 256
    if cta_base < lim:
        vid = cta_base + tid
        if vid < lim:
            gid = vis_order[vid]
            mx, my = _ld_global_v2_f32(means2d.iterator + gid * 2)
            g3 = gid * 3
            c0 = conics[g3]
            c1 = conics[g3 + 1]
            c2 = conics[g3 + 2]
            op = opacities[gid]
            r0 = cute.Float32(SH_C0) * sh0[g3]
            r1 = cute.Float32(SH_C0) * sh0[g3 + 1]
            r2 = cute.Float32(SH_C0) * sh0[g3 + 2]

            act_deg = active_deg[0]
            if act_deg >= 1:
                ocx = viewmat[0] * viewmat[3] + viewmat[4] * viewmat[7] + viewmat[8] * viewmat[11]
                ocy = viewmat[1] * viewmat[3] + viewmat[5] * viewmat[7] + viewmat[9] * viewmat[11]
                ocz = viewmat[2] * viewmat[3] + viewmat[6] * viewmat[7] + viewmat[10] * viewmat[11]
                vx = means[g3] + ocx
                vy = means[g3 + 1] + ocy
                vz = means[g3 + 2] + ocz
                n2 = vx * vx + vy * vy + vz * vz
                inv_n = cute.rsqrt(n2) if n2 > cute.Float32(1e-24) else cute.Float32(0.0)
                x = vx * inv_n
                y = vy * inv_n
                z = vz * inv_n
                shb = gid * 45

                bk = cute.Float32(-_C1) * y
                r0 = r0 + bk * shN[shb]
                r1 = r1 + bk * shN[shb + 1]
                r2 = r2 + bk * shN[shb + 2]
                bk = cute.Float32(_C1) * z
                r0 = r0 + bk * shN[shb + 3]
                r1 = r1 + bk * shN[shb + 4]
                r2 = r2 + bk * shN[shb + 5]
                bk = cute.Float32(-_C1) * x
                r0 = r0 + bk * shN[shb + 6]
                r1 = r1 + bk * shN[shb + 7]
                r2 = r2 + bk * shN[shb + 8]

                if act_deg >= 2:
                    xx = x * x
                    yy = y * y
                    zz = z * z
                    xy = x * y
                    yz = y * z
                    xz = x * z
                    c1_b = xx - yy

                    bk = cute.Float32(_C2_0) * xy
                    r0 = r0 + bk * shN[shb + 9]
                    r1 = r1 + bk * shN[shb + 10]
                    r2 = r2 + bk * shN[shb + 11]
                    bk = cute.Float32(-_C2_0) * yz
                    r0 = r0 + bk * shN[shb + 12]
                    r1 = r1 + bk * shN[shb + 13]
                    r2 = r2 + bk * shN[shb + 14]
                    bk = cute.Float32(_C2_2) * zz - cute.Float32(_C2_2B)
                    r0 = r0 + bk * shN[shb + 15]
                    r1 = r1 + bk * shN[shb + 16]
                    r2 = r2 + bk * shN[shb + 17]
                    bk = cute.Float32(-_C2_0) * xz
                    r0 = r0 + bk * shN[shb + 18]
                    r1 = r1 + bk * shN[shb + 19]
                    r2 = r2 + bk * shN[shb + 20]
                    bk = cute.Float32(_C2_4) * c1_b
                    r0 = r0 + bk * shN[shb + 21]
                    r1 = r1 + bk * shN[shb + 22]
                    r2 = r2 + bk * shN[shb + 23]

                    if act_deg >= 3:
                        s1_b = cute.Float32(2.0) * xy
                        c2_b = x * c1_b - y * s1_b
                        s2_b = x * s1_b + y * c1_b
                        z_t = cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)

                        bk = cute.Float32(_C3_0) * s2_b
                        r0 = r0 + bk * shN[shb + 24]
                        r1 = r1 + bk * shN[shb + 25]
                        r2 = r2 + bk * shN[shb + 26]
                        bk = cute.Float32(_C3_1) * z * s1_b
                        r0 = r0 + bk * shN[shb + 27]
                        r1 = r1 + bk * shN[shb + 28]
                        r2 = r2 + bk * shN[shb + 29]
                        bk = z_t * y
                        r0 = r0 + bk * shN[shb + 30]
                        r1 = r1 + bk * shN[shb + 31]
                        r2 = r2 + bk * shN[shb + 32]
                        bk = z * (cute.Float32(_C3_3A) * zz - cute.Float32(_C3_3B))
                        r0 = r0 + bk * shN[shb + 33]
                        r1 = r1 + bk * shN[shb + 34]
                        r2 = r2 + bk * shN[shb + 35]
                        bk = z_t * x
                        r0 = r0 + bk * shN[shb + 36]
                        r1 = r1 + bk * shN[shb + 37]
                        r2 = r2 + bk * shN[shb + 38]
                        bk = cute.Float32(_C3_1) * z * c1_b
                        r0 = r0 + bk * shN[shb + 39]
                        r1 = r1 + bk * shN[shb + 40]
                        r2 = r2 + bk * shN[shb + 41]
                        bk = cute.Float32(_C3_0) * c2_b
                        r0 = r0 + bk * shN[shb + 42]
                        r1 = r1 + bk * shN[shb + 43]
                        r2 = r2 + bk * shN[shb + 44]

            r0 = cute.arch.fmax(r0 + cute.Float32(0.5), cute.Float32(0.0))
            r1 = cute.arch.fmax(r1 + cute.Float32(0.5), cute.Float32(0.0))
            r2 = cute.arch.fmax(r2 + cute.Float32(0.5), cute.Float32(0.0))
            base = vid * 12
            _st_global_v4_f32(packed_attrs.iterator + base, mx, my, c0, c1)
            _st_global_v4_f32(packed_attrs.iterator + base + 4, c2, op, r0, r1)
            _st_global_v4_f32(
                packed_attrs.iterator + base + 8,
                r2,
                cute.Float32(0.0),
                _cull_limit(c0, c1, c2, op),
                _i32_as_f32(gid),
            )


# Margins that keep `_cull_limit` and `_rect_min_sigma_le` conservative in float32.
_CULL_Q_MAX = 1.0e4


_CULL_SIGMA_REL = 4.0e-6


_CULL_SIGMA_ABS = 1.0e-3


_CULL_EXTENT_REL = 2.0e-3


_CULL_EXTENT_ABS = 1.0e-3


# Padding slots of a 12-float AoS record: slot 10 holds `_cull_limit`, slot 11 holds the
# bitcast original flat Gaussian ID when compact visible indexing is active.
_AOS_CULL_SLOT = 10


_AOS_GID_SLOT = 11


@cute.jit
def _cull_limit(c0, c1, c2, op):
    """Largest ``sigma`` at which a Gaussian can still pass ``ALPHA_THRESHOLD``, widened for float32.

    A pixel is blended where ``sigma <= s`` with ``s = ln(op / ALPHA_THRESHOLD)``. The kernels
    compute ``sigma`` in float32 with a relative error of up to about ``3e-6 q``,
    ``q = c0 c2 / det``, so ``s`` is widened by ``_CULL_SIGMA_REL * q`` and ``_CULL_EXTENT_REL``.
    ``+inf`` marks a conic that is not positive definite, not finite, or has ``q`` above
    ``_CULL_Q_MAX`` (never culled), and ``-inf`` one with ``op <= 0`` (never blended). Same bound
    as ``_mlir_cull_limit`` of the Pallas backend.
    """
    cc = c0 * c2
    det = cc - c1 * c1
    inv = cute.arch.rcp_approx(det)
    s2 = (
        cute.Float32(2.0 * math.log(2.0)) * cute.log2(op * cute.Float32(1.0 / ALPHA_THRESHOLD))
        + cute.Float32(2.0 * _CULL_SIGMA_ABS)
    ) * cute.arch.rcp_approx(cute.Float32(1.0) - cute.Float32(_CULL_SIGMA_REL) * (cc * inv))
    pos_def = (
        c0 > cute.Float32(0.0) and det > cute.Float32(0.0) and cc < cute.Float32(_CULL_Q_MAX) * det
    )
    limit = cutlass.select_(
        pos_def, cute.Float32(0.5 * (1.0 + _CULL_EXTENT_REL)) * s2, cute.Float32(math.inf)
    )
    return cutlass.select_(op <= cute.Float32(0.0), cute.Float32(-math.inf), limit)


@cute.jit
def _rect_min_sigma_le(
    mx, my, c0, c1, c2, limit, cx, cy, hx: cutlass.Constexpr, hy: cutlass.Constexpr
):
    """Whether the Gaussian can be blended at a pixel centre within ``(cx +- hx, cy +- hy)``.

    Compares the minimum of ``sigma`` over the box with `_cull_limit`. The minimum lies at the
    point whose x minimizes ``sigma`` along the row through the clamped centre and whose y
    minimizes it along the column through the clamped centre: moving both coordinates away from
    the clamped centre would need ``c1**2 >= c0 * c2`` (same test as the Pallas backend's
    ``_mlir_ellipse_min_sigma_le``). A limit of ``+inf`` always passes.
    """
    x_lo = cx - cute.Float32(hx + _CULL_EXTENT_ABS)
    x_hi = cx + cute.Float32(hx + _CULL_EXTENT_ABS)
    y_lo = cy - cute.Float32(hy + _CULL_EXTENT_ABS)
    y_hi = cy + cute.Float32(hy + _CULL_EXTENT_ABS)
    xe = cute.arch.fmin(cute.arch.fmax(mx, x_lo), x_hi)
    ye = cute.arch.fmin(cute.arch.fmax(my, y_lo), y_hi)
    py_v = cute.arch.fmin(
        cute.arch.fmax(c1 * cute.arch.rcp_approx(c2) * (mx - xe) + my, y_lo), y_hi
    )
    px_h = cute.arch.fmin(
        cute.arch.fmax(c1 * cute.arch.rcp_approx(c0) * (my - ye) + mx, x_lo), x_hi
    )
    dx = mx - px_h
    dy = my - py_v
    s_min = c1 * (dx * dy) + cute.Float32(0.5) * (c0 * (dx * dx) + c2 * (dy * dy))
    return limit == cute.Float32(math.inf) or s_min <= limit


@cute.jit
def _rect_min_sigma_le_pair_x(
    mx,
    my,
    c0,
    c1,
    c2,
    limit,
    cx,
    cy,
    shift: cutlass.Constexpr,
    hx: cutlass.Constexpr,
    hy: cutlass.Constexpr,
):
    """Dual `_rect_min_sigma_le` for ``(cx - shift, cy)`` and ``(cx + shift, cy)`` sharing y/rcp."""
    y_lo = cy - cute.Float32(hy + _CULL_EXTENT_ABS)
    y_hi = cy + cute.Float32(hy + _CULL_EXTENT_ABS)
    ye = cute.arch.fmin(cute.arch.fmax(my, y_lo), y_hi)
    px_h_raw = c1 * cute.arch.rcp_approx(c0) * (my - ye) + mx
    c1_rcp_c2 = c1 * cute.arch.rcp_approx(c2)
    is_inf = limit == cute.Float32(math.inf)

    x_lo_l = (cx - cute.Float32(shift)) - cute.Float32(hx + _CULL_EXTENT_ABS)
    x_hi_l = (cx - cute.Float32(shift)) + cute.Float32(hx + _CULL_EXTENT_ABS)
    xe_l = cute.arch.fmin(cute.arch.fmax(mx, x_lo_l), x_hi_l)
    py_v_l = cute.arch.fmin(cute.arch.fmax(c1_rcp_c2 * (mx - xe_l) + my, y_lo), y_hi)
    px_h_l = cute.arch.fmin(cute.arch.fmax(px_h_raw, x_lo_l), x_hi_l)
    dx_l = mx - px_h_l
    dy_l = my - py_v_l
    s_l = c1 * (dx_l * dy_l) + cute.Float32(0.5) * (c0 * (dx_l * dx_l) + c2 * (dy_l * dy_l))

    x_lo_r = (cx + cute.Float32(shift)) - cute.Float32(hx + _CULL_EXTENT_ABS)
    x_hi_r = (cx + cute.Float32(shift)) + cute.Float32(hx + _CULL_EXTENT_ABS)
    xe_r = cute.arch.fmin(cute.arch.fmax(mx, x_lo_r), x_hi_r)
    py_v_r = cute.arch.fmin(cute.arch.fmax(c1_rcp_c2 * (mx - xe_r) + my, y_lo), y_hi)
    px_h_r = cute.arch.fmin(cute.arch.fmax(px_h_raw, x_lo_r), x_hi_r)
    dx_r = mx - px_h_r
    dy_r = my - py_v_r
    s_r = c1 * (dx_r * dy_r) + cute.Float32(0.5) * (c0 * (dx_r * dx_r) + c2 * (dy_r * dy_r))

    return (is_inf or s_l <= limit), (is_inf or s_r <= limit)


@cute.jit
def _rect_min_sigma_le_pair_y(
    mx,
    my,
    c0,
    c1,
    c2,
    limit,
    cx,
    cy,
    shift: cutlass.Constexpr,
    hx: cutlass.Constexpr,
    hy: cutlass.Constexpr,
):
    """Dual `_rect_min_sigma_le` for ``(cx, cy - shift)`` and ``(cx, cy + shift)`` sharing x/rcp."""
    x_lo = cx - cute.Float32(hx + _CULL_EXTENT_ABS)
    x_hi = cx + cute.Float32(hx + _CULL_EXTENT_ABS)
    xe = cute.arch.fmin(cute.arch.fmax(mx, x_lo), x_hi)
    py_v_raw = c1 * cute.arch.rcp_approx(c2) * (mx - xe) + my
    c1_rcp_c0 = c1 * cute.arch.rcp_approx(c0)
    is_inf = limit == cute.Float32(math.inf)

    y_lo_t = (cy - cute.Float32(shift)) - cute.Float32(hy + _CULL_EXTENT_ABS)
    y_hi_t = (cy - cute.Float32(shift)) + cute.Float32(hy + _CULL_EXTENT_ABS)
    ye_t = cute.arch.fmin(cute.arch.fmax(my, y_lo_t), y_hi_t)
    px_h_t = cute.arch.fmin(cute.arch.fmax(c1_rcp_c0 * (my - ye_t) + mx, x_lo), x_hi)
    py_v_t = cute.arch.fmin(cute.arch.fmax(py_v_raw, y_lo_t), y_hi_t)
    dx_t = mx - px_h_t
    dy_t = my - py_v_t
    s_t = c1 * (dx_t * dy_t) + cute.Float32(0.5) * (c0 * (dx_t * dx_t) + c2 * (dy_t * dy_t))

    y_lo_b = (cy + cute.Float32(shift)) - cute.Float32(hy + _CULL_EXTENT_ABS)
    y_hi_b = (cy + cute.Float32(shift)) + cute.Float32(hy + _CULL_EXTENT_ABS)
    ye_b = cute.arch.fmin(cute.arch.fmax(my, y_lo_b), y_hi_b)
    px_h_b = cute.arch.fmin(cute.arch.fmax(c1_rcp_c0 * (my - ye_b) + mx, x_lo), x_hi)
    py_v_b = cute.arch.fmin(cute.arch.fmax(py_v_raw, y_lo_b), y_hi_b)
    dx_b = mx - px_h_b
    dy_b = my - py_v_b
    s_b = c1 * (dx_b * dy_b) + cute.Float32(0.5) * (c0 * (dx_b * dx_b) + c2 * (dy_b * dy_b))

    return (is_inf or s_t <= limit), (is_inf or s_b <= limit)


@cute.kernel
def _forward_3dgs_kernel(
    means2d: cute.Tensor,  # [M * 2] f32
    conics: cute.Tensor,  # [M * 3] f32
    colors: cute.Tensor,  # [M * D] f32
    opacities: cute.Tensor,  # [M] f32
    packed_attrs: cute.Tensor,  # [M * aos_stride] f32 (or [1])
    offsets: cute.Tensor,  # [I * TH * TW] i64/i32
    flatten_ids: cute.Tensor,  # [n_isects] i32
    backgrounds: cute.Tensor,  # [I * D] f32 (or [1])
    masks: cute.Tensor,  # [I * TH * TW] i8 (or [1])
    pair_count: cute.Tensor,  # [1] i32 (unused when has_pair_count=False)
    tile_order: cute.Tensor,  # [I * TH * TW] i32 block -> tile (or [1] when use_lpt=False)
    out_rgb: cute.Tensor,  # [I * H * W * D] f32
    out_alpha: cute.Tensor,  # [I * H * W] f32
    out_final_t: cute.Tensor,  # [I * H * W] f32
    out_last_local: cute.Tensor,  # [I * H * W] i32 (-1 if no hits)
    ckpt_cnt: cute.Tensor,  # [1] i32 Split-K slot counter, zero at launch (or [1] unused)
    ckpt_meta: cute.Tensor,  # [2 * split_ckpts] i32 (tile, boundary) per slot (or [1])
    ckpt_buf: cute.Tensor,  # [split_ckpts * (1 + D) * 256] f32 T and colour per pixel (or [1])
    tile_lseg: cute.Tensor,  # [I * TH * TW] i32 last checkpointed boundary per tile (or [1])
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
    has_pair_count: cutlass.Constexpr,
    save_bwd_state: cutlass.Constexpr,
    use_aos: cutlass.Constexpr,
    aos_stride: cutlass.Constexpr,
    block_sz: cutlass.Constexpr,
    use_lpt: cutlass.Constexpr,
    split_ckpts: cutlass.Constexpr,
    split_stride: cutlass.Constexpr,
):
    """16x16 (or smaller) tile forward rasterizer.

    With ``split_ckpts`` (Split-K backward, 16x16 AoS path), a tile that goes on past a
    multiple of ``split_stride`` entries stores each pixel's transmittance and colour there in a
    checkpoint slot, so that the backward pass can process the entries before it in a separate
    block. ``tile_lseg`` receives the last checkpointed boundary of each tile (0 if none).
    """
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    if cutlass.const_expr(use_lpt):
        tile_global = cutlass.Int32(tile_order[tile_global])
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
        fwd_batch: cutlass.Constexpr = (
            (64 if tile_size == 16 else 32) if use_aos else (64 if block_sz >= 64 else block_sz)
        )
        smem = SmemAllocator()
        in_tile = tid < pixels_per_tile
        if cutlass.const_expr(tile_size == 16):
            # Each warp shades 8x4 pixels; each half-warp a 4x4 block of them (lanes 0-15 the
            # left one), so that the AoS path can cull the two blocks separately.
            warp = tid // 32
            px = tx * 16 + (warp & 1) * 8 + (lane >> 4) * 4 + (lane & 3)
            py = ty * 16 + (warp >> 1) * 4 + ((lane >> 2) & 3)
        else:
            ly = tid // tile_size
            px = tx * tile_size + (tid - ly * tile_size)
            py = ty * tile_size + ly
        in_image = in_tile and px < width and py < height
        px_f = cute.Float32(px) + 0.5
        py_f = cute.Float32(py) + 0.5

        use_scalar_acc: cutlass.Constexpr = use_aos and (tile_size == 16) and (cdim <= 4)
        if cutlass.const_expr(use_scalar_acc):
            acc0 = cute.Float32(0.0)
            acc1 = cute.Float32(0.0)
            acc2 = cute.Float32(0.0)
            acc3 = cute.Float32(0.0)
        else:
            acc = cute.make_rmem_tensor(cdim, cutlass.Float32)
            for c in cutlass.range_constexpr(cdim):
                acc[c] = cute.Float32(0.0)
        T = cute.Float32(1.0)
        last_local = cutlass.Int32(-1)
        done = not in_image

        if cutlass.const_expr(use_aos):
            n_vecs: cutlass.Constexpr = aos_stride // 4
            n_warps_blk: cutlass.Constexpr = block_sz // 32
            warp_i = tid >> 5
            s_gid = smem.allocate_tensor(
                cutlass.Int32, cute.make_layout(2 * fwd_batch), byte_alignment=16
            )
            s_aos = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout(2 * fwd_batch * aos_stride), byte_alignment=16
            )
            # Keep block/warp-uniform metadata in SMEM rather than per-thread live registers
            # across the inner blending loop so ptxas stays <= 40 regs with zero spills.
            s_meta_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4), byte_alignment=16)
            s_meta_f = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout(16), byte_alignment=16
            )
            if tid == 0:
                s_meta_i[0] = cutlass.Int32(0)  # s_ck slot
                s_meta_i[1] = tile_global
                s_meta_i[2] = start
                s_meta_i[3] = end - start
                if cutlass.const_expr(split_ckpts > 0):
                    tile_lseg[tile_global] = cutlass.Int32(0)
            if cutlass.const_expr(tile_size == 16):
                if lane == 0:
                    s_meta_f[warp_i] = cute.Float32(tx * 16 + (warp_i & 1) * 8) + cute.Float32(4.0)
                    s_meta_f[8 + warp_i] = cute.Float32(ty * 16 + (warp_i >> 1) * 4) + cute.Float32(
                        2.0
                    )
            cute.arch.sync_threads()

            end_rel = s_meta_i[3]
            if end_rel > 0:
                cur = cutlass.Int32(0)
                rel_base = cutlass.Int32(0)
                batch_len = cute.min(cutlass.Int32(fwd_batch), end_rel)
                if cutlass.const_expr(tile_size == 16):
                    # 64 threads load 1 flatten_id each (no 3x redundant loads) and issue all
                    # 16B cp.async copies for that Gaussian.
                    if tid < batch_len:
                        g0 = flatten_ids[s_meta_i[2] + tid]
                        s_gid[tid] = g0
                        if g0 >= 0:
                            for v_i in cutlass.range_constexpr(n_vecs):
                                _cp_async_16(
                                    s_aos.iterator + tid * aos_stride + v_i * 4,
                                    packed_attrs.iterator + g0 * aos_stride + v_i * 4,
                                )
                else:
                    if warp_i < n_vecs and lane < batch_len:
                        g0 = flatten_ids[s_meta_i[2] + lane]
                        if warp_i == 0:
                            s_gid[lane] = g0
                        if g0 >= 0:
                            sm_b = lane * aos_stride
                            gm_b = g0 * aos_stride
                            if cutlass.const_expr(n_warps_blk >= n_vecs):
                                _cp_async_16(
                                    s_aos.iterator + sm_b + warp_i * 4,
                                    packed_attrs.iterator + gm_b + warp_i * 4,
                                )
                            else:
                                for v in cutlass.range_constexpr(n_vecs):
                                    if v % n_warps_blk == warp_i:
                                        _cp_async_16(
                                            s_aos.iterator + sm_b + v * 4,
                                            packed_attrs.iterator + gm_b + v * 4,
                                        )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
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
                        if cutlass.const_expr(tile_size == 16):
                            if tid < next_len:
                                g_n = flatten_ids[s_meta_i[2] + next_rel + tid]
                                s_gid[nxt_off + tid] = g_n
                                if g_n >= 0:
                                    for v_i in cutlass.range_constexpr(n_vecs):
                                        _cp_async_16(
                                            s_aos.iterator + (nxt_off + tid) * aos_stride + v_i * 4,
                                            packed_attrs.iterator + g_n * aos_stride + v_i * 4,
                                        )
                        else:
                            if warp_i < n_vecs and lane < next_len:
                                g_n = flatten_ids[s_meta_i[2] + next_rel + lane]
                                if warp_i == 0:
                                    s_gid[nxt_off + lane] = g_n
                                if g_n >= 0:
                                    sm_n = (nxt_off + lane) * aos_stride
                                    gm_n = g_n * aos_stride
                                    if cutlass.const_expr(n_warps_blk >= n_vecs):
                                        _cp_async_16(
                                            s_aos.iterator + sm_n + warp_i * 4,
                                            packed_attrs.iterator + gm_n + warp_i * 4,
                                        )
                                    else:
                                        for v in cutlass.range_constexpr(n_vecs):
                                            if v % n_warps_blk == warp_i:
                                                _cp_async_16(
                                                    s_aos.iterator + sm_n + v * 4,
                                                    packed_attrs.iterator + gm_n + v * 4,
                                                )
                        cute.arch.cp_async_commit_group()

                    cur_off = cur * fwd_batch
                    if cutlass.const_expr(tile_size == 16):
                        # Process 64 staged Gaussians in two halves of 32. Lane j tests Gaussian
                        # j of the half against the warp's two 4x4 pixel blocks, and each
                        # half-warp then walks only the Gaussians that can reach its block.
                        for h_i in cutlass.range_constexpr(2):
                            if cute.arch.vote_any_sync(not done):
                                h_off = h_i * 32
                                slot_j = h_off + lane
                                hit_l = False
                                hit_r = False
                                neg = False
                                if slot_j < batch_len:
                                    if s_gid[cur_off + slot_j] < 0:
                                        neg = True
                                    else:
                                        st = (cur_off + slot_j) * aos_stride
                                        mx_j, my_j, c0_j, c1_j = _ld_shared_v4_f32(
                                            s_aos.iterator + st
                                        )
                                        c2_j = s_aos[st + 4]
                                        if cutlass.const_expr(aos_stride == 12):
                                            lim_j = s_aos[st + _AOS_CULL_SLOT]
                                        else:
                                            lim_j = _cull_limit(c0_j, c1_j, c2_j, s_aos[st + 5])
                                        w_cx_j = s_meta_f[tid >> 5]
                                        w_cy_j = s_meta_f[8 + (tid >> 5)]
                                        hit_l, hit_r = _rect_min_sigma_le_pair_x(
                                            mx_j,
                                            my_j,
                                            c0_j,
                                            c1_j,
                                            c2_j,
                                            lim_j,
                                            w_cx_j,
                                            w_cy_j,
                                            2.0,
                                            1.5,
                                            1.5,
                                        )
                                neg_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(neg))
                                live_l = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_l))
                                live_r = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_r))
                                live = cutlass.select_(lane >= 16, live_r, live_l)
                                if neg_mask != cutlass.Uint32(0):
                                    # A negative id ends every pixel's list: blend only the
                                    # Gaussians staged before the first one, then stop.
                                    n_before = cutlass.Int32(
                                        cute.arch.clz(cute.arch.brev(neg_mask))
                                    )
                                    live = live & (
                                        (cutlass.Uint32(1) << cutlass.Uint32(n_before))
                                        - cutlass.Uint32(1)
                                    )
                                while live != cutlass.Uint32(0) and not done:
                                    k_bit = cutlass.Int32(cute.arch.clz(cute.arch.brev(live)))
                                    live = live & (live - cutlass.Uint32(1))
                                    k = h_off + k_bit
                                    sb = (cur_off + k) * aos_stride
                                    mx, my, c0, c1 = _ld_shared_v4_f32(s_aos.iterator + sb)
                                    c2, op, col0, col1 = _ld_shared_v4_f32(s_aos.iterator + sb + 4)
                                    dx = mx - px_f
                                    dy = my - py_f
                                    sigma = (
                                        cute.Float32(0.5) * (c0 * dx * dx + c2 * dy * dy)
                                        + c1 * dx * dy
                                    )
                                    alpha = cute.arch.fmin(
                                        cute.Float32(MAX_ALPHA),
                                        op * cute.exp2(cute.Float32(_NEG_LOG2E) * sigma),
                                    )
                                    hit = sigma >= cute.Float32(0.0) and alpha >= cute.Float32(
                                        ALPHA_THRESHOLD
                                    )
                                    next_T = T * (cute.Float32(1.0) - alpha)
                                    keep = next_T > cute.Float32(TRANSMITTANCE_THRESHOLD)
                                    if hit and keep:
                                        fac = alpha * T
                                        if cutlass.const_expr(use_scalar_acc):
                                            acc0 = acc0 + fac * col0
                                            if cutlass.const_expr(cdim >= 2):
                                                acc1 = acc1 + fac * col1
                                            if cutlass.const_expr(cdim >= 3):
                                                acc2 = acc2 + fac * s_aos[sb + 8]
                                            if cutlass.const_expr(cdim >= 4):
                                                acc3 = acc3 + fac * s_aos[sb + 9]
                                        else:
                                            acc[0] = acc[0] + fac * col0
                                            if cutlass.const_expr(cdim >= 2):
                                                acc[1] = acc[1] + fac * col1
                                            for c in cutlass.range_constexpr(2, cdim):
                                                acc[c] = acc[c] + fac * s_aos[sb + 6 + c]
                                        T = next_T
                                        last_local = rel_base + k
                                    done = done or (hit and not keep)
                                if neg_mask != cutlass.Uint32(0):
                                    done = True
                    else:
                        if not done:
                            k = cutlass.Int32(0)
                            while k < batch_len and not done:
                                g = s_gid[cur_off + k]
                                if g < 0:
                                    done = True
                                else:
                                    sb = (cur_off + k) * aos_stride
                                    dx = s_aos[sb] - px_f
                                    dy = s_aos[sb + 1] - py_f
                                    c0 = s_aos[sb + 2]
                                    c1 = s_aos[sb + 3]
                                    c2 = s_aos[sb + 4]
                                    op = s_aos[sb + 5]
                                    sigma = (
                                        cute.Float32(0.5) * (c0 * dx * dx + c2 * dy * dy)
                                        + c1 * dx * dy
                                    )
                                    if sigma >= cute.Float32(0.0):
                                        alpha = cute.arch.fmin(
                                            cute.Float32(MAX_ALPHA),
                                            op * cute.exp2(cute.Float32(_NEG_LOG2E) * sigma),
                                        )
                                        if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                            next_T = T * (cute.Float32(1.0) - alpha)
                                            if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                                done = True
                                            else:
                                                fac = alpha * T
                                                for c in cutlass.range_constexpr(cdim):
                                                    acc[c] = acc[c] + fac * s_aos[sb + 6 + c]
                                                T = next_T
                                                last_local = rel_base + k
                                k += 1

                    if has_next:
                        cute.arch.cp_async_wait_group(0)
                    block_active = _syncthreads_or(
                        cutlass.Int32(0) if done else cutlass.Int32(1)
                    ) != cutlass.Int32(0)
                    if cutlass.const_expr(split_ckpts > 0):
                        # The tile goes on past a split_stride boundary: checkpoint the state
                        # after the entries before it (block-uniform condition).
                        if (
                            has_next
                            and block_active
                            and (next_rel & (split_stride - 1)) == cutlass.Int32(0)
                        ):
                            if tid == 0:
                                s_meta_i[0] = cute.arch.atomic_add(
                                    ckpt_cnt.iterator, cutlass.Int32(1)
                                )
                            cute.arch.sync_threads()
                            ci = s_meta_i[0]
                            if ci < split_ckpts:
                                if tid == 0:
                                    tg_ck = s_meta_i[1]
                                    ckpt_meta[ci * 2] = tg_ck
                                    ckpt_meta[ci * 2 + 1] = next_rel
                                    tile_lseg[tg_ck] = next_rel
                                # Row-major pixel index in the tile (see the 16x16 layout above).
                                w_t = tid >> 5
                                l_t = tid & 31
                                lpix = (((w_t >> 1) * 4 + ((l_t >> 2) & 3)) * 16) + (
                                    (w_t & 1) * 8 + (l_t >> 4) * 4 + (l_t & 3)
                                )
                                ck_base = ci * ((1 + cdim) * 256) + lpix
                                ckpt_buf[ck_base] = T
                                if cutlass.const_expr(use_scalar_acc):
                                    ckpt_buf[ck_base + 256] = acc0
                                    if cutlass.const_expr(cdim >= 2):
                                        ckpt_buf[ck_base + 512] = acc1
                                    if cutlass.const_expr(cdim >= 3):
                                        ckpt_buf[ck_base + 768] = acc2
                                    if cutlass.const_expr(cdim >= 4):
                                        ckpt_buf[ck_base + 1024] = acc3
                                else:
                                    for c in cutlass.range_constexpr(cdim):
                                        ckpt_buf[ck_base + (1 + c) * 256] = acc[c]
                    cur = nxt
                    rel_base = next_rel
                    batch_len = next_len
                    end_rel = s_meta_i[3]
        else:
            s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(fwd_batch))
            s_mx = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
            s_my = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
            s_c0 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
            s_c1 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
            s_c2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
            s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))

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
                        s_c0[tid] = conics[g * 3]
                        s_c1[tid] = conics[g * 3 + 1]
                        s_c2[tid] = conics[g * 3 + 2]
                        s_op[tid] = opacities[g]
                cute.arch.sync_threads()

                if not done:
                    k = cutlass.Int32(0)
                    while k < batch_len and not done:
                        g = s_gid[k]
                        if g < 0:
                            done = True
                        else:
                            dx = s_mx[k] - px_f
                            dy = s_my[k] - py_f
                            sigma = (
                                cute.Float32(0.5) * (s_c0[k] * dx * dx + s_c2[k] * dy * dy)
                                + s_c1[k] * dx * dy
                            )
                            if sigma >= cute.Float32(0.0):
                                alpha = cute.min(
                                    cute.Float32(MAX_ALPHA),
                                    s_op[k] * cute.exp2(cute.Float32(_NEG_LOG2E) * sigma),
                                )
                                if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                    next_T = T * (cute.Float32(1.0) - alpha)
                                    if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                        done = True
                                    else:
                                        fac = alpha * T
                                        base_c = g * cdim
                                        for c in cutlass.range_constexpr(cdim):
                                            acc[c] = acc[c] + fac * colors[base_c + c]
                                        T = next_T
                                        last_local = (batch_start - start) + k
                        k += 1

                block_active = _syncthreads_or(
                    cutlass.Int32(0) if done else cutlass.Int32(1)
                ) != cutlass.Int32(0)
                batch_start += fwd_batch

        if cutlass.const_expr(use_scalar_acc):
            px_ep = cutlass.Int32(px_f)
            py_ep = cutlass.Int32(py_f)
            if px_ep < width and py_ep < height:
                tg_ep = s_meta_i[1]
                img_ep = tg_ep // num_tiles_per_img
                pix_idx = (img_ep * height + py_ep) * width + px_ep
                v0 = acc0
                if cutlass.const_expr(has_bg):
                    v0 = v0 + T * backgrounds[img_ep * cdim]
                out_rgb[pix_idx * cdim] = v0
                if cutlass.const_expr(cdim >= 2):
                    v1 = acc1
                    if cutlass.const_expr(has_bg):
                        v1 = v1 + T * backgrounds[img_ep * cdim + 1]
                    out_rgb[pix_idx * cdim + 1] = v1
                if cutlass.const_expr(cdim >= 3):
                    v2 = acc2
                    if cutlass.const_expr(has_bg):
                        v2 = v2 + T * backgrounds[img_ep * cdim + 2]
                    out_rgb[pix_idx * cdim + 2] = v2
                if cutlass.const_expr(cdim >= 4):
                    v3 = acc3
                    if cutlass.const_expr(has_bg):
                        v3 = v3 + T * backgrounds[img_ep * cdim + 3]
                    out_rgb[pix_idx * cdim + 3] = v3
                out_alpha[pix_idx] = cute.Float32(1.0) - T
                if cutlass.const_expr(save_bwd_state):
                    out_final_t[pix_idx] = T
                    out_last_local[pix_idx] = last_local
        elif in_image:
            pix_idx = (img_id * height + py) * width + px
            for c in cutlass.range_constexpr(cdim):
                val = acc[c]
                if cutlass.const_expr(has_bg):
                    val = val + T * backgrounds[img_id * cdim + c]
                out_rgb[pix_idx * cdim + c] = val
            out_alpha[pix_idx] = cute.Float32(1.0) - T
            if cutlass.const_expr(save_bwd_state):
                out_final_t[pix_idx] = T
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
                T = cute.Float32(1.0)
                last_local = cutlass.Int32(-1)
                idx = start
                done = False
                while idx < end and not done:
                    g = flatten_ids[idx]
                    if g < 0:
                        done = True
                    else:
                        if cutlass.const_expr(use_aos):
                            gb = g * aos_stride
                            dx = packed_attrs[gb] - px_f
                            dy = packed_attrs[gb + 1] - py_f
                            c0 = packed_attrs[gb + 2]
                            c1 = packed_attrs[gb + 3]
                            c2 = packed_attrs[gb + 4]
                            op = packed_attrs[gb + 5]
                        else:
                            dx = means2d[g * 2] - px_f
                            dy = means2d[g * 2 + 1] - py_f
                            c0 = conics[g * 3]
                            c1 = conics[g * 3 + 1]
                            c2 = conics[g * 3 + 2]
                            op = opacities[g]
                        sigma = cute.Float32(0.5) * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                        if sigma >= cute.Float32(0.0):
                            alpha = cute.min(
                                cute.Float32(MAX_ALPHA),
                                op * cute.exp2(cute.Float32(_NEG_LOG2E) * sigma),
                            )
                            if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                next_T = T * (cute.Float32(1.0) - alpha)
                                if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                    done = True
                                else:
                                    fac = alpha * T
                                    if cutlass.const_expr(use_aos):
                                        gb = g * aos_stride
                                        for c in cutlass.range_constexpr(cdim):
                                            acc[c] = acc[c] + fac * packed_attrs[gb + 6 + c]
                                    else:
                                        for c in cutlass.range_constexpr(cdim):
                                            acc[c] = acc[c] + fac * colors[g * cdim + c]
                                    T = next_T
                                    last_local = idx - start
                    idx += 1

                for c in cutlass.range_constexpr(cdim):
                    val = acc[c]
                    if cutlass.const_expr(has_bg):
                        val = val + T * backgrounds[img_id * cdim + c]
                    out_rgb[pix_idx * cdim + c] = val
                out_alpha[pix_idx] = cute.Float32(1.0) - T
                if cutlass.const_expr(save_bwd_state):
                    out_final_t[pix_idx] = T
                    out_last_local[pix_idx] = last_local


@cute.kernel
def _zero_i32_kernel(buf: cute.Tensor):
    """Zero a one-element int32 counter."""
    tid, _, _ = cute.arch.thread_idx()
    if tid == 0:
        buf[0] = cutlass.Int32(0)


@cute.jit
def launch_pack_aos_compact(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    vis_order: cute.Tensor,
    vis_count: cute.Tensor,
    out_packed: cute.Tensor,
    *,
    n_gauss: int,
    cdim: cutlass.Constexpr,
):
    if n_gauss > 0:
        _pack_aos_3dgs_compact_kernel(
            means2d,
            conics,
            colors,
            opacities,
            vis_order,
            vis_count,
            out_packed,
            n_gauss,
            cdim,
        ).launch(grid=[(n_gauss + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@cute.jit
def launch_pack_aos_sh3(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    conics: cute.Tensor,
    sh0: cute.Tensor,
    opacities: cute.Tensor,
    vis_order: cute.Tensor,
    vis_count: cute.Tensor,
    means: cute.Tensor,
    viewmat: cute.Tensor,
    shN: cute.Tensor,
    active_deg: cute.Tensor,
    out_packed: cute.Tensor,
    *,
    n_gauss: int,
):
    if n_gauss > 0:
        _pack_aos_3dgs_sh3_kernel(
            means2d,
            conics,
            sh0,
            opacities,
            vis_order,
            vis_count,
            means,
            viewmat,
            shN,
            active_deg,
            out_packed,
            n_gauss,
        ).launch(grid=[(n_gauss + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@cute.jit
def launch_forward_3dgs(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    pair_count: cute.Tensor,
    tile_order: cute.Tensor,
    radii: cute.Tensor,
    prepacked_attrs: cute.Tensor,
    out_rgb: cute.Tensor,
    out_alpha: cute.Tensor,
    out_final_t: cute.Tensor,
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
    has_pair_count: cutlass.Constexpr,
    save_bwd_state: cutlass.Constexpr,
    use_aos: cutlass.Constexpr,
    aos_stride: cutlass.Constexpr,
    use_lpt: cutlass.Constexpr,
    has_radii: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
    has_compact_vis: cutlass.Constexpr,
    split_ckpts: cutlass.Constexpr,
    split_stride: cutlass.Constexpr,
):
    if cutlass.const_expr(split_ckpts > 0):
        _zero_i32_kernel(out_ckpt_cnt).launch(grid=[1, 1, 1], block=[32, 1, 1], stream=stream)
    if cutlass.const_expr(use_aos and not has_compact_vis) and n_gauss > 0 and n_isects > 0:
        _pack_aos_3dgs_kernel(
            means2d,
            conics,
            colors,
            opacities,
            out_packed,
            radii,
            n_gauss,
            cdim,
            aos_stride,
            has_radii,
            has_vis_words,
        ).launch(grid=[(n_gauss + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
    block_sz: cutlass.Constexpr = min(256, ((tile_size * tile_size + 31) // 32) * 32)
    aos_src = prepacked_attrs if cutlass.const_expr(has_compact_vis) else out_packed
    _forward_3dgs_kernel(
        means2d,
        conics,
        colors,
        opacities,
        aos_src,
        offsets,
        flatten_ids,
        backgrounds,
        masks,
        pair_count,
        tile_order,
        out_rgb,
        out_alpha,
        out_final_t,
        out_last_local,
        out_ckpt_cnt,
        out_ckpt_meta,
        out_ckpt_buf,
        out_tile_lseg,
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
        has_pair_count,
        save_bwd_state,
        use_aos,
        aos_stride,
        block_sz,
        use_lpt,
        split_ckpts,
        split_stride,
    ).launch(
        grid=[n_images * tiles_x * tiles_y, 1, 1],
        block=[block_sz, 1, 1],
        stream=stream,
    )
