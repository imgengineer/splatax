# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL 3DGS tile-sorted forward & backward rasterizer with SMEM batching & warp-vote skip."""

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
    _ld_global_v4_i32,
    _ld_shared_v4_f32,
    _red_add_gpu,
    _st_global_v4_f32,
    _syncthreads_or,
    _warp_sum,
    _zero_vec4,
)


def _should_use_aos(cdim: int, m_count: int, n_isects: int, save_bwd_state: bool) -> bool:
    """Gate AoS packing: always beneficial for fwd+bwd or denser (>=2x) forward passes."""
    return (
        cdim <= 4 and m_count > 0 and n_isects > 0 and (save_bwd_state or n_isects >= 2 * m_count)
    )


def _should_use_lpt(tile_size: int, n_tiles: int, n_isects: int) -> bool:
    """Gate longest-first tile order on 16x16 grids with enough tiles and pairs per tile."""
    return tile_size == 16 and 256 <= n_tiles <= 32768 and n_isects >= 64 * n_tiles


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


@functools.lru_cache(maxsize=64)
def _get_lpt_tile_order_call(n_tiles: int, n_isects: int, has_pair_count: bool):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_lpt_tile_order,
        compile_key=launch_lpt_tile_order,
        output_shape_dtype=jax.ShapeDtypeStruct((n_tiles,), jnp.int32),
        use_static_tensors=True,
        vmap_method="sequential",
        n_tiles=n_tiles,
        n_isects=n_isects,
        steps=-(-n_tiles // (_LPT_WARPS * 32)),
        has_pair_count=has_pair_count,
    )


def _lpt_tile_order(off_a: Array, pc_a: Array, n_isects: int, has_pair_count: bool) -> Array:
    """Tile indices, longest tiles (most pairs) first, for the 16x16 kernels.

    Starting the longest tiles first keeps the last wave of blocks short.
    """
    return _get_lpt_tile_order_call(int(off_a.shape[0]), n_isects, has_pair_count)(off_a, pc_a)


def _tile_order_arg(
    off_a: Array, pc_a: Array, tile_size: int, n_tiles: int, n_isects: int, has_pair_count: bool
) -> Array:
    """`_lpt_tile_order` when `_should_use_lpt`, else a one-element placeholder."""
    if _should_use_lpt(tile_size, n_tiles, n_isects):
        return _lpt_tile_order(off_a, pc_a, n_isects, has_pair_count)
    return jnp.zeros((1,), dtype=jnp.int32)


@cute.kernel
def _pack_aos_3dgs_kernel(
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    packed_attrs: cute.Tensor,
    radii: cute.Tensor,
    n_gauss: int,
    cdim: cutlass.Constexpr,
    aos_stride: cutlass.Constexpr,
    has_radii: cutlass.Constexpr,
):
    """Pack SoA rasterizer inputs into 16B-aligned AoS tuples (8 or 12 float32s per Gaussian).

    A 12-float record also carries the Gaussian's `_cull_limit` in slot `_AOS_CULL_SLOT`. With
    ``has_radii``, pairs of rows without a visible Gaussian are skipped: only rows with tiles are
    ever read, and a pair of records fills whole 32-byte sectors.
    """
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    keep = i < n_gauss
    if cutlass.const_expr(has_radii):
        if keep:
            pr = i >> 1
            if 2 * pr + 1 < n_gauss:
                r0, r1, r2, r3 = _ld_global_v4_i32(radii.iterator + pr * 4)
                keep = (r0 > 0 and r1 > 0) or (r2 > 0 and r3 > 0)
            else:
                keep = radii[pr * 4] > 0 and radii[pr * 4 + 1] > 0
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


@cute.jit
def _flush_warp_wgrad_field(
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
    """Combine 4 per-warp gradient slots for one field and emit red.gpu if nonzero."""
    v = (
        (s_wgrad[w0 + f_idx] if h0 != 0 else cute.Float32(0.0))
        + (s_wgrad[w1 + f_idx] if h1 != 0 else cute.Float32(0.0))
        + (s_wgrad[w2 + f_idx] if h2 != 0 else cute.Float32(0.0))
        + (s_wgrad[w3 + f_idx] if h3 != 0 else cute.Float32(0.0))
    )
    if v != 0.0:
        _red_add_gpu(ptr_out, v)


@cute.jit
def _flush_3dgs_wgrad_to_global(
    g_out,
    s_wgrad: cute.Tensor,
    w0,
    w1,
    w2,
    w3,
    h0,
    h1,
    h2,
    h3,
    g_means2d: cute.Tensor,
    g_conics: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_absgrad: cute.Tensor,
    cdim: cutlass.Constexpr,
    compute_absgrad: cutlass.Constexpr,
    mod4: cutlass.Constexpr = -1,
):
    """Merge 4 per-warp SMEM gradients without SMEM atomics and emit GPU relaxed reductions."""
    if cutlass.const_expr(mod4 < 0 or mod4 == 0):
        _flush_warp_wgrad_field(
            g_means2d.iterator + g_out * 2, s_wgrad, w0, w1, w2, w3, 0, h0, h1, h2, h3
        )
        _flush_warp_wgrad_field(
            g_conics.iterator + g_out * 3 + 2, s_wgrad, w0, w1, w2, w3, 4, h0, h1, h2, h3
        )
    if cutlass.const_expr(mod4 < 0 or mod4 == 1):
        _flush_warp_wgrad_field(
            g_means2d.iterator + g_out * 2 + 1, s_wgrad, w0, w1, w2, w3, 1, h0, h1, h2, h3
        )
        _flush_warp_wgrad_field(
            g_opacities.iterator + g_out, s_wgrad, w0, w1, w2, w3, 5, h0, h1, h2, h3
        )
    if cutlass.const_expr(mod4 < 0 or mod4 == 2):
        _flush_warp_wgrad_field(
            g_conics.iterator + g_out * 3, s_wgrad, w0, w1, w2, w3, 2, h0, h1, h2, h3
        )
    if cutlass.const_expr(mod4 < 0 or mod4 == 3):
        _flush_warp_wgrad_field(
            g_conics.iterator + g_out * 3 + 1, s_wgrad, w0, w1, w2, w3, 3, h0, h1, h2, h3
        )
    for c in cutlass.range_constexpr(cdim):
        if cutlass.const_expr(mod4 < 0 or ((6 + c) & 3) == mod4):
            _flush_warp_wgrad_field(
                g_colors.iterator + g_out * cdim + c, s_wgrad, w0, w1, w2, w3, 6 + c, h0, h1, h2, h3
            )
    if cutlass.const_expr(compute_absgrad):
        if cutlass.const_expr(mod4 < 0 or ((6 + cdim) & 3) == mod4):
            _flush_warp_wgrad_field(
                g_absgrad.iterator + g_out * 2, s_wgrad, w0, w1, w2, w3, 6 + cdim, h0, h1, h2, h3
            )
        if cutlass.const_expr(mod4 < 0 or ((7 + cdim) & 3) == mod4):
            _flush_warp_wgrad_field(
                g_absgrad.iterator + g_out * 2 + 1,
                s_wgrad,
                w0,
                w1,
                w2,
                w3,
                7 + cdim,
                h0,
                h1,
                h2,
                h3,
            )


@cute.kernel
def _zero_rast_grads_kernel(
    g_means2d: cute.Tensor,
    g_conics: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    g_absgrad: cute.Tensor,
    n_gauss: int,
    bg_elems: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    compute_absgrad: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    z = cute.Float32(0.0)
    if n_gauss > 0:
        _zero_vec4(g_means2d, n_gauss * 2, i, z)
        _zero_vec4(g_conics, n_gauss * 3, i, z)
        _zero_vec4(g_opacities, n_gauss, i, z)
        _zero_vec4(g_colors, n_gauss * cdim, i, z)
        if cutlass.const_expr(compute_absgrad):
            _zero_vec4(g_absgrad, n_gauss * 2, i, z)
    if cutlass.const_expr(has_bg):
        _zero_vec4(g_bg, bg_elems, i, z)
    else:
        if i == 0:
            g_bg[0] = z
    if cutlass.const_expr(not compute_absgrad):
        if i == 0:
            g_absgrad[0] = z


@cute.kernel
def _zero_rast_grads_vis_kernel(
    g_means2d: cute.Tensor,
    g_conics: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    g_absgrad: cute.Tensor,
    radii: cute.Tensor,
    n_gauss: int,
    bg_elems: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    compute_absgrad: cutlass.Constexpr,
):
    """Zero the per-row gradient buffers only on 32-row groups with a visible Gaussian.

    One warp per group. The trainer reads the means2d, conic, colour and absgrad gradients only
    where ``radii > 0`` (projection backward and Adam tail), so the rows of other groups keep
    stale values. Opacity gradients are zeroed everywhere (the MCMC regularizers read every row).
    """
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tid & 31
    grp = bidx * 8 + (tid >> 5)
    row = grp * 32 + lane
    vis = False
    if row < n_gauss:
        vis = radii[row * 2] > 0 and radii[row * 2 + 1] > 0
    z = cute.Float32(0.0)
    if lane < 8:
        _zero_vec4(g_opacities, n_gauss, grp * 8 + lane, z)
    if cute.arch.vote_any_sync(vis):
        if lane < 16:
            _zero_vec4(g_means2d, n_gauss * 2, grp * 16 + lane, z)
            if cutlass.const_expr(compute_absgrad):
                _zero_vec4(g_absgrad, n_gauss * 2, grp * 16 + lane, z)
        if lane < 24:
            _zero_vec4(g_conics, n_gauss * 3, grp * 24 + lane, z)
        for v in cutlass.range_constexpr(0, 8 * cdim, 32):
            if v + lane < 8 * cdim:
                _zero_vec4(g_colors, n_gauss * cdim, grp * 8 * cdim + v + lane, z)
    if bidx == 0:
        if cutlass.const_expr(has_bg):
            v = tid
            while v < (bg_elems + 3) // 4:
                _zero_vec4(g_bg, bg_elems, v, z)
                v += 256
        elif tid == 0:
            g_bg[0] = z
        if cutlass.const_expr(not compute_absgrad):
            if tid == 0:
                g_absgrad[0] = z


# Margins that keep `_cull_limit` and `_rect_min_sigma_le` conservative in float32.
_CULL_Q_MAX = 1.0e4
_CULL_SIGMA_REL = 4.0e-6
_CULL_SIGMA_ABS = 1.0e-3
_CULL_EXTENT_REL = 2.0e-3
_CULL_EXTENT_ABS = 1.0e-3

# Padding slot of a 12-float AoS record that holds the `_cull_limit` of the Gaussian (the 8-float
# record has no free slot, so the kernels compute the limit inline).
_AOS_CULL_SLOT = 10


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
):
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

        acc = cute.make_rmem_tensor(cdim, cutlass.Float32)
        for c in cutlass.range_constexpr(cdim):
            acc[c] = cute.Float32(0.0)
        T = cute.Float32(1.0)
        last_local = cutlass.Int32(-1)
        done = not in_image

        if cutlass.const_expr(use_aos):
            n_vecs: cutlass.Constexpr = aos_stride // 4
            n_warps_blk: cutlass.Constexpr = block_sz // 32
            warp_i = tid // 32
            if cutlass.const_expr(tile_size == 16):
                # Centre of the 8x4 pixel centres this warp shades.
                rect_cx = cute.Float32(tx * 16 + (warp_i & 1) * 8) + cute.Float32(4.0)
                rect_cy = cute.Float32(ty * 16 + (warp_i >> 1) * 4) + cute.Float32(2.0)
                half_f = warp_i >> 2
                sub_w = warp_i & 3
                slot_local = half_f * 32 + lane
            s_gid = smem.allocate_tensor(
                cutlass.Int32, cute.make_layout(2 * fwd_batch), byte_alignment=16
            )
            s_aos = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout(2 * fwd_batch * aos_stride), byte_alignment=16
            )

            batch_start = start
            if batch_start < end:
                cur = cutlass.Int32(0)
                batch_len = cute.min(cutlass.Int32(fwd_batch), end - batch_start)
                if cutlass.const_expr(tile_size == 16):
                    if sub_w < n_vecs and slot_local < batch_len:
                        g0 = flatten_ids[batch_start + slot_local]
                        if sub_w == 0:
                            s_gid[slot_local] = g0
                        if g0 >= 0:
                            _cp_async_16(
                                s_aos.iterator + slot_local * aos_stride + sub_w * 4,
                                packed_attrs.iterator + g0 * aos_stride + sub_w * 4,
                            )
                else:
                    if warp_i < n_vecs and lane < batch_len:
                        g0 = flatten_ids[batch_start + lane]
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
                        if cutlass.const_expr(tile_size == 16):
                            if sub_w < n_vecs and slot_local < next_len:
                                g_n = flatten_ids[next_start + slot_local]
                                if sub_w == 0:
                                    s_gid[nxt_off + slot_local] = g_n
                                if g_n >= 0:
                                    _cp_async_16(
                                        s_aos.iterator
                                        + (nxt_off + slot_local) * aos_stride
                                        + sub_w * 4,
                                        packed_attrs.iterator + g_n * aos_stride + sub_w * 4,
                                    )
                        else:
                            if warp_i < n_vecs and lane < next_len:
                                g_n = flatten_ids[next_start + lane]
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
                                        hit_l = _rect_min_sigma_le(
                                            mx_j,
                                            my_j,
                                            c0_j,
                                            c1_j,
                                            c2_j,
                                            lim_j,
                                            rect_cx - cute.Float32(2.0),
                                            rect_cy,
                                            1.5,
                                            1.5,
                                        )
                                        hit_r = _rect_min_sigma_le(
                                            mx_j,
                                            my_j,
                                            c0_j,
                                            c1_j,
                                            c2_j,
                                            lim_j,
                                            rect_cx + cute.Float32(2.0),
                                            rect_cy,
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
                                        acc[0] = acc[0] + fac * col0
                                        if cutlass.const_expr(cdim >= 2):
                                            acc[1] = acc[1] + fac * col1
                                        for c in cutlass.range_constexpr(2, cdim):
                                            acc[c] = acc[c] + fac * s_aos[sb + 6 + c]
                                        T = next_T
                                        last_local = (batch_start - start) + k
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
                                                last_local = (batch_start - start) + k
                                k += 1

                    if has_next:
                        cute.arch.cp_async_wait_group(0)
                    block_active = _syncthreads_or(
                        cutlass.Int32(0) if done else cutlass.Int32(1)
                    ) != cutlass.Int32(0)
                    cur = nxt
                    batch_start = next_start
                    batch_len = next_len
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

        if in_image:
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
def _backward_3dgs_kernel(
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    packed_attrs: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    g_means2d: cute.Tensor,
    g_conics: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    g_absgrad: cute.Tensor,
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
    compute_absgrad: cutlass.Constexpr,
    use_aos: cutlass.Constexpr,
    aos_stride: cutlass.Constexpr,
    block_sz: cutlass.Constexpr,
    has_alpha_grad: cutlass.Constexpr,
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
    s_c0 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_c1 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_c2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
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
    ly = tid // tile_size
    px = tx * tile_size + (tid - ly * tile_size)
    py = ty * tile_size + ly
    in_image = in_tile and px < width and py < height
    pix_idx = (img_id * height + py) * width + px

    start = cutlass.Int32(offsets[tile_global])
    my_last = cutlass.Int32(-1)
    T_final = cute.Float32(1.0)
    v_a = cute.Float32(0.0)
    bg_dot = cute.Float32(0.0)
    vr = cute.make_rmem_tensor(cdim, cutlass.Float32)
    buf = cute.make_rmem_tensor(cdim, cutlass.Float32)
    for c in cutlass.range_constexpr(cdim):
        vr[c] = cute.Float32(0.0)
        buf[c] = cute.Float32(0.0)

    if in_image:
        my_last = last_local_buf[pix_idx] if tile_enabled else cutlass.Int32(-1)
        T_final = final_t[pix_idx]
        if cutlass.const_expr(has_alpha_grad):
            v_a = v_alpha[pix_idx]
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
                if cutlass.const_expr(use_aos):
                    gb = g * aos_stride
                    s_mx[tid] = packed_attrs[gb]
                    s_my[tid] = packed_attrs[gb + 1]
                    s_c0[tid] = packed_attrs[gb + 2]
                    s_c1[tid] = packed_attrs[gb + 3]
                    s_c2[tid] = packed_attrs[gb + 4]
                    s_op[tid] = packed_attrs[gb + 5]
                    if cutlass.const_expr(cache_col):
                        s_base = tid * cdim
                        for c in cutlass.range_constexpr(cdim):
                            s_col[s_base + c] = packed_attrs[gb + 6 + c]
                else:
                    s_mx[tid] = means2d[g * 2]
                    s_my[tid] = means2d[g * 2 + 1]
                    s_c0[tid] = conics[g * 3]
                    s_c1[tid] = conics[g * 3 + 1]
                    s_c2[tid] = conics[g * 3 + 2]
                    s_op[tid] = opacities[g]
                    if cutlass.const_expr(cache_col):
                        base_c = g * cdim
                        s_base = tid * cdim
                        for c in cutlass.range_constexpr(cdim):
                            s_col[s_base + c] = colors[base_c + c]
        cute.arch.sync_threads()

        if chunk_start <= warp_max_last:
            k = cute.min(chunk_len - 1, warp_max_last - chunk_start)
            while k >= 0:
                step = chunk_start + k
                g = s_gid[k]
                hit = False
                dx = cute.Float32(0.0)
                dy = cute.Float32(0.0)
                c0 = cute.Float32(0.0)
                c1 = cute.Float32(0.0)
                c2 = cute.Float32(0.0)
                vis = cute.Float32(0.0)
                raw_alpha = cute.Float32(0.0)
                alpha = cute.Float32(0.0)

                if g >= 0 and in_image and step <= my_last:
                    dx = s_mx[k] - px_f
                    dy = s_my[k] - py_f
                    c0 = s_c0[k]
                    c1 = s_c1[k]
                    c2 = s_c2[k]
                    sigma = cute.Float32(0.5) * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                    if sigma >= cute.Float32(0.0):
                        vis = cute.exp2(cute.Float32(_NEG_LOG2E) * sigma)
                        raw_alpha = s_op[k] * vis
                        alpha = cute.min(cute.Float32(MAX_ALPHA), raw_alpha)
                        if alpha >= cute.Float32(ALPHA_THRESHOLD):
                            hit = True

                if cute.arch.vote_any_sync(hit):
                    g_mx = cute.Float32(0.0)
                    g_my = cute.Float32(0.0)
                    g_ax = cute.Float32(0.0)
                    g_ay = cute.Float32(0.0)
                    g_c0 = cute.Float32(0.0)
                    g_c1 = cute.Float32(0.0)
                    g_c2 = cute.Float32(0.0)
                    g_op = cute.Float32(0.0)
                    gc_local = cute.make_rmem_tensor(cdim, cutlass.Float32)
                    for c in cutlass.range_constexpr(cdim):
                        gc_local[c] = cute.Float32(0.0)

                    if hit:
                        ra = cute.arch.rcp_approx(
                            cute.max(
                                cute.Float32(MIN_ONE_MINUS_ALPHA),
                                cute.Float32(1.0) - alpha,
                            )
                        )
                        T *= ra
                        fac = alpha * T
                        va_term = T_final * ra * (v_a - bg_dot)
                        if cutlass.const_expr(cache_col):
                            s_base = k * cdim
                            for c in cutlass.range_constexpr(cdim):
                                col_c = s_col[s_base + c]
                                gc_local[c] = fac * vr[c]
                                va_term += (col_c * T - buf[c] * ra) * vr[c]
                                buf[c] = buf[c] + col_c * fac
                        else:
                            base_c = g * cdim
                            for c in cutlass.range_constexpr(cdim):
                                col_c = colors[base_c + c]
                                gc_local[c] = fac * vr[c]
                                va_term += (col_c * T - buf[c] * ra) * vr[c]
                                buf[c] = buf[c] + col_c * fac
                        if raw_alpha <= cute.Float32(MAX_ALPHA):
                            v_sigma = -raw_alpha * va_term
                            vx = v_sigma * dx
                            vy = v_sigma * dy
                            g_op = vis * va_term
                            g_c0 = cute.Float32(0.5) * vx * dx
                            g_c1 = vx * dy
                            g_c2 = cute.Float32(0.5) * vy * dy
                            g_mx = c0 * vx + c1 * vy
                            g_my = c1 * vx + c2 * vy
                            if cutlass.const_expr(compute_absgrad):
                                g_ax = cute.abs(g_mx)
                                g_ay = cute.abs(g_my)

                    g_mx = _warp_sum(g_mx)
                    g_my = _warp_sum(g_my)
                    g_c0 = _warp_sum(g_c0)
                    g_c1 = _warp_sum(g_c1)
                    g_c2 = _warp_sum(g_c2)
                    g_op = _warp_sum(g_op)
                    if cutlass.const_expr(compute_absgrad):
                        g_ax = _warp_sum(g_ax)
                        g_ay = _warp_sum(g_ay)

                    for c in cutlass.range_constexpr(cdim):
                        gc_sum = _warp_sum(gc_local[c])
                        if lane == 0 and gc_sum != 0.0:
                            _red_add_gpu(g_colors.iterator + g * cdim + c, gc_sum)
                    if lane == 0:
                        if g_mx != 0.0:
                            _red_add_gpu(g_means2d.iterator + g * 2, g_mx)
                        if g_my != 0.0:
                            _red_add_gpu(g_means2d.iterator + g * 2 + 1, g_my)
                        if g_c0 != 0.0:
                            _red_add_gpu(g_conics.iterator + g * 3, g_c0)
                        if g_c1 != 0.0:
                            _red_add_gpu(g_conics.iterator + g * 3 + 1, g_c1)
                        if g_c2 != 0.0:
                            _red_add_gpu(g_conics.iterator + g * 3 + 2, g_c2)
                        if g_op != 0.0:
                            _red_add_gpu(g_opacities.iterator + g, g_op)
                        if cutlass.const_expr(compute_absgrad):
                            if g_ax != 0.0:
                                _red_add_gpu(g_absgrad.iterator + g * 2, g_ax)
                            if g_ay != 0.0:
                                _red_add_gpu(g_absgrad.iterator + g * 2 + 1, g_ay)
                k -= 1

        cute.arch.sync_threads()
        chunk_end = chunk_start


@cute.kernel
def _backward_3dgs_fused_kernel(
    packed_attrs: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    tile_order: cute.Tensor,
    g_means2d: cute.Tensor,
    g_conics: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    g_absgrad: cute.Tensor,
    n_images: int,
    width: int,
    height: int,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    compute_absgrad: cutlass.Constexpr,
    aos_stride: cutlass.Constexpr,
    has_alpha_grad: cutlass.Constexpr,
    use_lpt: cutlass.Constexpr,
):
    """16x16 backward: 4-warp 8x8 quadrants (a top and a bottom pixel per lane), per-half
    culling, cp.async AoS, tiles in `tile_order` when ``use_lpt``."""
    del n_images, n_isects
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    if cutlass.const_expr(use_lpt):
        tile_global = cutlass.Int32(tile_order[tile_global])
    lane = tid & 31
    warp = tid >> 5

    chunk_sz: cutlass.Constexpr = 32
    n_vecs: cutlass.Constexpr = aos_stride // 4
    n_fields: cutlass.Constexpr = 6 + cdim + (2 if compute_absgrad else 0)
    wgrad_stride: cutlass.Constexpr = n_fields | 1

    smem = SmemAllocator()
    s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * chunk_sz), byte_alignment=16)
    s_aos = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(2 * chunk_sz * aos_stride), byte_alignment=16
    )
    s_wgrad = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(4 * chunk_sz * wgrad_stride), byte_alignment=16
    )
    # Double-buffered s_whit (2 * 128 ints = 1 KB): cleared during prefetch without an extra barrier.
    s_whit = smem.allocate_tensor(
        cutlass.Int32, cute.make_layout(2 * 4 * chunk_sz), byte_alignment=16
    )
    s_wmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4))

    # Block has 128 threads == 4 * chunk_sz; clear slot 0 before initial sync_threads().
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

    # 4-warp 8x8 quadrant layout: each lane owns a pixel in the top 8x4 half of its warp's
    # quadrant and the pixel four rows below it, so that Gaussians are culled per half.
    wx_base = tx * 16 + (warp & 1) * 8
    wy_base = ty * 16 + (warp >> 1) * 8
    rect_cx = cute.Float32(wx_base) + cute.Float32(4.0)
    rect_cy = cute.Float32(wy_base) + cute.Float32(4.0)
    px = wx_base + (lane & 7)
    py0 = wy_base + (lane >> 3)
    px_f = cute.Float32(px) + cute.Float32(0.5)

    use_tf_vabg: cutlass.Constexpr = has_bg or has_alpha_grad
    last_arr = cute.make_rmem_tensor(2, cutlass.Int32)
    T_arr = cute.make_rmem_tensor(2, cutlass.Float32)
    py_arr = cute.make_rmem_tensor(2, cutlass.Float32)
    tf_vabg_sz: cutlass.Constexpr = 2 if use_tf_vabg else 1
    tf_vabg_arr = cute.make_rmem_tensor(tf_vabg_sz, cutlass.Float32)
    vr = cute.make_rmem_tensor((2, cdim), cutlass.Float32)
    # dot(v_rgb, colour blended behind the current Gaussian) per pixel. The pixel's cotangent is
    # fixed during the traversal, so this one sum replaces cdim running colour sums.
    back_dot = cute.make_rmem_tensor(2, cutlass.Float32)

    for p in cutlass.range_constexpr(2):
        py = py0 + p * 4
        py_arr[p] = cute.Float32(py) + cute.Float32(0.5)
        back_dot[p] = cute.Float32(0.0)
        if px < width and py < height:
            pix_idx = (img_id * height + py) * width + px
            ll = last_local_buf[pix_idx] if tile_enabled else cutlass.Int32(-1)
            last_arr[p] = ll
            tf = final_t[pix_idx]
            T_arr[p] = tf
            bg_dot = cute.Float32(0.0)
            for c in cutlass.range_constexpr(cdim):
                g_c = v_rgb[pix_idx * cdim + c]
                vr[p, c] = g_c
                if cutlass.const_expr(has_bg):
                    bg_dot = bg_dot + bg_reg[c] * g_c
                    bg_acc[c] = bg_acc[c] + tf * g_c
            if cutlass.const_expr(use_tf_vabg):
                if cutlass.const_expr(has_alpha_grad):
                    tf_vabg_arr[p] = tf * (v_alpha[pix_idx] - bg_dot)
                else:
                    tf_vabg_arr[p] = -tf * bg_dot
        else:
            last_arr[p] = cutlass.Int32(-1)
            T_arr[p] = cute.Float32(1.0)
            if cutlass.const_expr(use_tf_vabg):
                tf_vabg_arr[p] = cute.Float32(0.0)
            for c in cutlass.range_constexpr(cdim):
                vr[p, c] = cute.Float32(0.0)

    if cutlass.const_expr(has_bg):
        for c in cutlass.range_constexpr(cdim):
            bg_grad = _warp_sum(bg_acc[c])
            if lane == 0 and bg_grad != 0.0:
                _red_add_gpu(g_bg.iterator + img_id * cdim + c, bg_grad)

    # Last contributing step of the warp's top and bottom halves.
    top_max = cute.arch.warp_redux_sync(last_arr[0], "max")
    bot_max = cute.arch.warp_redux_sync(last_arr[1], "max")
    warp_max = cute.max(top_max, bot_max)
    if lane == 0:
        s_wmax[warp] = warp_max
    cute.arch.sync_threads()
    block_max = cute.max(cute.max(s_wmax[0], s_wmax[1]), cute.max(s_wmax[2], s_wmax[3]))

    gc_local = cute.make_rmem_tensor(cdim, cutlass.Float32)

    chunk_end = block_max + 1
    if chunk_end > 0:
        cur = cutlass.Int32(0)
        chunk_start = cute.max(cutlass.Int32(0), chunk_end - chunk_sz)
        chunk_len = chunk_end - chunk_start

        if warp < n_vecs and lane < chunk_len:
            g0 = flatten_ids[start + chunk_start + lane]
            if warp == 0:
                s_gid[lane] = g0
            if g0 >= 0:
                _cp_async_16(
                    s_aos.iterator + lane * aos_stride + warp * 4,
                    packed_attrs.iterator + g0 * aos_stride + warp * 4,
                )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        while chunk_end > 0:
            nxt = cutlass.Int32(1) - cur
            has_next = chunk_start > 0

            if has_next:
                next_start = cute.max(cutlass.Int32(0), chunk_start - chunk_sz)
                next_len = chunk_start - next_start
                nxt_off = nxt * chunk_sz
                s_whit[nxt * 128 + tid] = cutlass.Int32(0)
                if warp < n_vecs and lane < next_len:
                    g_n = flatten_ids[start + next_start + lane]
                    if warp == 0:
                        s_gid[nxt_off + lane] = g_n
                    if g_n >= 0:
                        _cp_async_16(
                            s_aos.iterator + (nxt_off + lane) * aos_stride + warp * 4,
                            packed_attrs.iterator + g_n * aos_stride + warp * 4,
                        )
                cute.arch.cp_async_commit_group()

            cur_off = cur * chunk_sz
            cur_wh = cur * 128
            if chunk_start <= warp_max:
                # Lane j tests staged Gaussian j against the warp's top and bottom 8x4 halves.
                step_l = chunk_start + lane
                hit_t = False
                hit_b = False
                if lane < chunk_len and step_l <= warp_max:
                    if s_gid[cur_off + lane] >= 0:
                        st = (cur_off + lane) * aos_stride
                        mx_j, my_j, c0_j, c1_j = _ld_shared_v4_f32(s_aos.iterator + st)
                        c2_j = s_aos[st + 4]
                        if cutlass.const_expr(aos_stride == 12):
                            lim_j = s_aos[st + _AOS_CULL_SLOT]
                        else:
                            lim_j = _cull_limit(c0_j, c1_j, c2_j, s_aos[st + 5])
                        hit_t = step_l <= top_max and _rect_min_sigma_le(
                            mx_j,
                            my_j,
                            c0_j,
                            c1_j,
                            c2_j,
                            lim_j,
                            rect_cx,
                            rect_cy - cute.Float32(2.0),
                            3.5,
                            1.5,
                        )
                        hit_b = step_l <= bot_max and _rect_min_sigma_le(
                            mx_j,
                            my_j,
                            c0_j,
                            c1_j,
                            c2_j,
                            lim_j,
                            rect_cx,
                            rect_cy + cute.Float32(2.0),
                            3.5,
                            1.5,
                        )
                live_t = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_t))
                live_b = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_b))
                live = live_t | live_b

                # Traverse surviving Gaussians strictly in reverse (descending bit) order. The
                # warp walks them together (the gradients are reduced across it), and each
                # lane evaluates only the pixels of the halves the Gaussian can reach.
                while live != cutlass.Uint32(0):
                    k = cutlass.Int32(31) - cutlass.Int32(cute.arch.clz(live))
                    bit_k = cutlass.Uint32(1) << cutlass.Uint32(k)
                    live = live ^ bit_k
                    step = chunk_start + k

                    for c in cutlass.range_constexpr(cdim):
                        gc_local[c] = cute.Float32(0.0)
                    g_mx = cute.Float32(0.0)
                    g_my = cute.Float32(0.0)
                    g_ax = cute.Float32(0.0)
                    g_ay = cute.Float32(0.0)
                    g_c0 = cute.Float32(0.0)
                    g_c1 = cute.Float32(0.0)
                    g_c2 = cute.Float32(0.0)
                    g_op = cute.Float32(0.0)
                    any_p = False

                    sb = (cur_off + k) * aos_stride
                    mx, my, c0, c1 = _ld_shared_v4_f32(s_aos.iterator + sb)
                    c2, op, col0, col1 = _ld_shared_v4_f32(s_aos.iterator + sb + 4)
                    cols = [col0, col1]
                    for c in cutlass.range_constexpr(2, cdim):
                        cols.append(s_aos[sb + 6 + c])
                    dx = mx - px_f

                    for p in cutlass.range_constexpr(2):
                        live_p = live_t if cutlass.const_expr(p == 0) else live_b
                        if (live_p & bit_k) != cutlass.Uint32(0) and step <= last_arr[p]:
                            dy = my - py_arr[p]
                            sigma = cute.Float32(0.5) * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                            vis = cute.exp2(cute.Float32(_NEG_LOG2E) * sigma)
                            raw_a = op * vis
                            alpha = cute.arch.fmin(cute.Float32(MAX_ALPHA), raw_a)
                            if sigma >= cute.Float32(0.0) and alpha >= cute.Float32(
                                ALPHA_THRESHOLD
                            ):
                                any_p = True
                                ra = cute.arch.rcp_approx(
                                    cute.arch.fmax(
                                        cute.Float32(MIN_ONE_MINUS_ALPHA),
                                        cute.Float32(1.0) - alpha,
                                    )
                                )
                                T_p = T_arr[p] * ra
                                T_arr[p] = T_p
                                fac = alpha * T_p
                                c_dot = cols[0] * vr[p, 0]
                                for c in cutlass.range_constexpr(1, cdim):
                                    c_dot = c_dot + cols[c] * vr[p, c]
                                for c in cutlass.range_constexpr(cdim):
                                    gc_local[c] = gc_local[c] + fac * vr[p, c]
                                va_t = T_p * c_dot - back_dot[p] * ra
                                if cutlass.const_expr(use_tf_vabg):
                                    va_t = va_t + tf_vabg_arr[p] * ra
                                back_dot[p] = back_dot[p] + fac * c_dot
                                if raw_a <= cute.Float32(MAX_ALPHA):
                                    v_sig = -raw_a * va_t
                                    vx = v_sig * dx
                                    vy = v_sig * dy
                                    g_op = g_op + vis * va_t
                                    g_c0 = g_c0 + vx * dx
                                    g_c1 = g_c1 + vx * dy
                                    g_c2 = g_c2 + vy * dy
                                    if cutlass.const_expr(compute_absgrad):
                                        pmx = c0 * vx + c1 * vy
                                        pmy = c1 * vx + c2 * vy
                                        g_mx = g_mx + pmx
                                        g_my = g_my + pmy
                                        g_ax = g_ax + cute.abs(pmx)
                                        g_ay = g_ay + cute.abs(pmy)
                                    else:
                                        g_mx = g_mx + vx
                                        g_my = g_my + vy

                    if cutlass.const_expr(not compute_absgrad):
                        if any_p:
                            vx_s = g_mx
                            vy_s = g_my
                            g_mx = c0 * vx_s + c1 * vy_s
                            g_my = c1 * vx_s + c2 * vy_s

                    if cute.arch.vote_any_sync(any_p):
                        vals = [
                            g_mx,
                            g_my,
                            cute.Float32(0.5) * g_c0,
                            g_c1,
                            cute.Float32(0.5) * g_c2,
                            g_op,
                        ]
                        for c in cutlass.range_constexpr(cdim):
                            vals.append(gc_local[c])
                        if cutlass.const_expr(compute_absgrad):
                            vals.append(g_ax)
                            vals.append(g_ay)
                        wslot = warp * chunk_sz + k
                        w_base = wslot * wgrad_stride
                        if lane == 0:
                            s_whit[cur_wh + wslot] = cutlass.Int32(1)
                        if cutlass.const_expr(n_fields <= 8):
                            for _ in cutlass.range_constexpr(n_fields, 8):
                                vals.append(cute.Float32(0.0))
                            red_v = half2.warp_sums(vals, lane)
                            if (lane & 3) == 0:
                                f_idx = lane >> 2
                                if f_idx < n_fields:
                                    s_wgrad[w_base + f_idx] = red_v
                        else:
                            # 9 to 12 fields: an 8-wide and a 4-wide transposing reduction
                            # take fewer shuffles and selects than one 16-wide reduction.
                            rest = vals[8:]
                            for _ in cutlass.range_constexpr(n_fields, 12):
                                rest.append(cute.Float32(0.0))
                            red_a = half2.warp_sums(vals[:8], lane)
                            red_b = half2.warp_sums(rest, lane)
                            if (lane & 3) == 0:
                                s_wgrad[w_base + (lane >> 2)] = red_a
                            if (lane & 7) == 0:
                                f_b = 8 + (lane >> 3)
                                if f_b < n_fields:
                                    s_wgrad[w_base + f_b] = red_b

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
                            _flush_3dgs_wgrad_to_global(
                                g_out,
                                s_wgrad,
                                w0,
                                w1,
                                w2,
                                w3,
                                h0,
                                h1,
                                h2,
                                h3,
                                g_means2d,
                                g_conics,
                                g_colors,
                                g_opacities,
                                g_absgrad,
                                cdim,
                                compute_absgrad,
                                0,
                            )
                        elif warp == 1:
                            _flush_3dgs_wgrad_to_global(
                                g_out,
                                s_wgrad,
                                w0,
                                w1,
                                w2,
                                w3,
                                h0,
                                h1,
                                h2,
                                h3,
                                g_means2d,
                                g_conics,
                                g_colors,
                                g_opacities,
                                g_absgrad,
                                cdim,
                                compute_absgrad,
                                1,
                            )
                        elif warp == 2:
                            _flush_3dgs_wgrad_to_global(
                                g_out,
                                s_wgrad,
                                w0,
                                w1,
                                w2,
                                w3,
                                h0,
                                h1,
                                h2,
                                h3,
                                g_means2d,
                                g_conics,
                                g_colors,
                                g_opacities,
                                g_absgrad,
                                cdim,
                                compute_absgrad,
                                2,
                            )
                        else:
                            _flush_3dgs_wgrad_to_global(
                                g_out,
                                s_wgrad,
                                w0,
                                w1,
                                w2,
                                w3,
                                h0,
                                h1,
                                h2,
                                h3,
                                g_means2d,
                                g_conics,
                                g_colors,
                                g_opacities,
                                g_absgrad,
                                cdim,
                                compute_absgrad,
                                3,
                            )
            if has_next:
                cute.arch.sync_threads()

            cur = nxt
            chunk_end = chunk_start
            chunk_start = cute.max(cutlass.Int32(0), chunk_end - chunk_sz)
            chunk_len = chunk_end - chunk_start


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
    out_rgb: cute.Tensor,
    out_alpha: cute.Tensor,
    out_final_t: cute.Tensor,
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
    has_pair_count: cutlass.Constexpr,
    save_bwd_state: cutlass.Constexpr,
    use_aos: cutlass.Constexpr,
    aos_stride: cutlass.Constexpr,
    use_lpt: cutlass.Constexpr,
    has_radii: cutlass.Constexpr,
):
    if cutlass.const_expr(use_aos) and n_gauss > 0 and n_isects > 0:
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
        ).launch(grid=[(n_gauss + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
    block_sz: cutlass.Constexpr = min(256, ((tile_size * tile_size + 31) // 32) * 32)
    _forward_3dgs_kernel(
        means2d,
        conics,
        colors,
        opacities,
        out_packed,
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
    ).launch(grid=[n_images * tiles_x * tiles_y, 1, 1], block=[block_sz, 1, 1], stream=stream)


@cute.jit
def launch_backward_3dgs(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    packed_attrs: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    tile_order: cute.Tensor,
    radii: cute.Tensor,
    g_means2d: cute.Tensor,
    g_conics: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    g_absgrad: cute.Tensor,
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
    compute_absgrad: cutlass.Constexpr,
    use_aos: cutlass.Constexpr,
    aos_stride: cutlass.Constexpr,
    has_alpha_grad: cutlass.Constexpr,
    use_lpt: cutlass.Constexpr,
    skip_zero: cutlass.Constexpr,
):
    bg_z = n_images * cdim if has_bg else 1
    if cutlass.const_expr(skip_zero):
        _zero_rast_grads_vis_kernel(
            g_means2d,
            g_conics,
            g_colors,
            g_opacities,
            g_bg,
            g_absgrad,
            radii,
            n_gauss,
            bg_z,
            cdim,
            has_bg,
            compute_absgrad,
        ).launch(grid=[max((n_gauss + 255) // 256, 1), 1, 1], block=[256, 1, 1], stream=stream)
    else:
        max_z = max(n_gauss * max(cdim, 3), bg_z)
        z_grid = max(((max_z + 3) // 4 + 255) // 256, 1)
        _zero_rast_grads_kernel(
            g_means2d,
            g_conics,
            g_colors,
            g_opacities,
            g_bg,
            g_absgrad,
            n_gauss,
            bg_z,
            cdim,
            has_bg,
            compute_absgrad,
        ).launch(grid=[z_grid, 1, 1], block=[256, 1, 1], stream=stream)

    if n_isects > 0 or has_bg:
        if cutlass.const_expr(tile_size == 16 and use_aos):
            _backward_3dgs_fused_kernel(
                packed_attrs,
                offsets,
                flatten_ids,
                backgrounds,
                masks,
                final_t,
                last_local_buf,
                v_rgb,
                v_alpha,
                tile_order,
                g_means2d,
                g_conics,
                g_colors,
                g_opacities,
                g_bg,
                g_absgrad,
                n_images,
                width,
                height,
                tiles_x,
                tiles_y,
                n_isects,
                cdim,
                has_bg,
                has_mask,
                compute_absgrad,
                aos_stride,
                has_alpha_grad,
                use_lpt,
            ).launch(
                grid=[n_images * tiles_x * tiles_y, 1, 1],
                block=[128, 1, 1],
                stream=stream,
            )
        else:
            block_sz: cutlass.Constexpr = ((tile_size * tile_size + 31) // 32) * 32
            _backward_3dgs_kernel(
                means2d,
                conics,
                colors,
                opacities,
                packed_attrs,
                offsets,
                flatten_ids,
                backgrounds,
                masks,
                final_t,
                last_local_buf,
                v_rgb,
                v_alpha,
                g_means2d,
                g_conics,
                g_colors,
                g_opacities,
                g_bg,
                g_absgrad,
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
                compute_absgrad,
                use_aos,
                aos_stride,
                block_sz,
                has_alpha_grad,
            ).launch(
                grid=[n_images * tiles_x * tiles_y, 1, 1], block=[block_sz, 1, 1], stream=stream
            )


@functools.lru_cache(maxsize=256)
def _get_rast3d_fwd_call(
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
    has_pair_count: bool,
    save_bwd_state: bool,
    has_radii: bool = False,
):
    from cutlass.jax import cutlass_call

    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    use_aos = _should_use_aos(cdim, m_count, n_isects, save_bwd_state)
    aos_stride = 8 if cdim <= 2 else 12
    packed_elems = max(m_count, 1) * aos_stride if use_aos else 1
    use_lpt = _should_use_lpt(tile_size, n_imgs * tw * th, n_isects)
    return cutlass_call(
        launch_forward_3dgs,
        compile_key=launch_forward_3dgs,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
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
        has_pair_count=has_pair_count,
        save_bwd_state=save_bwd_state,
        use_aos=use_aos,
        aos_stride=aos_stride,
        use_lpt=use_lpt,
        has_radii=has_radii and use_aos,
    )


@functools.lru_cache(maxsize=256)
def _get_rast3d_bwd_call(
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
    has_carrier: bool,
    has_alpha_grad: bool,
    skip_zero: bool = False,
):
    from cutlass.jax import cutlass_call

    m_alloc = max(m_count, 1)
    use_aos = _should_use_aos(cdim, m_count, n_isects, True)
    aos_stride = 8 if cdim <= 2 else 12
    use_lpt = _should_use_lpt(tile_size, n_imgs * tw * th, n_isects)
    return cutlass_call(
        launch_backward_3dgs,
        compile_key=launch_backward_3dgs,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((m_alloc * 2,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 3,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc,), jnp.float32),
            jax.ShapeDtypeStruct((n_imgs * cdim if has_bg else 1,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 2 if has_carrier else 1,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_gauss=m_alloc,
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
        compute_absgrad=has_carrier,
        use_aos=use_aos,
        aos_stride=aos_stride,
        has_alpha_grad=has_alpha_grad,
        use_lpt=use_lpt,
        skip_zero=skip_zero,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=tuple(range(11, 27)),
)
@vary_outputs
def _rast3d_cute_op(
    m2d,
    con,
    col,
    opa,
    bg,
    carrier,
    off_a,
    fid_a,
    msk_a,
    pc_a,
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
    has_carrier: bool,
    has_pair_count: bool,
    has_alpha_grad: bool,
    has_radii: bool,
    skip_zero: bool,
):
    del carrier, has_carrier, has_alpha_grad, skip_zero
    fwd = _get_rast3d_fwd_call(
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
        has_pair_count,
        False,
        has_radii,
    )
    order = _tile_order_arg(off_a, pc_a, tile_size, n_imgs * tw * th, n_isects, has_pair_count)
    rgb, alpha, _, _, _ = fwd(
        m2d.reshape(-1),
        con.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        order,
        rad_a,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
    )


def _rast3d_cute_fwd(
    m2d,
    con,
    col,
    opa,
    bg,
    carrier,
    off_a,
    fid_a,
    msk_a,
    pc_a,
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
    has_carrier,
    has_pair_count,
    has_alpha_grad,
    has_radii,
    skip_zero,
):
    del carrier, has_carrier, has_alpha_grad
    rad_a = rad_a.value
    m2d = m2d.value
    con = con.value
    col = col.value
    opa = opa.value
    bg = bg.value
    off_a = off_a.value
    fid_a = fid_a.value
    msk_a = msk_a.value
    pc_a = pc_a.value
    fwd = _get_rast3d_fwd_call(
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
        has_pair_count,
        True,
        has_radii,
    )
    order = _tile_order_arg(off_a, pc_a, tile_size, n_imgs * tw * th, n_isects, has_pair_count)
    rgb, alpha, final_t, last_local, packed_attrs = fwd(
        m2d.reshape(-1),
        con.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        order,
        rad_a,
    )
    use_aos = _should_use_aos(cdim, m_count, n_isects, True)
    dummy1 = jnp.zeros((1,), dtype=jnp.float32)
    if use_aos:
        saved_soa = (dummy1, dummy1, dummy1, dummy1)
    else:
        saved_soa = (m2d, con, col, opa)
        packed_attrs = dummy1
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
    ), (
        *saved_soa,
        packed_attrs,
        bg,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
        order,
        rad_a if skip_zero else jnp.zeros((1,), dtype=jnp.int32),
    )


def _rast3d_cute_bwd(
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
    has_carrier,
    has_pair_count,
    has_alpha_grad,
    has_radii,
    skip_zero,
    res,
    cotangents,
):
    del has_pair_count, has_radii
    (
        m2d,
        con,
        col,
        opa,
        packed_attrs,
        bg,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
        order,
        rad_a,
    ) = res
    v_rgb, v_alpha = cotangents
    SymZero = jax.custom_derivatives.SymbolicZero
    eff_alpha_grad = bool(has_alpha_grad) and (not isinstance(v_alpha, SymZero))
    v_rgb_arr = (
        jnp.zeros((n_imgs * height * width * cdim,), dtype=jnp.float32)
        if isinstance(v_rgb, SymZero)
        else v_rgb.astype(jnp.float32).reshape(-1)
    )
    v_alpha_arg = (
        v_alpha.astype(jnp.float32).reshape(-1)
        if eff_alpha_grad
        else jnp.zeros((1,), dtype=jnp.float32)
    )
    m_alloc = max(m_count, 1)
    bwd = _get_rast3d_bwd_call(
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
        has_carrier,
        eff_alpha_grad,
        skip_zero,
    )
    gm, gc, gcol, gop, gbg, gabs = bwd(
        m2d.reshape(-1),
        con.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        packed_attrs,
        off_a,
        fid_a,
        bg,
        msk_a,
        final_t,
        last_local,
        v_rgb_arr,
        v_alpha_arg,
        order,
        rad_a,
    )
    return (
        gm.reshape(m_alloc, 2),
        gc.reshape(m_alloc, 3),
        gcol.reshape(m_alloc, cdim),
        gop.reshape(m_alloc),
        gbg if has_bg else jnp.zeros_like(bg),
        gabs.reshape(m_alloc, 2) if has_carrier else jnp.zeros((1, 2), dtype=jnp.float32),
        None,
        None,
        None,
        None,
        None,
    )


_rast3d_cute_op.defvjp(vma_fwd(_rast3d_cute_fwd), vma_bwd(_rast3d_cute_bwd), symbolic_zeros=True)


def rasterize_3dgs_cute(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    absgrad: bool = False,
    absgrad_carrier: Array | None = None,
    *,
    pair_count: Array | None = None,
    has_alpha_grad: bool = True,
    radii: Array | None = None,
    skip_invisible_zero: bool = False,
) -> tuple[Array, Array]:
    """CuTe GPU 3DGS rasterizer with SMEM batching, warp-vote skip, and exact custom_vjp.

    ``radii`` (the projected radii of ``means2d``, ``int32 (..., 2)``) lets the AoS pack skip
    rows without a visible Gaussian. With ``skip_invisible_zero`` the backward zeroes the means2d,
    conic, colour and absgrad gradients only on 32-row groups with ``radii > 0``; only safe when
    every consumer reads those gradients only where ``radii > 0``, as in the trainer.
    """
    batch_img_shape = isect_offsets.shape[:-2]
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    D = int(colors.shape[-1])
    M = int(opacities.size)
    n_isects = int(flatten_ids.shape[0])
    if n_imgs == 0 or image_width == 0 or image_height == 0 or TH == 0 or TW == 0:
        return (
            jnp.zeros((*batch_img_shape, image_height, image_width, D), dtype=jnp.float32),
            jnp.zeros((*batch_img_shape, image_height, image_width, 1), dtype=jnp.float32),
        )

    m2d_flat = means2d.astype(jnp.float32).reshape(-1, 2)
    con_flat = conics.astype(jnp.float32).reshape(-1, 3)
    col_flat = colors.astype(jnp.float32).reshape(-1, D)
    opa_flat = opacities.astype(jnp.float32).reshape(-1)

    m2d_safe = jnp.zeros((1, 2), dtype=jnp.float32) if M == 0 else m2d_flat
    con_safe = jnp.zeros((1, 3), dtype=jnp.float32) if M == 0 else con_flat
    col_safe = jnp.zeros((1, D), dtype=jnp.float32) if M == 0 else col_flat
    opa_safe = jnp.zeros((1,), dtype=jnp.float32) if M == 0 else opa_flat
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
    has_carrier = absgrad and absgrad_carrier is not None
    carrier_arg = (
        jnp.zeros((1, 2), dtype=jnp.float32)
        if (M == 0 or not has_carrier)
        else absgrad_carrier.astype(jnp.float32).reshape(-1, 2)
    )
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    has_radii = radii is not None and M > 0 and int(radii.size) == 2 * M
    rad_arg = (
        jnp.asarray(radii, dtype=jnp.int32).reshape(-1)
        if has_radii
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    skip_zero = bool(skip_invisible_zero) and has_radii

    rgb, alpha = _rast3d_cute_op(
        m2d_safe,
        con_safe,
        col_safe,
        opa_safe,
        bg_arg,
        carrier_arg,
        offsets_1d,
        fids_safe,
        mask_arg,
        pc_arg,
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
        has_carrier,
        has_pc,
        bool(has_alpha_grad),
        has_radii,
        skip_zero,
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, D),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
    )
