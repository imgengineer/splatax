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
    SH_C0,
    TRANSMITTANCE_THRESHOLD,
)
from .._math import _normalize_backgrounds, _normalize_tile_masks
from ..pallas._vma import vary_outputs, vma_bwd, vma_fwd
from . import half2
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
    _f32_as_i32,
    _i32_as_f32,
    _ld_global_v2_f32,
    _ld_global_v2_i32,
    _ld_shared_v4_f32,
    _red_add_gpu,
    _st_global_v4_f32,
    _st_shared_v4_f32,
    _syncthreads_or,
    _warp_sum,
    _zero_vec4,
)


def _should_use_aos(cdim: int, m_count: int, n_isects: int, save_bwd_state: bool) -> bool:
    """Gate AoS packing: always beneficial for fwd+bwd or denser (>=2x) forward passes."""
    return (
        cdim <= 4 and m_count > 0 and n_isects > 0 and (save_bwd_state or n_isects >= 2 * m_count)
    )


# Split-K backward (as in the Pallas backend): a checkpoint every _BWD_SPLIT_STRIDE entries of a
# tile, at most _BWD_MAX_CKPTS_CAP slots of (1 + D) x 256 floats.
_BWD_SPLIT_STRIDE = 128
_BWD_MAX_CKPTS_CAP = 16_384


def _bwd_split_ckpts(tile_size: int, cdim: int, use_aos: bool, n_isects: int) -> int:
    """Checkpoint slots for the Split-K backward of the fused 16x16 kernels (0 = off)."""
    if not use_aos or tile_size != 16 or cdim > 4 or n_isects < 64 * _BWD_SPLIT_STRIDE:
        return 0
    return min(n_isects // _BWD_SPLIT_STRIDE, _BWD_MAX_CKPTS_CAP)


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
    radii: cute.Tensor,  # [n_gauss * 2] i32 or vis_words [cdiv(n_gauss, 32)] i32
    n_gauss: int,
    bg_elems: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    compute_absgrad: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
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
    z = cute.Float32(0.0)
    if lane < 8:
        _zero_vec4(g_opacities, n_gauss, grp * 8 + lane, z)
    any_vis = False
    if cutlass.const_expr(has_vis_words):
        if grp * 32 < n_gauss:
            any_vis = radii[grp] != cutlass.Int32(0)
    else:
        row = grp * 32 + lane
        vis = False
        if row < n_gauss:
            rx, ry = _ld_global_v2_i32(radii.iterator + row * 2)
            vis = rx > 0 and ry > 0
        any_vis = cute.arch.vote_any_sync(vis)
    if any_vis:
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


@cute.jit
def _store_rgb_warp_grads(grads, lane, warp, s_wgrad: cute.Tensor, k, n_fields: cutlass.Constexpr):
    """Reduce 9 (RGB) or 11 (RGB+absgrad) warp fields in 12/13 shfls into ``[k, field, warp]``.

    Fields ``>= 8`` rotate their warp slot by ``(warp + 1) & 3`` to eliminate 2-way STS bank
    conflicts with fields ``0..2``.
    """
    level = list(grads)
    for delta in cutlass.range_constexpr(4):
        d: cutlass.Constexpr = 16 >> delta
        upper = (lane & cutlass.Int32(d)) != cutlass.Int32(0)
        half: cutlass.Constexpr = len(level) // 2
        merged = []
        for j in cutlass.range_constexpr(half):
            a = level[j]
            b = level[j + half]
            keep = cutlass.select_(upper, b, a)
            send = cutlass.select_(upper, a, b)
            merged.append(keep + cute.arch.shuffle_sync_bfly(send, d))
        if cutlass.const_expr(len(level) % 2 == 1):
            tail = level[-1]
            merged.append(tail + cute.arch.shuffle_sync_bfly(tail, d))
        level = merged
    value = level[0] + cute.arch.shuffle_sync_bfly(level[0], 1)

    first = (lane & cutlass.Int32(3)) == cutlass.Int32(0)
    w_rot = (warp + cutlass.Int32(1)) & cutlass.Int32(3)
    row_base = k * (n_fields * 4)
    if cutlass.const_expr(n_fields == 9):
        extra = lane == cutlass.Int32(2)
        if first or extra:
            field = cutlass.select_(extra, cutlass.Int32(8), lane >> cutlass.Int32(2))
            w_slot = cutlass.select_(extra, w_rot, warp)
            s_wgrad[row_base + (field << cutlass.Int32(2)) + w_slot] = value
    else:
        l2 = lane == cutlass.Int32(2)
        l10 = lane == cutlass.Int32(10)
        l18 = lane == cutlass.Int32(18)
        if first or l2 or l10 or l18:
            q = lane >> cutlass.Int32(2)
            f_first = q + (q >> cutlass.Int32(2)) + ((q >> cutlass.Int32(1)) & cutlass.Int32(1))
            f_extra = cutlass.select_(
                l10,
                cutlass.Int32(10),
                cutlass.select_(l18, cutlass.Int32(7), cutlass.Int32(2)),
            )
            field = cutlass.select_(first, f_first, f_extra)
            w_slot = cutlass.select_(field >= cutlass.Int32(8), w_rot, warp)
            s_wgrad[row_base + (field << cutlass.Int32(2)) + w_slot] = value


@cute.jit
def _sum_zero_4w(s_wgrad: cute.Tensor, base_off):
    """Load 4 warps' SMEM gradient partials in one v4 LDS, zero the slot in place, return sum."""
    v0, v1, v2, v3 = _ld_shared_v4_f32(s_wgrad.iterator + base_off)
    z0 = cute.Float32(0.0)
    _st_shared_v4_f32(s_wgrad.iterator + base_off, z0, z0, z0, z0)
    return (v0 + v1) + (v2 + v3)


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
    mask_sh_grad: cutlass.Constexpr,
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
                            emit_c = True
                            if cutlass.const_expr(mask_sh_grad):
                                col_chk = (
                                    s_col[k * cdim + c]
                                    if cutlass.const_expr(cache_col)
                                    else colors[g * cdim + c]
                                )
                                emit_c = col_chk > cute.Float32(0.0)
                            if emit_c:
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
    ckpt_cnt: cute.Tensor,
    ckpt_meta: cute.Tensor,
    ckpt_buf: cute.Tensor,
    tile_lseg: cute.Tensor,
    rgb_out: cute.Tensor,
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
    split_ckpts: cutlass.Constexpr,
    split_stride: cutlass.Constexpr,
    mask_sh_grad: cutlass.Constexpr,
    has_compact_vis: cutlass.Constexpr,
):
    """16x16 backward: 4-warp 8x8 quadrants (a top and a bottom pixel per lane), per-half
    culling, cp.async AoS, tiles in `tile_order` when ``use_lpt``."""
    del n_isects
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5
    n_tiles = n_images * tiles_x * tiles_y
    # Split-K: block < n_tiles takes a tile from its last checkpoint (tile_lseg) to its end;
    # block n_tiles + i takes the split_stride entries before the boundary of checkpoint i.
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
    n_vecs: cutlass.Constexpr = aos_stride // 4
    n_fields: cutlass.Constexpr = 6 + cdim + (2 if compute_absgrad else 0)
    use_fast_rgb: cutlass.Constexpr = cdim == 3
    wgrad_stride: cutlass.Constexpr = n_fields | 1

    smem = SmemAllocator()
    s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * chunk_sz), byte_alignment=16)
    s_aos = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(2 * chunk_sz * aos_stride), byte_alignment=16
    )
    if cutlass.const_expr(use_fast_rgb):
        # [k, field, warp] layout (16B aligned per (k, field) float4) for 12/13-shfl rotated STS
        # and single v4 LDS + zero-in-place flush.
        s_wgrad = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(chunk_sz * n_fields * 4), byte_alignment=16
        )
        s_whit_mask = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(4), byte_alignment=16)
    else:
        s_wgrad = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(4 * chunk_sz * wgrad_stride), byte_alignment=16
        )
        # Double-buffered s_whit (2 * 128 ints = 1 KB): cleared during prefetch without extra bar.
        s_whit = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout(2 * 4 * chunk_sz), byte_alignment=16
        )
    s_wmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4))
    # Block/warp-uniform metadata kept in SMEM so live registers stay <= 56 across the inner loop.
    s_bmeta_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout(16), byte_alignment=16)
    s_bmeta_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), byte_alignment=16)

    if not skip_blk:
        if cutlass.const_expr(not use_fast_rgb):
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
        if tid == 0:
            s_bmeta_i[0] = start
            s_bmeta_i[1] = seg_lo
        if lane == 0:
            s_bmeta_f[warp] = cute.Float32(wx_base) + cute.Float32(4.0)
            s_bmeta_f[4 + warp] = cute.Float32(wy_base) + cute.Float32(4.0)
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
                if cutlass.const_expr(split_ckpts > 0):
                    ll = cute.min(ll, seg_hi - 1)
                    if ll < seg_lo:
                        ll = cutlass.Int32(-1)
                last_arr[p] = ll
                tf = final_t[pix_idx]
                T_arr[p] = tf
                bg_dot = cute.Float32(0.0)
                for c in cutlass.range_constexpr(cdim):
                    g_c = v_rgb[pix_idx * cdim + c]
                    vr[p, c] = g_c
                    if cutlass.const_expr(has_bg):
                        bg_dot = bg_dot + bg_reg[c] * g_c
                        if is_tile_blk:
                            bg_acc[c] = bg_acc[c] + tf * g_c
                if cutlass.const_expr(use_tf_vabg):
                    if cutlass.const_expr(has_alpha_grad):
                        tf_vabg_arr[p] = tf * (v_alpha[pix_idx] - bg_dot)
                    else:
                        tf_vabg_arr[p] = -tf * bg_dot
                if cutlass.const_expr(split_ckpts > 0):
                    if ck_slot >= 0:
                        # Start from the checkpoint: the transmittance before the boundary, and
                        # dot(v_rgb, colour blended from the boundary on).
                        ck_base = (
                            ck_slot * ((1 + cdim) * 256) + (py - ty * 16) * 16 + (px - tx * 16)
                        )
                        T_arr[p] = ckpt_buf[ck_base]
                        bd = cute.Float32(0.0)
                        for c in cutlass.range_constexpr(cdim):
                            behind = rgb_out[pix_idx * cdim + c] - ckpt_buf[ck_base + (1 + c) * 256]
                            if cutlass.const_expr(has_bg):
                                behind = behind - tf * bg_reg[c]
                            bd = bd + vr[p, c] * behind
                        back_dot[p] = bd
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
            s_bmeta_i[4 + warp] = top_max
            s_bmeta_i[8 + warp] = bot_max
            s_bmeta_i[12 + warp] = warp_max
        cute.arch.sync_threads()
        block_max = cute.max(cute.max(s_wmax[0], s_wmax[1]), cute.max(s_wmax[2], s_wmax[3]))

        if cutlass.const_expr(not use_fast_rgb):
            gc_local = cute.make_rmem_tensor(cdim, cutlass.Float32)

        chunk_end = block_max + 1
        if chunk_end > s_bmeta_i[1]:
            cur = cutlass.Int32(0)
            chunk_start = cute.max(s_bmeta_i[1], chunk_end - chunk_sz)
            chunk_len = chunk_end - chunk_start

            if warp < n_vecs and lane < chunk_len:
                g0 = flatten_ids[s_bmeta_i[0] + chunk_start + lane]
                if warp == 0:
                    s_gid[lane] = g0
                if g0 >= 0:
                    _cp_async_16(
                        s_aos.iterator + lane * aos_stride + warp * 4,
                        packed_attrs.iterator + g0 * aos_stride + warp * 4,
                    )
            cute.arch.cp_async_commit_group()
            if cutlass.const_expr(use_fast_rgb):
                # Clear all chunk_sz * n_fields float4 partials once while chunk 0 prefetches;
                # each chunk's flush zeroes consumed slots in place.
                z0 = cute.Float32(0.0)
                _st_shared_v4_f32(s_wgrad.iterator + tid * 4, z0, z0, z0, z0)
                _st_shared_v4_f32(s_wgrad.iterator + (tid + 128) * 4, z0, z0, z0, z0)
                rem_f4: cutlass.Constexpr = chunk_sz * n_fields - 256
                if tid < rem_f4:
                    _st_shared_v4_f32(s_wgrad.iterator + (tid + 256) * 4, z0, z0, z0, z0)
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            while chunk_end > s_bmeta_i[1]:
                nxt = cutlass.Int32(1) - cur
                has_next = chunk_start > s_bmeta_i[1]

                if has_next:
                    next_start = cute.max(s_bmeta_i[1], chunk_start - chunk_sz)
                    next_len = chunk_start - next_start
                    nxt_off = nxt * chunk_sz
                    if cutlass.const_expr(not use_fast_rgb):
                        s_whit[nxt * 128 + tid] = cutlass.Int32(0)
                    if warp < n_vecs and lane < next_len:
                        g_n = flatten_ids[s_bmeta_i[0] + next_start + lane]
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
                warp_hit_bits = cutlass.Uint32(0)
                w_max_c = s_bmeta_i[12 + warp]
                if chunk_start <= w_max_c:
                    # Lane j tests staged Gaussian j against the warp's top and bottom 8x4 halves.
                    step_l = chunk_start + lane
                    hit_t = False
                    hit_b = False
                    if lane < chunk_len and step_l <= w_max_c:
                        if s_gid[cur_off + lane] >= 0:
                            st = (cur_off + lane) * aos_stride
                            mx_j, my_j, c0_j, c1_j = _ld_shared_v4_f32(s_aos.iterator + st)
                            c2_j = s_aos[st + 4]
                            if cutlass.const_expr(aos_stride == 12):
                                lim_j = s_aos[st + _AOS_CULL_SLOT]
                            else:
                                lim_j = _cull_limit(c0_j, c1_j, c2_j, s_aos[st + 5])
                            in_t, in_b = _rect_min_sigma_le_pair_y(
                                mx_j,
                                my_j,
                                c0_j,
                                c1_j,
                                c2_j,
                                lim_j,
                                s_bmeta_f[warp],
                                s_bmeta_f[4 + warp],
                                2.0,
                                3.5,
                                1.5,
                            )
                            hit_t = step_l <= s_bmeta_i[4 + warp] and in_t
                            hit_b = step_l <= s_bmeta_i[8 + warp] and in_b
                    live_t = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_t))
                    live_b = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_b))
                    live = live_t | live_b

                    # Traverse surviving Gaussians strictly in reverse (descending bit) order.
                    while live != cutlass.Uint32(0):
                        k = cutlass.Int32(31) - cutlass.Int32(cute.arch.clz(live))
                        bit_k = cutlass.Uint32(1) << cutlass.Uint32(k)
                        live = live ^ bit_k
                        step = chunk_start + k

                        if cutlass.const_expr(use_fast_rgb):
                            gc0 = cute.Float32(0.0)
                            gc1 = cute.Float32(0.0)
                            gc2 = cute.Float32(0.0)
                        else:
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
                        if cutlass.const_expr(use_fast_rgb):
                            col2 = s_aos[sb + 8]
                        else:
                            cols = [col0, col1]
                            for c in cutlass.range_constexpr(2, cdim):
                                cols.append(s_aos[sb + 6 + c])
                        dx = mx - px_f

                        for p in cutlass.range_constexpr(2):
                            live_p = live_t if cutlass.const_expr(p == 0) else live_b
                            if (live_p & bit_k) != cutlass.Uint32(0) and step <= last_arr[p]:
                                dy = my - py_arr[p]
                                sigma = (
                                    cute.Float32(0.5) * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                                )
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
                                    if cutlass.const_expr(use_fast_rgb):
                                        vr0 = vr[p, 0]
                                        vr1 = vr[p, 1]
                                        vr2 = vr[p, 2]
                                        c_dot = col0 * vr0 + col1 * vr1 + col2 * vr2
                                        gc0 = gc0 + fac * vr0
                                        gc1 = gc1 + fac * vr1
                                        gc2 = gc2 + fac * vr2
                                    else:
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

                        if cute.arch.vote_any_sync(any_p):
                            if cutlass.const_expr(use_fast_rgb):
                                warp_hit_bits = warp_hit_bits | bit_k
                                vals = [g_mx, g_my, g_c0, g_c1, g_c2, g_op, gc0, gc1, gc2]
                                if cutlass.const_expr(compute_absgrad):
                                    vals.append(g_ax)
                                    vals.append(g_ay)
                                _store_rgb_warp_grads(vals, lane, warp, s_wgrad, k, n_fields)
                            else:
                                if cutlass.const_expr(not compute_absgrad):
                                    if any_p:
                                        vx_s = g_mx
                                        vy_s = g_my
                                        g_mx = c0 * vx_s + c1 * vy_s
                                        g_my = c1 * vx_s + c2 * vy_s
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

                if cutlass.const_expr(use_fast_rgb):
                    if lane == 0:
                        s_whit_mask[warp] = warp_hit_bits
                    cute.arch.sync_threads()

                    # Flush current chunk while nxt cp.async remains in flight.
                    any_hit = s_whit_mask[0] | s_whit_mask[1] | s_whit_mask[2] | s_whit_mask[3]
                    if lane < chunk_len and (
                        (any_hit >> cutlass.Uint32(lane)) & cutlass.Uint32(1)
                    ) != cutlass.Uint32(0):
                        g_out = s_gid[cur_off + lane]
                        if g_out >= 0:
                            if cutlass.const_expr(has_compact_vis):
                                g_out = _f32_as_i32(
                                    s_aos[(cur_off + lane) * aos_stride + _AOS_GID_SLOT]
                                )
                            k_base = lane * (n_fields * 4)
                            if warp == 0:
                                v0 = _sum_zero_4w(s_wgrad, k_base)
                                v1 = _sum_zero_4w(s_wgrad, k_base + 4)
                                if cutlass.const_expr(compute_absgrad):
                                    gmx = v0
                                    gmy = v1
                                else:
                                    sa_f = (cur_off + lane) * aos_stride
                                    c0_f = s_aos[sa_f + 2]
                                    c1_f = s_aos[sa_f + 3]
                                    c2_f = s_aos[sa_f + 4]
                                    gmx = c0_f * v0 + c1_f * v1
                                    gmy = c1_f * v0 + c2_f * v1
                                if gmx != 0.0:
                                    _red_add_gpu(g_means2d.iterator + g_out * 2, gmx)
                                if gmy != 0.0:
                                    _red_add_gpu(g_means2d.iterator + g_out * 2 + 1, gmy)
                                if cutlass.const_expr(compute_absgrad):
                                    v9 = _sum_zero_4w(s_wgrad, k_base + 36)
                                    if v9 != 0.0:
                                        _red_add_gpu(g_absgrad.iterator + g_out * 2, v9)
                            elif warp == 1:
                                v2 = cute.Float32(0.5) * _sum_zero_4w(s_wgrad, k_base + 8)
                                v3 = _sum_zero_4w(s_wgrad, k_base + 12)
                                v4 = cute.Float32(0.5) * _sum_zero_4w(s_wgrad, k_base + 16)
                                if v2 != 0.0:
                                    _red_add_gpu(g_conics.iterator + g_out * 3, v2)
                                if v3 != 0.0:
                                    _red_add_gpu(g_conics.iterator + g_out * 3 + 1, v3)
                                if v4 != 0.0:
                                    _red_add_gpu(g_conics.iterator + g_out * 3 + 2, v4)
                            elif warp == 2:
                                v5 = _sum_zero_4w(s_wgrad, k_base + 20)
                                v6 = _sum_zero_4w(s_wgrad, k_base + 24)
                                if v5 != 0.0:
                                    _red_add_gpu(g_opacities.iterator + g_out, v5)
                                if v6 != 0.0:
                                    emit0 = True
                                    if cutlass.const_expr(mask_sh_grad):
                                        emit0 = s_aos[
                                            (cur_off + lane) * aos_stride + 6
                                        ] > cute.Float32(0.0)
                                    if emit0:
                                        _red_add_gpu(g_colors.iterator + g_out * 3, v6)
                                if cutlass.const_expr(compute_absgrad):
                                    v10 = _sum_zero_4w(s_wgrad, k_base + 40)
                                    if v10 != 0.0:
                                        _red_add_gpu(g_absgrad.iterator + g_out * 2 + 1, v10)
                            else:
                                v7 = _sum_zero_4w(s_wgrad, k_base + 28)
                                v8 = _sum_zero_4w(s_wgrad, k_base + 32)
                                if v7 != 0.0:
                                    emit1 = True
                                    if cutlass.const_expr(mask_sh_grad):
                                        emit1 = s_aos[
                                            (cur_off + lane) * aos_stride + 7
                                        ] > cute.Float32(0.0)
                                    if emit1:
                                        _red_add_gpu(g_colors.iterator + g_out * 3 + 1, v7)
                                if v8 != 0.0:
                                    emit2 = True
                                    if cutlass.const_expr(mask_sh_grad):
                                        emit2 = s_aos[
                                            (cur_off + lane) * aos_stride + 8
                                        ] > cute.Float32(0.0)
                                    if emit2:
                                        _red_add_gpu(g_colors.iterator + g_out * 3 + 2, v8)
                    if has_next:
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()
                else:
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
                                if cutlass.const_expr(has_compact_vis):
                                    g_out = _f32_as_i32(
                                        s_aos[(cur_off + lane) * aos_stride + _AOS_GID_SLOT]
                                    )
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
                chunk_start = cute.max(s_bmeta_i[1], chunk_end - chunk_sz)
                chunk_len = chunk_end - chunk_start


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


@functools.lru_cache(maxsize=256)
def _get_pack_aos_compact_call(m_count: int, cdim: int):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_pack_aos_compact,
        compile_key=launch_pack_aos_compact,
        output_shape_dtype=jax.ShapeDtypeStruct((max(m_count, 1) * 12,), jnp.float32),
        use_static_tensors=True,
        vmap_method="sequential",
        n_gauss=m_count,
        cdim=cdim,
    )


@functools.lru_cache(maxsize=256)
def _get_pack_aos_sh3_call(m_count: int):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_pack_aos_sh3,
        compile_key=launch_pack_aos_sh3,
        output_shape_dtype=jax.ShapeDtypeStruct((max(m_count, 1) * 12,), jnp.float32),
        use_static_tensors=True,
        vmap_method="sequential",
        n_gauss=m_count,
    )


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
    ckpt_cnt: cute.Tensor,
    ckpt_meta: cute.Tensor,
    ckpt_buf: cute.Tensor,
    tile_lseg: cute.Tensor,
    rgb_out: cute.Tensor,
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
    has_vis_words: cutlass.Constexpr,
    split_ckpts: cutlass.Constexpr,
    split_stride: cutlass.Constexpr,
    mask_sh_grad: cutlass.Constexpr,
    has_compact_vis: cutlass.Constexpr,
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
            has_vis_words,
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
                ckpt_cnt,
                ckpt_meta,
                ckpt_buf,
                tile_lseg,
                rgb_out,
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
                split_ckpts,
                split_stride,
                mask_sh_grad,
                has_compact_vis,
            ).launch(
                grid=[n_images * tiles_x * tiles_y + split_ckpts, 1, 1],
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
                mask_sh_grad,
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
    has_vis_words: bool = False,
    has_compact_vis: bool = False,
):
    from cutlass.jax import cutlass_call

    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    use_aos = has_compact_vis or _should_use_aos(cdim, m_count, n_isects, save_bwd_state)
    aos_stride = 8 if cdim <= 2 else 12
    packed_elems = max(m_count, 1) * aos_stride if (use_aos and not has_compact_vis) else 1
    use_lpt = _should_use_lpt(tile_size, n_imgs * tw * th, n_isects)
    split = _bwd_split_ckpts(tile_size, cdim, use_aos, n_isects) if save_bwd_state else 0
    return cutlass_call(
        launch_forward_3dgs,
        compile_key=launch_forward_3dgs,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.int32),
            jax.ShapeDtypeStruct((packed_elems,), jnp.float32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((max(2 * split, 1),), jnp.int32),
            jax.ShapeDtypeStruct((max(split * (1 + cdim) * 256, 1),), jnp.float32),
            jax.ShapeDtypeStruct((n_imgs * tw * th if split else 1,), jnp.int32),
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
        has_radii=has_radii and use_aos and not has_compact_vis,
        has_vis_words=has_vis_words and use_aos and not has_compact_vis,
        has_compact_vis=has_compact_vis,
        split_ckpts=split,
        split_stride=_BWD_SPLIT_STRIDE,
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
    has_vis_words: bool = False,
    mask_sh_grad: bool = False,
    has_compact_vis: bool = False,
):
    from cutlass.jax import cutlass_call

    m_alloc = max(m_count, 1)
    use_aos = has_compact_vis or _should_use_aos(cdim, m_count, n_isects, True)
    aos_stride = 8 if cdim <= 2 else 12
    use_lpt = _should_use_lpt(tile_size, n_imgs * tw * th, n_isects)
    split = _bwd_split_ckpts(tile_size, cdim, use_aos, n_isects)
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
        has_vis_words=has_vis_words and skip_zero,
        split_ckpts=split,
        split_stride=_BWD_SPLIT_STRIDE,
        mask_sh_grad=mask_sh_grad and cdim == 3,
        has_compact_vis=has_compact_vis,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=tuple(range(12, 31)),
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
    compact_aos,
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
    has_vis_words: bool,
    mask_sh_grad: bool,
    has_compact_vis: bool,
):
    del carrier, has_carrier, has_alpha_grad, skip_zero, mask_sh_grad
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
        has_vis_words,
        has_compact_vis,
    )
    order = _tile_order_arg(off_a, pc_a, tile_size, n_imgs * tw * th, n_isects, has_pair_count)
    rgb, alpha, *_ = fwd(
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
        compact_aos,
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
    compact_aos,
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
    has_vis_words,
    mask_sh_grad,
    has_compact_vis,
):
    del carrier, has_carrier, has_alpha_grad, mask_sh_grad
    rad_a = rad_a.value
    compact_aos = compact_aos.value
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
        has_vis_words,
        has_compact_vis,
    )
    order = _tile_order_arg(off_a, pc_a, tile_size, n_imgs * tw * th, n_isects, has_pair_count)
    rgb, alpha, final_t, last_local, packed_attrs, ck_cnt, ck_meta, ck_buf, t_lseg = fwd(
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
        compact_aos,
    )
    use_aos = has_compact_vis or _should_use_aos(cdim, m_count, n_isects, True)
    # The Split-K backward starts checkpoint blocks from the rendered colour.
    split_on = _bwd_split_ckpts(tile_size, cdim, use_aos, n_isects) > 0
    dummy1 = jnp.zeros((1,), dtype=jnp.float32)
    if use_aos:
        saved_soa = (dummy1, dummy1, dummy1, dummy1)
        saved_aos = compact_aos if has_compact_vis else packed_attrs
    else:
        saved_soa = (m2d, con, col, opa)
        saved_aos = dummy1
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
    ), (
        *saved_soa,
        saved_aos,
        bg,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
        order,
        rad_a if skip_zero else jnp.zeros((1,), dtype=jnp.int32),
        (ck_cnt, ck_meta, ck_buf, t_lseg, rgb if split_on else dummy1),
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
    has_vis_words,
    mask_sh_grad,
    has_compact_vis,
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
        split_res,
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
        has_vis_words,
        mask_sh_grad,
        has_compact_vis,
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
        *split_res,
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
    compact_vis: tuple[Array, Array] | None = None,
    radii: Array | None = None,
    vis_words: Array | None = None,
    skip_invisible_zero: bool = False,
    mask_sh_grad: bool = False,
    sh3: tuple[Array, Array, Array, Array] | None = None,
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
    has_compact_vis = compact_vis is not None and n_isects > 0 and M > 0
    if sh3 is not None and not (has_compact_vis and mask_sh_grad and n_imgs == 1 and D == 3):
        raise ValueError("SH3 packing requires compact single-camera RGB with deferred gradients")
    if has_compact_vis:
        if tile_size != 16 or D not in (3, 4):
            raise ValueError("compact_vis requires tile_size=16 and 3 or 4 channels")
        assert compact_vis is not None
        vis_order_1d = compact_vis[0].astype(jnp.int32).reshape(-1)
        vis_count_1d = jnp.asarray(compact_vis[1], dtype=jnp.int32).reshape(1)
        if sh3 is not None:
            compact_aos = _get_pack_aos_sh3_call(M)(
                jax.lax.stop_gradient(m2d_flat.reshape(-1)),
                jax.lax.stop_gradient(con_flat.reshape(-1)),
                jax.lax.stop_gradient(col_flat.reshape(-1)),
                jax.lax.stop_gradient(opa_flat),
                vis_order_1d,
                vis_count_1d,
                jax.lax.stop_gradient(sh3[0].astype(jnp.float32).reshape(-1)),
                jax.lax.stop_gradient(sh3[1].astype(jnp.float32).reshape(-1)),
                jax.lax.stop_gradient(sh3[2].astype(jnp.float32).reshape(-1)),
                sh3[3].astype(jnp.int32).reshape(1),
            )
        else:
            compact_aos = _get_pack_aos_compact_call(M, D)(
                jax.lax.stop_gradient(m2d_flat.reshape(-1)),
                jax.lax.stop_gradient(con_flat.reshape(-1)),
                jax.lax.stop_gradient(col_flat.reshape(-1)),
                jax.lax.stop_gradient(opa_flat),
                vis_order_1d,
                vis_count_1d,
            )
    else:
        compact_aos = jnp.zeros((1,), dtype=jnp.float32)

    has_vis_words = (
        vis_words is not None
        and M > 0
        and vis_words.ndim >= 1
        and (
            int(vis_words.size) * 32 == M
            or int(vis_words.size) == int(vis_words.shape[-1]) == (M + 31) // 32
        )
    )
    has_radii = (not has_vis_words) and radii is not None and M > 0 and int(radii.size) == 2 * M
    if has_vis_words:
        assert vis_words is not None
        rad_arg = jnp.asarray(vis_words, dtype=jnp.int32).reshape(-1)
    elif has_radii:
        rad_arg = jnp.asarray(radii, dtype=jnp.int32).reshape(-1)
    else:
        rad_arg = jnp.zeros((1,), dtype=jnp.int32)
    skip_zero = bool(skip_invisible_zero) and (has_radii or has_vis_words)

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
        compact_aos,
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
        has_vis_words,
        bool(mask_sh_grad and D == 3),
        has_compact_vis,
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, D),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
    )
