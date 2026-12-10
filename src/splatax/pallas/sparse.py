# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU sparse rasterization, contributing-Gaussian queries, and index-range kernels."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import Array
from jax.experimental import pallas as pl
from jax.experimental.mosaic import gpu as mgpu
from jax.experimental.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, scf
from jaxlib.mlir.dialects import gpu as gpu_d
from jaxlib.mlir.dialects import math as math_d
from jaxlib.mlir.dialects import memref as memref_d

from .._constants import (
    ALPHA_THRESHOLD,
    FILTER_INV_SQUARE_2DGS,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from .._math import _normalize_backgrounds, _normalize_tile_masks
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _emit_atomic_add_elem,
    _extract_splat,
    _ptx_bar_red_or_cta,
    _ptx_bar_warp_sync,
    _ptx_brev,
    _ptx_clz,
    _ptx_ex2_approx,
    _ptx_ld_global_v2_f32,
    _ptx_popc,
    _ptx_rcp_approx,
    _ptx_shfl_bfly_i32,
    _ptx_shfl_idx_i32,
    _ptx_vote_any,
    _ptx_vote_ballot,
    mgpu_call,
    mgpu_planar_snake_2d,
    mgpu_program_id,
    mgpu_zero_buffers,
)
from ._vma import vary_outputs, vma_bwd, vma_fwd
from .isect import (
    _bucket_pairs,
    _fill_tail_pallas,
    _gather_scan_counts_pallas,
    _radix_sort_pairs_pallas,
    isect_offset_encode_pallas,
)

_NEG_LOG2E: float = -1.4426950408889634
_NO_REDUCE = plgpu.CompilerParams(reduction_scratch_bytes=0)


# ---------------------------------------------------------------------------
# Shared host & MLIR helpers
# ---------------------------------------------------------------------------


def _tpm_to_u32(tile_pixel_mask: Array) -> tuple[Array, int]:
    """View a ``uint32`` or ``uint64`` tile pixel bitmask as flat ``uint32`` words."""
    if tile_pixel_mask.dtype == jnp.uint64:
        return (
            jax.lax.bitcast_convert_type(tile_pixel_mask, jnp.uint32).reshape(-1),
            int(tile_pixel_mask.shape[-1]) * 2,
        )
    return tile_pixel_mask.astype(jnp.uint32).reshape(-1), int(tile_pixel_mask.shape[-1])


def _safe_contrib_inputs(means2d: Array, conics: Array, opacities: Array):
    m = int(opacities.size)
    if m == 0:
        return (
            jnp.zeros((2,), dtype=jnp.float32),
            jnp.zeros((3,), dtype=jnp.float32),
            jnp.zeros((1,), dtype=jnp.float32),
        )
    return (
        means2d.astype(jnp.float32).reshape(-1),
        conics.astype(jnp.float32).reshape(-1),
        opacities.astype(jnp.float32).reshape(-1),
    )


def _mlir_warp_sum_f32(val: ir.Value) -> ir.Value:
    acc = val
    for delta in (16, 8, 4, 2, 1):
        acc = arith.addf(acc, mgpu.utils.shfl_bfly(acc, delta))
    return acc


def _mlir_warp_max_i32(val: ir.Value) -> ir.Value:
    acc = val
    for delta in (16, 8, 4, 2, 1):
        other = _ptx_shfl_bfly_i32(acc, delta)
        acc = arith.select(arith.cmpi(arith.CmpIPredicate.sgt, acc, other), acc, other)
    return acc


def _mlir_decode_active_tile_pits(
    tpm_u32_ir: ir.Value,
    at_idx_i32: ir.Value,
    tid_i32: ir.Value,
    tid_idx: ir.Value,
    warp_i32: ir.Value,
    warp_idx: ir.Value,
    lane_i32: ir.Value,
    s_wcnt_ir: ir.Value,
    s_pits_ir: ir.Value,
    *,
    tile_size: int,
    n_words_u32: int,
) -> None:
    """Compact active pixel indices within a tile (<=256 bits) into ``s_pits`` (2 CTA barriers).

    Zero-initializes ``s_pits`` before scattering so duplicate sparse pixels deterministically
    resolve overflow slots to 0 (matching Pure JAX ``argmax`` and CuTe).
    """
    idx_ty = ir.IndexType.get()
    i1 = ir.IntegerType.get_signless(1)
    i32 = ir.IntegerType.get_signless(32)
    c0_i1 = arith.constant(i1, 0)
    c0_i32 = arith.constant(i32, 0)
    c1_i32 = arith.constant(i32, 1)
    max_bits = tile_size * tile_size

    if max_bits == 256:
        w_i = arith.shrui(tid_i32, arith.constant(i32, 5))
        b_i = arith.andi(tid_i32, arith.constant(i32, 31))
        w_off = arith.addi(arith.muli(at_idx_i32, arith.constant(i32, n_words_u32)), w_i)
        word = memref_d.load(tpm_u32_ir, [arith.index_cast(idx_ty, w_off)])
        bit = arith.andi(arith.shrui(word, b_i), c1_i32)
        is_set = arith.cmpi(arith.CmpIPredicate.ne, bit, c0_i32)
    else:
        in_bits = arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, max_bits))
        if_bit = scf.IfOp(in_bits, [i1], has_else=True)
        with ir.InsertionPoint(if_bit.then_block):
            w_i = arith.shrui(tid_i32, arith.constant(i32, 5))
            b_i = arith.andi(tid_i32, arith.constant(i32, 31))
            w_off = arith.addi(arith.muli(at_idx_i32, arith.constant(i32, n_words_u32)), w_i)
            word = memref_d.load(tpm_u32_ir, [arith.index_cast(idx_ty, w_off)])
            bit = arith.andi(arith.shrui(word, b_i), c1_i32)
            scf.yield_([arith.cmpi(arith.CmpIPredicate.ne, bit, c0_i32)])
        with ir.InsertionPoint(if_bit.else_block):
            scf.yield_([c0_i1])
        is_set = if_bit.results[0]

    mask_u = _ptx_vote_ballot(is_set)
    lanemask_lt = arith.subi(arith.shli(c1_i32, lane_i32), c1_i32)
    lane_rank = _ptx_popc(arith.andi(mask_u, lanemask_lt))
    warp_cnt = _ptx_popc(mask_u)

    memref_d.store(c0_i32, s_pits_ir, [tid_idx])
    if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c0_i32))
    with ir.InsertionPoint(if_l0.then_block):
        memref_d.store(warp_cnt, s_wcnt_ir, [warp_idx])
        scf.yield_([])
    gpu_d.barrier()

    base = c0_i32
    for w_i in range(8):
        w_val = memref_d.load(s_wcnt_ir, [arith.constant(idx_ty, w_i)])
        lt_w = arith.cmpi(arith.CmpIPredicate.slt, arith.constant(i32, w_i), warp_i32)
        base = arith.select(lt_w, arith.addi(base, w_val), base)
    if_set = scf.IfOp(is_set)
    with ir.InsertionPoint(if_set.then_block):
        dst = arith.index_cast(idx_ty, arith.addi(base, lane_rank))
        memref_d.store(tid_i32, s_pits_ir, [dst])
        scf.yield_([])
    gpu_d.barrier()


# ---------------------------------------------------------------------------
# 1. Sparse active-tile intersection (2-pass GPU count + emit + Pallas radix sort)
# ---------------------------------------------------------------------------


def _isect_sparse_count_pallas(
    m2d_1d: Array,
    rad_1d: Array,
    img_1d: Array,
    tile_to_at: Array,
    *,
    m_count: int,
    n_gauss_per_img: int,
    n_images: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool,
) -> Array:
    block = 256
    tiles_per_img = tile_width * tile_height

    def kernel(m2d_ref, rad_ref, img_ref, t2a_ref, out_ref):
        @plgpu.inline_mgpu(
            arg_types=(_REF_RO, _REF_RO, _REF_RO, _REF_RO, _REF_WO),
            return_type=(),
        )
        def _run_count(ctx, m2r, radr, imgr, t2ar, outr):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            i_i32 = arith.addi(arith.muli(bid_i32, arith.constant(i32, block)), tid_i32)

            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c_tw = arith.constant(i32, tile_width)
            c_th = arith.constant(i32, tile_height)
            c_tpi = arith.constant(i32, tiles_per_img)
            c_nimg = arith.constant(i32, n_images)
            c_inv_ts = arith.constant(f32, float(1.0 / tile_size))

            if_in = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, i_i32, arith.constant(i32, m_count))
            )
            with ir.InsertionPoint(if_in.then_block):
                i_idx = arith.index_cast(idx_ty, i_i32)
                i2 = arith.muli(i_idx, c2_idx)
                rx = memref_d.load(radr, [i2])
                ry = memref_d.load(radr, [arith.addi(i2, c1_idx)])
                vis = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                    arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                )
                if_vis = scf.IfOp(vis, [i32], has_else=True)
                with ir.InsertionPoint(if_vis.then_block):
                    mx = memref_d.load(m2r, [i2])
                    my = memref_d.load(m2r, [arith.addi(i2, c1_idx)])
                    rxf = arith.sitofp(f32, rx)
                    ryf = arith.sitofp(f32, ry)
                    tx0 = arith.maxsi(
                        c0_i32,
                        arith.fptosi(i32, math_d.floor(arith.mulf(arith.subf(mx, rxf), c_inv_ts))),
                    )
                    tx1 = arith.minsi(
                        c_tw,
                        arith.fptosi(i32, math_d.ceil(arith.mulf(arith.addf(mx, rxf), c_inv_ts))),
                    )
                    ty0 = arith.maxsi(
                        c0_i32,
                        arith.fptosi(i32, math_d.floor(arith.mulf(arith.subf(my, ryf), c_inv_ts))),
                    )
                    ty1 = arith.minsi(
                        c_th,
                        arith.fptosi(i32, math_d.ceil(arith.mulf(arith.addf(my, ryf), c_inv_ts))),
                    )
                    img_i = (
                        memref_d.load(imgr, [i_idx])
                        if packed
                        else arith.divui(i_i32, arith.constant(i32, n_gauss_per_img))
                    )
                    in_box = arith.andi(
                        arith.andi(
                            arith.cmpi(arith.CmpIPredicate.sgt, tx1, tx0),
                            arith.cmpi(arith.CmpIPredicate.sgt, ty1, ty0),
                        ),
                        arith.andi(
                            arith.cmpi(arith.CmpIPredicate.sge, img_i, c0_i32),
                            arith.cmpi(arith.CmpIPredicate.slt, img_i, c_nimg),
                        ),
                    )
                    if_box = scf.IfOp(in_box, [i32], has_else=True)
                    with ir.InsertionPoint(if_box.then_block):
                        base_t = arith.muli(img_i, c_tpi)
                        y_for = scf.ForOp(ty0, ty1, c1_i32, [c0_i32])
                        with ir.InsertionPoint(y_for.body):
                            ty = y_for.induction_variable
                            cnt_y = y_for.inner_iter_args[0]
                            row_t = arith.addi(base_t, arith.muli(ty, c_tw))
                            x_for = scf.ForOp(tx0, tx1, c1_i32, [cnt_y])
                            with ir.InsertionPoint(x_for.body):
                                tx = x_for.induction_variable
                                cnt_x = x_for.inner_iter_args[0]
                                t_pos = arith.index_cast(idx_ty, arith.addi(row_t, tx))
                                at_idx = memref_d.load(t2ar, [t_pos])
                                inc = arith.select(
                                    arith.cmpi(arith.CmpIPredicate.sge, at_idx, c0_i32),
                                    c1_i32,
                                    c0_i32,
                                )
                                scf.yield_([arith.addi(cnt_x, inc)])
                            scf.yield_([x_for.results[0]])
                        scf.yield_([y_for.results[0]])
                    with ir.InsertionPoint(if_box.else_block):
                        scf.yield_([c0_i32])
                    scf.yield_([if_box.results[0]])
                with ir.InsertionPoint(if_vis.else_block):
                    scf.yield_([c0_i32])
                memref_d.store(if_vis.results[0], outr, [i_idx])
                scf.yield_([])

        _run_count(m2d_ref, rad_ref, img_ref, t2a_ref, out_ref)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m_count,), jnp.int32),
        grid=(pl.cdiv(m_count, block),),
        num_threads=2,
        uninit_outputs=True,
        compiler_params=_NO_REDUCE,
        pdl_wait=True,
        pdl_launch=True,
    )(m2d_1d, rad_1d, img_1d, tile_to_at)


def _isect_sparse_emit_pallas(
    m2d_1d: Array,
    rad_1d: Array,
    img_1d: Array,
    tile_to_at: Array,
    order: Array,
    offsets_ord: Array,
    *,
    m_count: int,
    n_gauss_per_img: int,
    n_images: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    alloc: int,
    packed: bool,
) -> tuple[Array, Array]:
    block = 256
    tiles_per_img = tile_width * tile_height

    def kernel(m2d_ref, rad_ref, img_ref, t2a_ref, ord_ref, off_ref, ok_ref, of_ref):
        @plgpu.inline_mgpu(
            arg_types=(*(_REF_RO,) * 6, _REF_WO, _REF_WO),
            return_type=(),
        )
        def _run_emit(ctx, m2r, radr, imgr, t2ar, ordr, offr, okr, ofr):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            ord_i = arith.addi(arith.muli(bid_i32, arith.constant(i32, block)), tid_i32)

            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c_tw = arith.constant(i32, tile_width)
            c_th = arith.constant(i32, tile_height)
            c_tpi = arith.constant(i32, tiles_per_img)
            c_nimg = arith.constant(i32, n_images)
            c_alloc = arith.constant(i32, alloc)
            c_inv_ts = arith.constant(f32, float(1.0 / tile_size))

            if_in = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, ord_i, arith.constant(i32, m_count))
            )
            with ir.InsertionPoint(if_in.then_block):
                ord_idx = arith.index_cast(idx_ty, ord_i)
                i_i32 = memref_d.load(ordr, [ord_idx])
                i_idx = arith.index_cast(idx_ty, i_i32)
                i2 = arith.muli(i_idx, c2_idx)
                rx = memref_d.load(radr, [i2])
                ry = memref_d.load(radr, [arith.addi(i2, c1_idx)])
                vis = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                    arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                )
                if_vis = scf.IfOp(vis)
                with ir.InsertionPoint(if_vis.then_block):
                    mx = memref_d.load(m2r, [i2])
                    my = memref_d.load(m2r, [arith.addi(i2, c1_idx)])
                    rxf = arith.sitofp(f32, rx)
                    ryf = arith.sitofp(f32, ry)
                    tx0 = arith.maxsi(
                        c0_i32,
                        arith.fptosi(i32, math_d.floor(arith.mulf(arith.subf(mx, rxf), c_inv_ts))),
                    )
                    tx1 = arith.minsi(
                        c_tw,
                        arith.fptosi(i32, math_d.ceil(arith.mulf(arith.addf(mx, rxf), c_inv_ts))),
                    )
                    ty0 = arith.maxsi(
                        c0_i32,
                        arith.fptosi(i32, math_d.floor(arith.mulf(arith.subf(my, ryf), c_inv_ts))),
                    )
                    ty1 = arith.minsi(
                        c_th,
                        arith.fptosi(i32, math_d.ceil(arith.mulf(arith.addf(my, ryf), c_inv_ts))),
                    )
                    img_i = (
                        memref_d.load(imgr, [i_idx])
                        if packed
                        else arith.divui(i_i32, arith.constant(i32, n_gauss_per_img))
                    )
                    in_box = arith.andi(
                        arith.andi(
                            arith.cmpi(arith.CmpIPredicate.sgt, tx1, tx0),
                            arith.cmpi(arith.CmpIPredicate.sgt, ty1, ty0),
                        ),
                        arith.andi(
                            arith.cmpi(arith.CmpIPredicate.sge, img_i, c0_i32),
                            arith.cmpi(arith.CmpIPredicate.slt, img_i, c_nimg),
                        ),
                    )
                    if_box = scf.IfOp(in_box)
                    with ir.InsertionPoint(if_box.then_block):
                        base_t = arith.muli(img_i, c_tpi)
                        pos0 = memref_d.load(offr, [ord_idx])
                        y_for = scf.ForOp(ty0, ty1, c1_i32, [pos0])
                        with ir.InsertionPoint(y_for.body):
                            ty = y_for.induction_variable
                            pos_y = y_for.inner_iter_args[0]
                            row_t = arith.addi(base_t, arith.muli(ty, c_tw))
                            x_for = scf.ForOp(tx0, tx1, c1_i32, [pos_y])
                            with ir.InsertionPoint(x_for.body):
                                tx = x_for.induction_variable
                                pos_x = x_for.inner_iter_args[0]
                                t_pos = arith.index_cast(idx_ty, arith.addi(row_t, tx))
                                at_idx = memref_d.load(t2ar, [t_pos])
                                if_at = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.sge, at_idx, c0_i32),
                                    [i32],
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_at.then_block):
                                    can_w = arith.andi(
                                        arith.cmpi(arith.CmpIPredicate.sge, pos_x, c0_i32),
                                        arith.cmpi(arith.CmpIPredicate.slt, pos_x, c_alloc),
                                    )
                                    if_cw = scf.IfOp(can_w)
                                    with ir.InsertionPoint(if_cw.then_block):
                                        p_idx = arith.index_cast(idx_ty, pos_x)
                                        memref_d.store(at_idx, okr, [p_idx])
                                        memref_d.store(i_i32, ofr, [p_idx])
                                        scf.yield_([])
                                    scf.yield_([arith.addi(pos_x, c1_i32)])
                                with ir.InsertionPoint(if_at.else_block):
                                    scf.yield_([pos_x])
                                scf.yield_([if_at.results[0]])
                            scf.yield_([x_for.results[0]])
                        scf.yield_([])
                    scf.yield_([])
                scf.yield_([])

        _run_emit(m2d_ref, rad_ref, img_ref, t2a_ref, ord_ref, off_ref, ok_ref, of_ref)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((alloc,), jnp.uint32),
            jax.ShapeDtypeStruct((alloc,), jnp.int32),
        ),
        grid=(pl.cdiv(m_count, block),),
        num_threads=2,
        compiler_params=_NO_REDUCE,
        pdl_wait=True,
        pdl_launch=True,
    )(m2d_1d, rad_1d, img_1d, tile_to_at, order, offsets_ord)


def isect_tiles_sparse_pallas(
    means2d: Array,
    radii: Array,
    depths: Array,
    tile_mask: Array,
    active_tiles: Array,
    n_images: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    image_ids: Array | None = None,
    *,
    max_isects: int | None = None,
) -> tuple[Array, Array]:
    """Pallas Mosaic GPU active-tile-only intersection -> ``(tile_offsets [AT+1], flatten_ids)``."""
    del tile_mask
    packed = image_ids is not None
    at = int(active_tiles.shape[0])
    m2d = jnp.asarray(means2d, dtype=jnp.float32).reshape(-1, 2)
    rad = jnp.asarray(radii, dtype=jnp.int32).reshape(-1, 2)
    dep = jnp.asarray(depths, dtype=jnp.float32).reshape(-1)
    M = int(dep.shape[0])
    total_tiles = int(n_images) * int(tile_height) * int(tile_width)
    if at == 0 or M == 0 or total_tiles == 0:
        return jnp.zeros((at + 1,), dtype=jnp.int32), jnp.zeros((0,), dtype=jnp.int32)

    n_gauss_per_img = 1 if packed else max(int(depths.shape[-1]), 1)
    img_arg = (
        jnp.asarray(image_ids, dtype=jnp.int32).reshape(-1)
        if packed
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    at_i32 = jnp.asarray(active_tiles, dtype=jnp.int32).reshape(-1)
    valid_at = (at_i32 >= 0) & (at_i32 < total_tiles)
    safe_at = jnp.where(valid_at, at_i32, total_tiles)
    tile_to_at = (
        jnp.full((total_tiles + 1,), -1, dtype=jnp.int32)
        .at[safe_at]
        .set(jnp.where(valid_at, jnp.arange(at, dtype=jnp.int32), -1))[:total_tiles]
    )

    counts = _isect_sparse_count_pallas(
        m2d.reshape(-1),
        rad.reshape(-1),
        img_arg,
        tile_to_at,
        m_count=M,
        n_gauss_per_img=n_gauss_per_img,
        n_images=int(n_images),
        tile_size=int(tile_size),
        tile_width=int(tile_width),
        tile_height=int(tile_height),
        packed=packed,
    )

    _, order = jax.lax.sort((dep, jnp.arange(M, dtype=jnp.int32)), num_keys=1, is_stable=True)
    if M >= 16384:
        counts_ord, end_offsets_ord, pair_count = _gather_scan_counts_pallas(
            counts, order, jnp.int32(M), M
        )
        offsets_ord = end_offsets_ord - counts_ord
    else:
        counts_ord = counts[order]
        cum_ord = jnp.cumsum(counts_ord, dtype=jnp.int32)
        offsets_ord = cum_ord - counts_ord
        pair_count = cum_ord[-1]

    is_traced = isinstance(pair_count, jax.core.Tracer)
    slice_exact: int | None = None
    if max_isects is not None:
        alloc = int(max_isects)
        if alloc <= 0:
            return jnp.zeros((at + 1,), dtype=jnp.int32), jnp.zeros((0,), dtype=jnp.int32)
    elif is_traced:
        alloc = min(M * at, 4_000_000)
    else:
        total = int(pair_count)
        if total == 0:
            return jnp.zeros((at + 1,), dtype=jnp.int32), jnp.zeros((0,), dtype=jnp.int32)
        alloc = _bucket_pairs(total)
        slice_exact = total

    clamped_pair_count = jnp.minimum(pair_count, jnp.int32(alloc))
    tkeys, fids = _isect_sparse_emit_pallas(
        m2d.reshape(-1),
        rad.reshape(-1),
        img_arg,
        tile_to_at,
        order,
        offsets_ord,
        m_count=M,
        n_gauss_per_img=n_gauss_per_img,
        n_images=int(n_images),
        tile_size=int(tile_size),
        tile_width=int(tile_width),
        tile_height=int(tile_height),
        alloc=alloc,
        packed=packed,
    )

    is_padded = (
        is_traced or (max_isects is not None) or (slice_exact is not None and alloc > slice_exact)
    )
    if alloc >= 16384 and at <= (1 << 24):
        s_tkeys, s_fids = _radix_sort_pairs_pallas(tkeys, fids, clamped_pair_count, alloc, at)
        if slice_exact is None and is_padded:
            s_tkeys, s_fids = _fill_tail_pallas(s_tkeys, s_fids, clamped_pair_count, alloc)
    else:
        if is_padded:
            tkeys, fids = _fill_tail_pallas(tkeys, fids, clamped_pair_count, alloc)
        s_tkeys, s_fids = jax.lax.sort((tkeys, fids), num_keys=1, is_stable=True)

    if slice_exact is not None:
        s_tkeys = s_tkeys[:slice_exact]
        s_fids = s_fids[:slice_exact]

    sparse_offsets = (
        isect_offset_encode_pallas(s_tkeys, 1, at + 1, 1, pair_count=clamped_pair_count)
        .reshape(at + 1)
        .astype(jnp.int32)
    )
    return sparse_offsets, s_fids


# ---------------------------------------------------------------------------
# 2. Sparse 3DGS differentiable rasterizer (CTA-per-active-tile, SMEM-batched)
# ---------------------------------------------------------------------------


def _sparse_rast_fwd_pallas(
    m2d_1d: Array,
    con_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    active_tiles: Array,
    tile_offsets: Array,
    fids_1d: Array,
    tpm_u32: Array,
    tpc_1d: Array,
    pmap_1d: Array,
    *,
    n_pix: int,
    n_at: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    bg_shared: bool,
    mask_shared: bool,
    save_bwd: bool,
    n_words_u32: int,
) -> tuple[Array, Array, Array, Array]:
    batch_sz = 256
    cache_col = cdim <= 16
    tiles_per_img = tile_width * tile_height
    n_rgb = max(n_pix * cdim, 1)
    n_alp = max(n_pix, 1)
    n_bwd = n_alp if save_bwd else 1
    zero_rgb, zero_alp = mgpu_zero_buffers((n_rgb, n_alp))

    def kernel(
        m2d_ref,
        con_ref,
        col_ref,
        opa_ref,
        bg_ref,
        msk_ref,
        at_ref,
        off_ref,
        fid_ref,
        tpm_ref,
        tpc_ref,
        pmap_ref,
        _z_rgb_in,
        _z_alp_in,
        out_rgb_ref,
        out_alp_ref,
        out_ft_ref,
        out_ll_ref,
        s_wcnt_ref,
        s_pits_ref,
        s_gid_ref,
        s_attr_ref,
        s_col_ref,
    ):
        del _z_rgb_in, _z_alp_in

        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 12,
                _REF_RW,
                _REF_RW,
                _REF_WO,
                _REF_WO,
                *(_REF_RW,) * 5,
            ),
            return_type=(),
        )
        def _run_fwd(
            ctx,
            m2r,
            conr,
            colr,
            opar,
            bgr,
            mskr,
            atr,
            offr,
            fidr,
            tpmr,
            tpcr,
            pmapr,
            orgb,
            oalp,
            oft,
            oll,
            s_wcnt,
            s_pits,
            s_gid,
            s_attr,
            s_col,
        ):
            del ctx
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()

            tid_idx = gpu_d.thread_id(gpu_d.Dimension.x)
            at_idx = gpu_d.block_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid_idx)
            at_idx_i32 = arith.index_cast(i32, at_idx)
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_idx = arith.index_cast(idx_ty, warp_i32)

            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            c_bsz = arith.constant(i32, batch_sz)
            c_ts = arith.constant(i32, tile_size)
            c_tw = arith.constant(i32, tile_width)
            c_tpi = arith.constant(i32, tiles_per_img)
            c_nis = arith.constant(i32, n_isects)
            c_cdim_idx = arith.constant(idx_ty, cdim)
            c_cdim_i32 = arith.constant(i32, cdim)

            c0_f = arith.constant(f32, 0.0)
            c05_f = arith.constant(f32, 0.5)
            c1_f = arith.constant(f32, 1.0)
            c_nlog2e = arith.constant(f32, float(_NEG_LOG2E))
            c_max_a = arith.constant(f32, float(MAX_ALPHA))
            c_a_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_t_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))

            tile_id = memref_d.load(atr, [at_idx])
            if_tid = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, tile_id, c0_i32))
            with ir.InsertionPoint(if_tid.then_block):
                if_gt0 = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.sgt, at_idx_i32, c0_i32), [i32], has_else=True
                )
                with ir.InsertionPoint(if_gt0.then_block):
                    scf.yield_(
                        [
                            memref_d.load(
                                tpcr, [arith.index_cast(idx_ty, arith.subi(at_idx_i32, c1_i32))]
                            )
                        ]
                    )
                with ir.InsertionPoint(if_gt0.else_block):
                    scf.yield_([c0_i32])
                prev_c = if_gt0.results[0]
                cur_c = memref_d.load(tpcr, [at_idx])
                n_pix_t = arith.subi(cur_c, prev_c)

                if_npix = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sgt, n_pix_t, c0_i32))
                with ir.InsertionPoint(if_npix.then_block):
                    _mlir_decode_active_tile_pits(
                        tpmr,
                        at_idx_i32,
                        tid_i32,
                        tid_idx,
                        warp_i32,
                        warp_idx,
                        lane_i32,
                        s_wcnt,
                        s_pits,
                        tile_size=tile_size,
                        n_words_u32=n_words_u32,
                    )

                    img_id = arith.divui(tile_id, c_tpi)
                    rem = arith.subi(tile_id, arith.muli(img_id, c_tpi))
                    ty = arith.divui(rem, c_tw)
                    tx = arith.subi(rem, arith.muli(ty, c_tw))

                    if has_mask:
                        m_idx = arith.index_cast(idx_ty, rem if mask_shared else tile_id)
                        m_raw = memref_d.load(mskr, [m_idx])
                        enabled = arith.cmpi(
                            arith.CmpIPredicate.ne, m_raw, arith.constant(m_raw.type, 0)
                        )
                    else:
                        enabled = c1_i1
                    bg_img = c0_i32 if bg_shared else img_id

                    start_raw = memref_d.load(offr, [at_idx])
                    start = arith.minsi(arith.maxsi(start_raw, c0_i32), c_nis)
                    end_raw = memref_d.load(
                        offr, [arith.index_cast(idx_ty, arith.addi(at_idx_i32, c1_i32))]
                    )
                    end_clamped = arith.minsi(arith.maxsi(end_raw, start), c_nis)
                    end = arith.select(enabled, end_clamped, start)

                    active_pix = arith.cmpi(arith.CmpIPredicate.slt, tid_i32, n_pix_t)
                    if_ap = scf.IfOp(active_pix, [f32, f32, i32], has_else=True)
                    with ir.InsertionPoint(if_ap.then_block):
                        pit = memref_d.load(s_pits, [tid_idx])
                        ly = arith.divui(pit, c_ts)
                        lx = arith.subi(pit, arith.muli(ly, c_ts))
                        py = arith.addi(arith.muli(ty, c_ts), ly)
                        px = arith.addi(arith.muli(tx, c_ts), lx)
                        op_v = memref_d.load(
                            pmapr, [arith.index_cast(idx_ty, arith.addi(prev_c, tid_i32))]
                        )
                        scf.yield_(
                            [
                                arith.addf(arith.sitofp(f32, px), c05_f),
                                arith.addf(arith.sitofp(f32, py), c05_f),
                                op_v,
                            ]
                        )
                    with ir.InsertionPoint(if_ap.else_block):
                        scf.yield_([c0_f, c0_f, c0_i32])
                    px_f, py_f, orig_p = if_ap.results[0], if_ap.results[1], if_ap.results[2]

                    if n_isects > 0:
                        init_any = _ptx_bar_red_or_cta(active_pix)
                        st_tys = [i1, f32, i32, *([f32] * cdim)]
                        outer_tys = [i32, i1, *st_tys]
                        outer_init = [
                            start,
                            init_any,
                            active_pix,
                            c1_f,
                            cm1_i32,
                            *([c0_f] * cdim),
                        ]
                        w_out = scf.WhileOp(outer_tys, outer_init)
                        ob = w_out.before.blocks.append(*outer_tys)
                        oa = w_out.after.blocks.append(*outer_tys)
                        with ir.InsertionPoint(ob):
                            scf.ConditionOp(
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.slt, ob.arguments[0], end),
                                    ob.arguments[1],
                                ),
                                list(ob.arguments),
                            )
                        with ir.InsertionPoint(oa):
                            b_start = oa.arguments[0]
                            alive_in = oa.arguments[2]
                            t_in = oa.arguments[3]
                            ll_in = oa.arguments[4]
                            acc_in = list(oa.arguments[5 : 5 + cdim])
                            b_len = arith.minsi(c_bsz, arith.subi(end, b_start))

                            if_ld = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, b_len))
                            with ir.InsertionPoint(if_ld.then_block):
                                g_pos = arith.index_cast(idx_ty, arith.addi(b_start, tid_i32))
                                g = memref_d.load(fidr, [g_pos])
                                memref_d.store(g, s_gid, [tid_idx])
                                if_g = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g, c0_i32))
                                with ir.InsertionPoint(if_g.then_block):
                                    gi = arith.index_cast(idx_ty, g)
                                    i64_ty = ir.IntegerType.get_signless(64)
                                    g2_i64 = arith.shli(
                                        arith.extsi(i64_ty, g), arith.constant(i64_ty, 1)
                                    )
                                    g3 = arith.muli(gi, arith.constant(idx_ty, 3))
                                    m2x, m2y = _ptx_ld_global_v2_f32(m2r, g2_i64)
                                    memref_d.store(m2x, s_attr, [tid_idx])
                                    memref_d.store(
                                        m2y,
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(conr, [g3]),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 2 * batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(
                                            conr, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                        ),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 3 * batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(
                                            conr, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                        ),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 4 * batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(opar, [gi]),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 5 * batch_sz), tid_idx)],
                                    )
                                    if cache_col:
                                        gb = gi if cdim == 1 else arith.muli(gi, c_cdim_idx)
                                        sb = (
                                            tid_idx
                                            if cdim == 1
                                            else arith.muli(tid_idx, c_cdim_idx)
                                        )
                                        for c in range(cdim):
                                            c_off = arith.constant(idx_ty, c)
                                            cv = memref_d.load(
                                                colr, [gb if c == 0 else arith.addi(gb, c_off)]
                                            )
                                            memref_d.store(
                                                cv, s_col, [sb if c == 0 else arith.addi(sb, c_off)]
                                            )
                                    scf.yield_([])
                                scf.yield_([])
                            gpu_d.barrier()

                            if_al = scf.IfOp(alive_in, st_tys, has_else=True)
                            with ir.InsertionPoint(if_al.then_block):
                                in_tys = [i32, *st_tys]
                                w_in = scf.WhileOp(in_tys, [c0_i32, c1_i1, t_in, ll_in, *acc_in])
                                ib = w_in.before.blocks.append(*in_tys)
                                ia = w_in.after.blocks.append(*in_tys)
                                with ir.InsertionPoint(ib):
                                    scf.ConditionOp(
                                        arith.andi(
                                            arith.cmpi(
                                                arith.CmpIPredicate.slt, ib.arguments[0], b_len
                                            ),
                                            ib.arguments[1],
                                        ),
                                        list(ib.arguments),
                                    )
                                with ir.InsertionPoint(ia):
                                    k_i32 = ia.arguments[0]
                                    cur_t = ia.arguments[2]
                                    cur_ll = ia.arguments[3]
                                    cur_acc = list(ia.arguments[4 : 4 + cdim])
                                    k_idx = arith.index_cast(idx_ty, k_i32)
                                    gk = memref_d.load(s_gid, [k_idx])
                                    if_gk = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.sge, gk, c0_i32),
                                        st_tys,
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_gk.then_block):
                                        mx_k = memref_d.load(s_attr, [k_idx])
                                        my_k = memref_d.load(
                                            s_attr,
                                            [arith.addi(arith.constant(idx_ty, batch_sz), k_idx)],
                                        )
                                        c0_k = memref_d.load(
                                            s_attr,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 2 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        c1_k = memref_d.load(
                                            s_attr,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 3 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        c2_k = memref_d.load(
                                            s_attr,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 4 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        dx = arith.subf(mx_k, px_f)
                                        dy = arith.subf(my_k, py_f)
                                        sigma = math_d.fma(
                                            c05_f,
                                            math_d.fma(
                                                c0_k,
                                                arith.mulf(dx, dx),
                                                arith.mulf(c2_k, arith.mulf(dy, dy)),
                                            ),
                                            arith.mulf(c1_k, arith.mulf(dx, dy)),
                                        )
                                        if_sig = scf.IfOp(
                                            arith.cmpf(arith.CmpFPredicate.OGE, sigma, c0_f),
                                            st_tys,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_sig.then_block):
                                            op_k = memref_d.load(
                                                s_attr,
                                                [
                                                    arith.addi(
                                                        arith.constant(idx_ty, 5 * batch_sz), k_idx
                                                    )
                                                ],
                                            )
                                            raw_a = arith.mulf(
                                                op_k, _ptx_ex2_approx(arith.mulf(c_nlog2e, sigma))
                                            )
                                            alpha = arith.select(
                                                arith.cmpf(arith.CmpFPredicate.OLT, raw_a, c_max_a),
                                                raw_a,
                                                c_max_a,
                                            )
                                            if_a = scf.IfOp(
                                                arith.cmpf(arith.CmpFPredicate.OGE, alpha, c_a_thr),
                                                st_tys,
                                                has_else=True,
                                            )
                                            with ir.InsertionPoint(if_a.then_block):
                                                next_t = arith.mulf(cur_t, arith.subf(c1_f, alpha))
                                                if_keep = scf.IfOp(
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.OGT, next_t, c_t_thr
                                                    ),
                                                    st_tys,
                                                    has_else=True,
                                                )
                                                with ir.InsertionPoint(if_keep.then_block):
                                                    fac = arith.mulf(alpha, cur_t)
                                                    if cache_col:
                                                        cb = (
                                                            k_idx
                                                            if cdim == 1
                                                            else arith.muli(k_idx, c_cdim_idx)
                                                        )
                                                        new_acc = [
                                                            math_d.fma(
                                                                fac,
                                                                memref_d.load(
                                                                    s_col,
                                                                    [
                                                                        cb
                                                                        if c == 0
                                                                        else arith.addi(
                                                                            cb,
                                                                            arith.constant(
                                                                                idx_ty, c
                                                                            ),
                                                                        )
                                                                    ],
                                                                ),
                                                                cur_acc[c],
                                                            )
                                                            for c in range(cdim)
                                                        ]
                                                    else:
                                                        gi_k = arith.index_cast(idx_ty, gk)
                                                        gb = (
                                                            gi_k
                                                            if cdim == 1
                                                            else arith.muli(gi_k, c_cdim_idx)
                                                        )
                                                        new_acc = [
                                                            math_d.fma(
                                                                fac,
                                                                memref_d.load(
                                                                    colr,
                                                                    [
                                                                        gb
                                                                        if c == 0
                                                                        else arith.addi(
                                                                            gb,
                                                                            arith.constant(
                                                                                idx_ty, c
                                                                            ),
                                                                        )
                                                                    ],
                                                                ),
                                                                cur_acc[c],
                                                            )
                                                            for c in range(cdim)
                                                        ]
                                                    step_now = arith.addi(
                                                        arith.subi(b_start, start), k_i32
                                                    )
                                                    scf.yield_([c1_i1, next_t, step_now, *new_acc])
                                                with ir.InsertionPoint(if_keep.else_block):
                                                    scf.yield_([c0_i1, cur_t, cur_ll, *cur_acc])
                                                scf.yield_(list(if_keep.results))
                                            with ir.InsertionPoint(if_a.else_block):
                                                scf.yield_([c1_i1, cur_t, cur_ll, *cur_acc])
                                            scf.yield_(list(if_a.results))
                                        with ir.InsertionPoint(if_sig.else_block):
                                            scf.yield_([c1_i1, cur_t, cur_ll, *cur_acc])
                                        scf.yield_(list(if_sig.results))
                                    with ir.InsertionPoint(if_gk.else_block):
                                        scf.yield_([c0_i1, cur_t, cur_ll, *cur_acc])
                                    scf.yield_([arith.addi(k_i32, c1_i32), *list(if_gk.results)])
                                scf.yield_(list(w_in.results[1:]))
                            with ir.InsertionPoint(if_al.else_block):
                                scf.yield_([c0_i1, t_in, ll_in, *acc_in])

                            res_st = list(if_al.results)
                            next_any = _ptx_bar_red_or_cta(res_st[0])
                            scf.yield_([arith.addi(b_start, c_bsz), next_any, *res_st])

                        t_out = w_out.results[3]
                        ll_out = w_out.results[4]
                        acc_out = list(w_out.results[5 : 5 + cdim])
                    else:
                        t_out = c1_f
                        ll_out = cm1_i32
                        acc_out = [c0_f] * cdim

                    if_wr = scf.IfOp(active_pix)
                    with ir.InsertionPoint(if_wr.then_block):
                        op_idx = arith.index_cast(idx_ty, orig_p)
                        p_base = op_idx if cdim == 1 else arith.muli(op_idx, c_cdim_idx)
                        if has_bg:
                            bg_base = arith.index_cast(
                                idx_ty, bg_img if cdim == 1 else arith.muli(bg_img, c_cdim_i32)
                            )
                            for c in range(cdim):
                                c_off = arith.constant(idx_ty, c)
                                bg_c = memref_d.load(
                                    bgr, [bg_base if c == 0 else arith.addi(bg_base, c_off)]
                                )
                                v_c = math_d.fma(t_out, bg_c, acc_out[c])
                                memref_d.store(
                                    v_c, orgb, [p_base if c == 0 else arith.addi(p_base, c_off)]
                                )
                        else:
                            for c in range(cdim):
                                c_off = arith.constant(idx_ty, c)
                                memref_d.store(
                                    acc_out[c],
                                    orgb,
                                    [p_base if c == 0 else arith.addi(p_base, c_off)],
                                )
                        memref_d.store(arith.subf(c1_f, t_out), oalp, [op_idx])
                        if save_bwd:
                            memref_d.store(t_out, oft, [op_idx])
                            memref_d.store(ll_out, oll, [op_idx])
                        scf.yield_([])
                    scf.yield_([])
                scf.yield_([])

        _run_fwd(
            m2d_ref,
            con_ref,
            col_ref,
            opa_ref,
            bg_ref,
            msk_ref,
            at_ref,
            off_ref,
            fid_ref,
            tpm_ref,
            tpc_ref,
            pmap_ref,
            out_rgb_ref,
            out_alp_ref,
            out_ft_ref,
            out_ll_ref,
            s_wcnt_ref,
            s_pits_ref,
            s_gid_ref,
            s_attr_ref,
            s_col_ref,
        )

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_rgb,), jnp.float32),
            jax.ShapeDtypeStruct((n_alp,), jnp.float32),
            jax.ShapeDtypeStruct((n_bwd,), jnp.float32),
            jax.ShapeDtypeStruct((n_bwd,), jnp.int32),
        ),
        grid=(n_at,),
        input_output_aliases={12: 0, 13: 1},
        uninit_outputs=True,
        scratch_types=(
            plgpu.SMEM((8,), jnp.int32),
            plgpu.SMEM((256,), jnp.int32),
            plgpu.SMEM((batch_sz,), jnp.int32),
            plgpu.SMEM((6 * batch_sz,), jnp.float32),
            plgpu.SMEM((batch_sz * cdim if cache_col else 1,), jnp.float32),
        ),
        num_threads=2,
        compiler_params=_NO_REDUCE,
        pdl_wait=True,
        pdl_launch=True,
    )(
        m2d_1d,
        con_1d,
        col_1d,
        opa_1d,
        bg_1d,
        msk_1d,
        active_tiles,
        tile_offsets,
        fids_1d,
        tpm_u32,
        tpc_1d,
        pmap_1d,
        zero_rgb,
        zero_alp,
    )


def _sparse_rast_bwd_pallas(
    m2d_1d: Array,
    con_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    active_tiles: Array,
    tile_offsets: Array,
    fids_1d: Array,
    tpm_u32: Array,
    tpc_1d: Array,
    pmap_1d: Array,
    final_t_1d: Array,
    last_local_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    *,
    m_count: int,
    bg_elems: int,
    n_at: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    bg_shared: bool,
    mask_shared: bool,
    n_words_u32: int,
) -> tuple[Array, Array, Array, Array, Array]:
    n_m2 = max(m_count * 2, 1)
    n_con = max(m_count * 3, 1)
    n_col = max(m_count * cdim, 1)
    n_op = max(m_count, 1)
    n_bg = max(bg_elems, 1)
    zero_bufs = mgpu_zero_buffers((n_m2, n_con, n_col, n_op, n_bg))
    if n_at == 0 or (n_isects == 0 and not has_bg):
        return zero_bufs

    batch_sz = 256
    cache_col = cdim <= 16
    tiles_per_img = tile_width * tile_height

    def kernel(*k_args):
        ro_refs = k_args[:16]
        out_refs = k_args[21:26]
        scratch_refs = k_args[26:]

        @plgpu.inline_mgpu(
            arg_types=(*(_REF_RO,) * 16, *(_REF_RW,) * 5, *(_REF_RW,) * 6),
            return_type=(),
        )
        def _run_bwd(ctx, *ir_args):
            del ctx
            (
                m2r,
                conr,
                colr,
                opar,
                bgr,
                mskr,
                atr,
                offr,
                fidr,
                tpmr,
                tpcr,
                pmapr,
                ftr,
                llr,
                vrgbr,
                valpr,
            ) = ir_args[:16]
            g_m2r, g_conr, g_colr, g_opar, g_bgr = ir_args[16:21]
            s_wcnt, s_pits, s_wmax, s_gid, s_attr, s_col = ir_args[21:27]

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()

            tid_idx = gpu_d.thread_id(gpu_d.Dimension.x)
            at_idx = gpu_d.block_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid_idx)
            at_idx_i32 = arith.index_cast(i32, at_idx)
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_idx = arith.index_cast(idx_ty, warp_i32)

            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c2_i32 = arith.constant(i32, 2)
            c3_i32 = arith.constant(i32, 3)
            cm1_i32 = arith.constant(i32, -1)
            c_bsz = arith.constant(i32, batch_sz)
            c_ts = arith.constant(i32, tile_size)
            c_tw = arith.constant(i32, tile_width)
            c_tpi = arith.constant(i32, tiles_per_img)
            c_nis = arith.constant(i32, n_isects)
            c_cdim_idx = arith.constant(idx_ty, cdim)
            c_cdim_i32 = arith.constant(i32, cdim)
            is_l0 = arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c0_i32)

            c0_f = arith.constant(f32, 0.0)
            c05_f = arith.constant(f32, 0.5)
            c1_f = arith.constant(f32, 1.0)
            c_nlog2e = arith.constant(f32, float(_NEG_LOG2E))
            c_max_a = arith.constant(f32, float(MAX_ALPHA))
            c_min_oma = arith.constant(f32, float(MIN_ONE_MINUS_ALPHA))
            c_a_thr = arith.constant(f32, float(ALPHA_THRESHOLD))

            tile_id = memref_d.load(atr, [at_idx])
            if_tid = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, tile_id, c0_i32))
            with ir.InsertionPoint(if_tid.then_block):
                if_gt0 = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.sgt, at_idx_i32, c0_i32), [i32], has_else=True
                )
                with ir.InsertionPoint(if_gt0.then_block):
                    scf.yield_(
                        [
                            memref_d.load(
                                tpcr, [arith.index_cast(idx_ty, arith.subi(at_idx_i32, c1_i32))]
                            )
                        ]
                    )
                with ir.InsertionPoint(if_gt0.else_block):
                    scf.yield_([c0_i32])
                prev_c = if_gt0.results[0]
                cur_c = memref_d.load(tpcr, [at_idx])
                n_pix_t = arith.subi(cur_c, prev_c)

                if_npix = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sgt, n_pix_t, c0_i32))
                with ir.InsertionPoint(if_npix.then_block):
                    _mlir_decode_active_tile_pits(
                        tpmr,
                        at_idx_i32,
                        tid_i32,
                        tid_idx,
                        warp_i32,
                        warp_idx,
                        lane_i32,
                        s_wcnt,
                        s_pits,
                        tile_size=tile_size,
                        n_words_u32=n_words_u32,
                    )

                    img_id = arith.divui(tile_id, c_tpi)
                    rem = arith.subi(tile_id, arith.muli(img_id, c_tpi))
                    ty = arith.divui(rem, c_tw)
                    tx = arith.subi(rem, arith.muli(ty, c_tw))

                    if has_mask:
                        m_idx = arith.index_cast(idx_ty, rem if mask_shared else tile_id)
                        m_raw = memref_d.load(mskr, [m_idx])
                        enabled = arith.cmpi(
                            arith.CmpIPredicate.ne, m_raw, arith.constant(m_raw.type, 0)
                        )
                    else:
                        enabled = c1_i1
                    bg_img = c0_i32 if bg_shared else img_id
                    start = arith.minsi(arith.maxsi(memref_d.load(offr, [at_idx]), c0_i32), c_nis)
                    active_pix = arith.cmpi(arith.CmpIPredicate.slt, tid_i32, n_pix_t)

                    # Load per-pixel geometry, final_t, last_local, v_alpha, v_rgb, and bg_dot.
                    load_tys = [f32, f32, f32, f32, f32, i32, *([f32] * cdim)]
                    bg_base_i32 = bg_img if cdim == 1 else arith.muli(bg_img, c_cdim_i32)
                    bg_base_idx = arith.index_cast(idx_ty, bg_base_i32)
                    if_ap = scf.IfOp(active_pix, load_tys, has_else=True)
                    with ir.InsertionPoint(if_ap.then_block):
                        pit = memref_d.load(s_pits, [tid_idx])
                        ly = arith.divui(pit, c_ts)
                        lx = arith.subi(pit, arith.muli(ly, c_ts))
                        py = arith.addi(arith.muli(ty, c_ts), ly)
                        px = arith.addi(arith.muli(tx, c_ts), lx)
                        orig_p = memref_d.load(
                            pmapr, [arith.index_cast(idx_ty, arith.addi(prev_c, tid_i32))]
                        )
                        op_idx = arith.index_cast(idx_ty, orig_p)
                        tf_v = memref_d.load(ftr, [op_idx])
                        va_v = memref_d.load(valpr, [op_idx])
                        ll_raw = memref_d.load(llr, [op_idx])
                        ll_v = arith.select(enabled, ll_raw, cm1_i32)
                        p_base = op_idx if cdim == 1 else arith.muli(op_idx, c_cdim_idx)
                        vr_vals = []
                        bg_d = c0_f
                        for c in range(cdim):
                            c_off = arith.constant(idx_ty, c)
                            gc = memref_d.load(
                                vrgbr, [p_base if c == 0 else arith.addi(p_base, c_off)]
                            )
                            vr_vals.append(gc)
                            if has_bg:
                                bg_c = memref_d.load(
                                    bgr, [bg_base_idx if c == 0 else arith.addi(bg_base_idx, c_off)]
                                )
                                bg_d = math_d.fma(bg_c, gc, bg_d)
                        scf.yield_(
                            [
                                arith.addf(arith.sitofp(f32, px), c05_f),
                                arith.addf(arith.sitofp(f32, py), c05_f),
                                tf_v,
                                va_v,
                                bg_d,
                                ll_v,
                                *vr_vals,
                            ]
                        )
                    with ir.InsertionPoint(if_ap.else_block):
                        scf.yield_([c0_f, c0_f, c1_f, c0_f, c0_f, cm1_i32, *([c0_f] * cdim)])

                    px_f = if_ap.results[0]
                    py_f = if_ap.results[1]
                    t_final = if_ap.results[2]
                    v_a = if_ap.results[3]
                    bg_dot = if_ap.results[4]
                    my_last = if_ap.results[5]
                    vr = list(if_ap.results[6 : 6 + cdim])
                    va_minus_bg = arith.subf(v_a, bg_dot) if has_bg else v_a
                    tf_vabg = arith.mulf(t_final, va_minus_bg)

                    if has_bg:
                        for c in range(cdim):
                            contrib = arith.select(active_pix, arith.mulf(t_final, vr[c]), c0_f)
                            bg_g = _mlir_warp_sum_f32(contrib)
                            if_bg = scf.IfOp(
                                arith.andi(is_l0, arith.cmpf(arith.CmpFPredicate.ONE, bg_g, c0_f))
                            )
                            with ir.InsertionPoint(if_bg.then_block):
                                out_bg = (
                                    bg_base_i32
                                    if c == 0
                                    else arith.addi(bg_base_i32, arith.constant(i32, c))
                                )
                                _emit_atomic_add_elem(g_bgr, out_bg, bg_g, is_f32=True)
                                scf.yield_([])

                    if n_isects > 0:
                        w_max = _mlir_warp_max_i32(my_last)
                        if_wm = scf.IfOp(is_l0)
                        with ir.InsertionPoint(if_wm.then_block):
                            memref_d.store(w_max, s_wmax, [warp_idx])
                            scf.yield_([])
                        gpu_d.barrier()

                        b_max = memref_d.load(s_wmax, [arith.constant(idx_ty, 0)])
                        for w_i in range(1, 8):
                            wm_i = memref_d.load(s_wmax, [arith.constant(idx_ty, w_i)])
                            b_max = arith.select(
                                arith.cmpi(arith.CmpIPredicate.sgt, b_max, wm_i), b_max, wm_i
                            )

                        chunk_end0 = arith.addi(b_max, c1_i32)
                        bwd_tys = [i32, f32, *([f32] * cdim)]
                        w_ch = scf.WhileOp(bwd_tys, [chunk_end0, t_final, *([c0_f] * cdim)])
                        cb = w_ch.before.blocks.append(*bwd_tys)
                        ca = w_ch.after.blocks.append(*bwd_tys)
                        with ir.InsertionPoint(cb):
                            scf.ConditionOp(
                                arith.cmpi(arith.CmpIPredicate.sgt, cb.arguments[0], c0_i32),
                                list(cb.arguments),
                            )
                        with ir.InsertionPoint(ca):
                            ch_end = ca.arguments[0]
                            t_ch = ca.arguments[1]
                            buf_ch = list(ca.arguments[2 : 2 + cdim])
                            ch_start = arith.maxsi(c0_i32, arith.subi(ch_end, c_bsz))
                            ch_len = arith.subi(ch_end, ch_start)

                            if_ld = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, ch_len))
                            with ir.InsertionPoint(if_ld.then_block):
                                g_pos_i32 = arith.addi(arith.addi(start, ch_start), tid_i32)
                                if_gp = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.slt, g_pos_i32, c_nis),
                                    [i32],
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_gp.then_block):
                                    scf.yield_(
                                        [memref_d.load(fidr, [arith.index_cast(idx_ty, g_pos_i32)])]
                                    )
                                with ir.InsertionPoint(if_gp.else_block):
                                    scf.yield_([cm1_i32])
                                g = if_gp.results[0]
                                memref_d.store(g, s_gid, [tid_idx])
                                if_g = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g, c0_i32))
                                with ir.InsertionPoint(if_g.then_block):
                                    gi = arith.index_cast(idx_ty, g)
                                    i64_ty = ir.IntegerType.get_signless(64)
                                    g2_i64 = arith.shli(
                                        arith.extsi(i64_ty, g), arith.constant(i64_ty, 1)
                                    )
                                    g3 = arith.muli(gi, arith.constant(idx_ty, 3))
                                    m2x, m2y = _ptx_ld_global_v2_f32(m2r, g2_i64)
                                    memref_d.store(m2x, s_attr, [tid_idx])
                                    memref_d.store(
                                        m2y,
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(conr, [g3]),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 2 * batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(
                                            conr, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                        ),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 3 * batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(
                                            conr, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                        ),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 4 * batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(opar, [gi]),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 5 * batch_sz), tid_idx)],
                                    )
                                    if cache_col:
                                        gb = gi if cdim == 1 else arith.muli(gi, c_cdim_idx)
                                        sb = (
                                            tid_idx
                                            if cdim == 1
                                            else arith.muli(tid_idx, c_cdim_idx)
                                        )
                                        for c in range(cdim):
                                            c_off = arith.constant(idx_ty, c)
                                            cv = memref_d.load(
                                                colr, [gb if c == 0 else arith.addi(gb, c_off)]
                                            )
                                            memref_d.store(
                                                cv, s_col, [sb if c == 0 else arith.addi(sb, c_off)]
                                            )
                                    scf.yield_([])
                                scf.yield_([])
                            gpu_d.barrier()

                            # Warp-uniform guard: skip entire chunk for warps above w_max.
                            st_tys = [f32, *([f32] * cdim)]
                            if_wa = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.sle, ch_start, w_max),
                                st_tys,
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_wa.then_block):
                                k0 = arith.minsi(
                                    arith.subi(ch_len, c1_i32), arith.subi(w_max, ch_start)
                                )
                                k_tys = [i32, *st_tys]
                                w_k = scf.WhileOp(k_tys, [k0, t_ch, *buf_ch])
                                kb = w_k.before.blocks.append(*k_tys)
                                ka = w_k.after.blocks.append(*k_tys)
                                with ir.InsertionPoint(kb):
                                    scf.ConditionOp(
                                        arith.cmpi(
                                            arith.CmpIPredicate.sge, kb.arguments[0], c0_i32
                                        ),
                                        list(kb.arguments),
                                    )
                                with ir.InsertionPoint(ka):
                                    k_i32 = ka.arguments[0]
                                    cur_t = ka.arguments[1]
                                    cur_buf = list(ka.arguments[2 : 2 + cdim])
                                    k_idx = arith.index_cast(idx_ty, k_i32)
                                    step = arith.addi(ch_start, k_i32)
                                    gk = memref_d.load(s_gid, [k_idx])

                                    can_hit = arith.andi(
                                        arith.andi(
                                            arith.cmpi(arith.CmpIPredicate.sge, gk, c0_i32),
                                            active_pix,
                                        ),
                                        arith.cmpi(arith.CmpIPredicate.sle, step, my_last),
                                    )
                                    ev_tys = [i1, f32, f32, f32, f32, f32, f32, f32, f32]
                                    if_ev = scf.IfOp(can_hit, ev_tys, has_else=True)
                                    with ir.InsertionPoint(if_ev.then_block):
                                        mx_k = memref_d.load(s_attr, [k_idx])
                                        my_k = memref_d.load(
                                            s_attr,
                                            [arith.addi(arith.constant(idx_ty, batch_sz), k_idx)],
                                        )
                                        c0_k = memref_d.load(
                                            s_attr,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 2 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        c1_k = memref_d.load(
                                            s_attr,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 3 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        c2_k = memref_d.load(
                                            s_attr,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 4 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        dx = arith.subf(mx_k, px_f)
                                        dy = arith.subf(my_k, py_f)
                                        sigma = math_d.fma(
                                            c05_f,
                                            math_d.fma(
                                                c0_k,
                                                arith.mulf(dx, dx),
                                                arith.mulf(c2_k, arith.mulf(dy, dy)),
                                            ),
                                            arith.mulf(c1_k, arith.mulf(dx, dy)),
                                        )
                                        if_sg = scf.IfOp(
                                            arith.cmpf(arith.CmpFPredicate.OGE, sigma, c0_f),
                                            ev_tys,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_sg.then_block):
                                            op_k = memref_d.load(
                                                s_attr,
                                                [
                                                    arith.addi(
                                                        arith.constant(idx_ty, 5 * batch_sz), k_idx
                                                    )
                                                ],
                                            )
                                            vis = _ptx_ex2_approx(arith.mulf(c_nlog2e, sigma))
                                            raw_a = arith.mulf(op_k, vis)
                                            alpha = arith.select(
                                                arith.cmpf(arith.CmpFPredicate.OLT, raw_a, c_max_a),
                                                raw_a,
                                                c_max_a,
                                            )
                                            h_ok = arith.cmpf(
                                                arith.CmpFPredicate.OGE, alpha, c_a_thr
                                            )
                                            scf.yield_(
                                                [h_ok, dx, dy, c0_k, c1_k, c2_k, vis, raw_a, alpha]
                                            )
                                        with ir.InsertionPoint(if_sg.else_block):
                                            scf.yield_([c0_i1] + [c0_f] * 8)
                                        scf.yield_(list(if_sg.results))
                                    with ir.InsertionPoint(if_ev.else_block):
                                        scf.yield_([c0_i1] + [c0_f] * 8)

                                    hit = if_ev.results[0]
                                    dx, dy, c0_k, c1_k, c2_k, vis, raw_a, alpha = if_ev.results[1:]

                                    if_any = scf.IfOp(_ptx_vote_any(hit), st_tys, has_else=True)
                                    with ir.InsertionPoint(if_any.then_block):
                                        # Load color values once per hit (or 0 for non-hit lanes).
                                        hit_tys = [
                                            f32,
                                            f32,
                                            f32,
                                            f32,
                                            f32,
                                            f32,
                                            f32,
                                            f32,
                                            *([f32] * cdim),
                                        ]
                                        if_h = scf.IfOp(hit, hit_tys, has_else=True)
                                        with ir.InsertionPoint(if_h.then_block):
                                            oma_raw = arith.subf(c1_f, alpha)
                                            oma = arith.select(
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OGT, oma_raw, c_min_oma
                                                ),
                                                oma_raw,
                                                c_min_oma,
                                            )
                                            ra = _ptx_rcp_approx(oma)
                                            t_b = arith.mulf(cur_t, ra)
                                            fac = arith.mulf(alpha, t_b)
                                            va_term = arith.mulf(tf_vabg, ra)
                                            new_buf = []
                                            if cache_col:
                                                cb = (
                                                    k_idx
                                                    if cdim == 1
                                                    else arith.muli(k_idx, c_cdim_idx)
                                                )
                                                for c in range(cdim):
                                                    c_off = arith.constant(idx_ty, c)
                                                    cg = memref_d.load(
                                                        s_col,
                                                        [cb if c == 0 else arith.addi(cb, c_off)],
                                                    )
                                                    va_term = math_d.fma(
                                                        arith.subf(
                                                            arith.mulf(cg, t_b),
                                                            arith.mulf(cur_buf[c], ra),
                                                        ),
                                                        vr[c],
                                                        va_term,
                                                    )
                                                    new_buf.append(math_d.fma(cg, fac, cur_buf[c]))
                                            else:
                                                gi_k = arith.index_cast(idx_ty, gk)
                                                gb_idx = (
                                                    gi_k
                                                    if cdim == 1
                                                    else arith.muli(gi_k, c_cdim_idx)
                                                )
                                                for c in range(cdim):
                                                    c_off = arith.constant(idx_ty, c)
                                                    cg = memref_d.load(
                                                        colr,
                                                        [
                                                            gb_idx
                                                            if c == 0
                                                            else arith.addi(gb_idx, c_off)
                                                        ],
                                                    )
                                                    va_term = math_d.fma(
                                                        arith.subf(
                                                            arith.mulf(cg, t_b),
                                                            arith.mulf(cur_buf[c], ra),
                                                        ),
                                                        vr[c],
                                                        va_term,
                                                    )
                                                    new_buf.append(math_d.fma(cg, fac, cur_buf[c]))

                                            unclamped = arith.cmpf(
                                                arith.CmpFPredicate.OLE, raw_a, c_max_a
                                            )
                                            va_u = arith.select(unclamped, va_term, c0_f)
                                            vs = arith.mulf(arith.negf(raw_a), va_u)
                                            gop_l = arith.mulf(vis, va_u)
                                            vx = arith.mulf(vs, dx)
                                            vy = arith.mulf(vs, dy)
                                            gc0_l = arith.mulf(c05_f, arith.mulf(vx, dx))
                                            gc1_l = arith.mulf(vx, dy)
                                            gc2_l = arith.mulf(c05_f, arith.mulf(vy, dy))
                                            gm0_l = math_d.fma(c0_k, vx, arith.mulf(c1_k, vy))
                                            gm1_l = math_d.fma(c1_k, vx, arith.mulf(c2_k, vy))
                                            scf.yield_(
                                                [
                                                    gm0_l,
                                                    gm1_l,
                                                    gc0_l,
                                                    gc1_l,
                                                    gc2_l,
                                                    gop_l,
                                                    fac,
                                                    t_b,
                                                    *new_buf,
                                                ]
                                            )
                                        with ir.InsertionPoint(if_h.else_block):
                                            scf.yield_(
                                                [
                                                    c0_f,
                                                    c0_f,
                                                    c0_f,
                                                    c0_f,
                                                    c0_f,
                                                    c0_f,
                                                    c0_f,
                                                    cur_t,
                                                    *cur_buf,
                                                ]
                                            )

                                        gm0 = _mlir_warp_sum_f32(if_h.results[0])
                                        gm1 = _mlir_warp_sum_f32(if_h.results[1])
                                        gc0 = _mlir_warp_sum_f32(if_h.results[2])
                                        gc1 = _mlir_warp_sum_f32(if_h.results[3])
                                        gc2 = _mlir_warp_sum_f32(if_h.results[4])
                                        gop = _mlir_warp_sum_f32(if_h.results[5])
                                        fac_w = if_h.results[6]
                                        next_t = if_h.results[7]
                                        next_buf = list(if_h.results[8 : 8 + cdim])

                                        if_at0 = scf.IfOp(is_l0)
                                        with ir.InsertionPoint(if_at0.then_block):
                                            g2_i32 = arith.muli(gk, c2_i32)
                                            g3_i32 = arith.muli(gk, c3_i32)
                                            for target_ir, idx_v, val_v in (
                                                (g_m2r, g2_i32, gm0),
                                                (g_m2r, arith.addi(g2_i32, c1_i32), gm1),
                                                (g_conr, g3_i32, gc0),
                                                (g_conr, arith.addi(g3_i32, c1_i32), gc1),
                                                (g_conr, arith.addi(g3_i32, c2_i32), gc2),
                                                (g_opar, gk, gop),
                                            ):
                                                if_nz = scf.IfOp(
                                                    arith.cmpf(arith.CmpFPredicate.ONE, val_v, c0_f)
                                                )
                                                with ir.InsertionPoint(if_nz.then_block):
                                                    _emit_atomic_add_elem(
                                                        target_ir, idx_v, val_v, is_f32=True
                                                    )
                                                    scf.yield_([])
                                            scf.yield_([])

                                        gb_i32 = gk if cdim == 1 else arith.muli(gk, c_cdim_i32)
                                        for c in range(cdim):
                                            gcol_c = _mlir_warp_sum_f32(arith.mulf(fac_w, vr[c]))
                                            if_nz = scf.IfOp(
                                                arith.andi(
                                                    is_l0,
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.ONE, gcol_c, c0_f
                                                    ),
                                                )
                                            )
                                            with ir.InsertionPoint(if_nz.then_block):
                                                out_c = (
                                                    gb_i32
                                                    if c == 0
                                                    else arith.addi(gb_i32, arith.constant(i32, c))
                                                )
                                                _emit_atomic_add_elem(
                                                    g_colr, out_c, gcol_c, is_f32=True
                                                )
                                                scf.yield_([])
                                        scf.yield_([next_t, *next_buf])
                                    with ir.InsertionPoint(if_any.else_block):
                                        scf.yield_([cur_t, *cur_buf])

                                    scf.yield_([arith.subi(k_i32, c1_i32), *list(if_any.results)])
                                scf.yield_(list(w_k.results[1:]))
                            with ir.InsertionPoint(if_wa.else_block):
                                scf.yield_([t_ch, *buf_ch])

                            gpu_d.barrier()
                            scf.yield_([ch_start, *list(if_wa.results)])
                    scf.yield_([])
                scf.yield_([])

        _run_bwd(*ro_refs, *out_refs, *scratch_refs)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_m2,), jnp.float32),
            jax.ShapeDtypeStruct((n_con,), jnp.float32),
            jax.ShapeDtypeStruct((n_col,), jnp.float32),
            jax.ShapeDtypeStruct((n_op,), jnp.float32),
            jax.ShapeDtypeStruct((n_bg,), jnp.float32),
        ),
        grid=(n_at,),
        input_output_aliases={16: 0, 17: 1, 18: 2, 19: 3, 20: 4},
        scratch_types=(
            plgpu.SMEM((8,), jnp.int32),
            plgpu.SMEM((256,), jnp.int32),
            plgpu.SMEM((8,), jnp.int32),
            plgpu.SMEM((batch_sz,), jnp.int32),
            plgpu.SMEM((6 * batch_sz,), jnp.float32),
            plgpu.SMEM((batch_sz * cdim if cache_col else 1,), jnp.float32),
        ),
        num_threads=2,
        compiler_params=_NO_REDUCE,
        pdl_wait=True,
        pdl_launch=True,
    )(
        m2d_1d,
        con_1d,
        col_1d,
        opa_1d,
        bg_1d,
        msk_1d,
        active_tiles,
        tile_offsets,
        fids_1d,
        tpm_u32,
        tpc_1d,
        pmap_1d,
        final_t_1d,
        last_local_1d,
        v_rgb_1d,
        v_alpha_1d,
        *zero_bufs,
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(12, 26)))
@vary_outputs
def _sparse_rast_pallas_op(
    m2d,
    con,
    col,
    opa,
    bg,
    msk,
    active_tiles,
    tile_offsets,
    fids,
    tpm_u32,
    tpc,
    pmap,
    M: int,
    P: int,
    AT: int,
    bg_elems: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    bg_shared: bool,
    mask_shared: bool,
    n_words_u32: int,
):
    del M, bg_elems
    rgb, alpha, _, _ = _sparse_rast_fwd_pallas(
        m2d,
        con,
        col,
        opa,
        bg,
        msk,
        active_tiles,
        tile_offsets,
        fids,
        tpm_u32,
        tpc,
        pmap,
        n_pix=P,
        n_at=AT,
        tile_size=tile_size,
        tile_width=tw,
        tile_height=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        bg_shared=bg_shared,
        mask_shared=mask_shared,
        save_bwd=False,
        n_words_u32=n_words_u32,
    )
    return rgb[: P * cdim].reshape(P, cdim), alpha[:P].reshape(P, 1)


def _sparse_rast_pallas_fwd(
    m2d,
    con,
    col,
    opa,
    bg,
    msk,
    active_tiles,
    tile_offsets,
    fids,
    tpm_u32,
    tpc,
    pmap,
    M,
    P,
    AT,
    bg_elems,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    bg_shared,
    mask_shared,
    n_words_u32,
):
    del M, bg_elems
    rgb, alpha, fT, last_local = _sparse_rast_fwd_pallas(
        m2d,
        con,
        col,
        opa,
        bg,
        msk,
        active_tiles,
        tile_offsets,
        fids,
        tpm_u32,
        tpc,
        pmap,
        n_pix=P,
        n_at=AT,
        tile_size=tile_size,
        tile_width=tw,
        tile_height=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        bg_shared=bg_shared,
        mask_shared=mask_shared,
        save_bwd=True,
        n_words_u32=n_words_u32,
    )
    return (rgb[: P * cdim].reshape(P, cdim), alpha[:P].reshape(P, 1)), (
        m2d,
        con,
        col,
        opa,
        bg,
        msk,
        active_tiles,
        tile_offsets,
        fids,
        tpm_u32,
        tpc,
        pmap,
        fT,
        last_local,
    )


def _sparse_rast_pallas_bwd(
    M,
    P,
    AT,
    bg_elems,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    bg_shared,
    mask_shared,
    n_words_u32,
    res,
    cotangents,
):
    del P
    (
        m2d,
        con,
        col,
        opa,
        bg,
        msk,
        active_tiles,
        tile_offsets,
        fids,
        tpm_u32,
        tpc,
        pmap,
        fT,
        last_l,
    ) = res
    v_rgb, v_alpha = cotangents
    gm, gcon, gcol, gop, gbg = _sparse_rast_bwd_pallas(
        m2d,
        con,
        col,
        opa,
        bg,
        msk,
        active_tiles,
        tile_offsets,
        fids,
        tpm_u32,
        tpc,
        pmap,
        fT,
        last_l,
        v_rgb.astype(jnp.float32).reshape(-1),
        v_alpha.astype(jnp.float32).reshape(-1),
        m_count=M,
        bg_elems=bg_elems,
        n_at=AT,
        tile_size=tile_size,
        tile_width=tw,
        tile_height=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        bg_shared=bg_shared,
        mask_shared=mask_shared,
        n_words_u32=n_words_u32,
    )
    return (
        gm[: m2d.size],
        gcon[: con.size],
        gcol[: col.size],
        gop[: opa.size],
        gbg[: bg.size] if has_bg else jnp.zeros_like(bg),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_sparse_rast_pallas_op.defvjp(vma_fwd(_sparse_rast_pallas_fwd), vma_bwd(_sparse_rast_pallas_bwd))


def rasterize_to_pixels_sparse_pallas(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    image_ids: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    packed: bool = False,
    absgrad: bool = False,
) -> tuple[Array, Array]:
    """Pallas Mosaic GPU differentiable sparse-pixel 3DGS rasterizer returning ``([P, D], [P, 1])``."""
    del image_ids, image_width, image_height, absgrad
    ts = int(tile_size)
    if ts <= 0 or ts > 16:
        raise ValueError(
            f"rasterize_to_pixels_sparse_pallas requires 1 <= tile_size <= 16, got {ts}"
        )
    D = int(colors.shape[-1])
    if D > 64:
        raise ValueError(f"rasterize_to_pixels_sparse_pallas requires cdim <= 64, got {D}")
    P = int(pixel_map.shape[0])
    AT = int(active_tiles.shape[0])
    if P == 0 or AT == 0:
        return jnp.zeros((P, D), dtype=jnp.float32), jnp.zeros((P, 1), dtype=jnp.float32)

    m2d_f = means2d.astype(jnp.float32).reshape(-1)
    con_f = conics.astype(jnp.float32).reshape(-1)
    col_f = colors.astype(jnp.float32).reshape(-1)
    opa_f = opacities.astype(jnp.float32).reshape(-1)
    M = int(opa_f.shape[0])
    m_alloc = max(M, 1)
    m2d_safe = jnp.zeros((2,), dtype=jnp.float32) if M == 0 else m2d_f
    con_safe = jnp.zeros((3,), dtype=jnp.float32) if M == 0 else con_f
    col_safe = jnp.zeros((D,), dtype=jnp.float32) if M == 0 else col_f
    opa_safe = jnp.zeros((1,), dtype=jnp.float32) if M == 0 else opa_f
    n_isects = int(flatten_ids.shape[0])
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )

    has_bg = backgrounds is not None
    has_mask = masks is not None
    bg_shared = False
    mask_shared = False
    if not packed and means2d.ndim >= 3:
        batch_img_shape = means2d.shape[:-2]
        n_imgs = int(math.prod(batch_img_shape))
        bg_arg = (
            jnp.zeros((1,), dtype=jnp.float32)
            if not has_bg
            else _normalize_backgrounds(
                backgrounds, batch_img_shape, n_imgs, D, jnp.float32
            ).reshape(-1)
        )
        msk_arg = (
            jnp.zeros((1,), dtype=jnp.int8)
            if not has_mask
            else _normalize_tile_masks(
                masks, batch_img_shape, n_imgs, int(tile_height), int(tile_width), jnp.int8
            ).reshape(-1)
        )
    else:
        if not has_bg:
            bg_arg = jnp.zeros((1,), dtype=jnp.float32)
        elif backgrounds.ndim == 1 or int(math.prod(backgrounds.shape[:-1])) == 1:
            bg_shared = True
            bg_arg = backgrounds.astype(jnp.float32).reshape(D)
        else:
            bg_arg = backgrounds.astype(jnp.float32).reshape(-1)

        if not has_mask:
            msk_arg = jnp.zeros((1,), dtype=jnp.int8)
        elif masks.ndim == 2 or int(math.prod(masks.shape[:-2])) == 1:
            mask_shared = True
            msk_arg = masks.astype(jnp.int8).reshape(int(tile_height) * int(tile_width))
        else:
            msk_arg = masks.astype(jnp.int8).reshape(-1)

    bg_elems = int(bg_arg.size) if has_bg else 1
    tpm_u32, n_words_u32 = _tpm_to_u32(tile_pixel_mask)

    return _sparse_rast_pallas_op(
        m2d_safe,
        con_safe,
        col_safe,
        opa_safe,
        bg_arg,
        msk_arg,
        active_tiles.astype(jnp.int32).reshape(-1),
        tile_offsets.astype(jnp.int32).reshape(-1),
        fids_safe,
        tpm_u32,
        tile_pixel_cumsum.astype(jnp.int32).reshape(-1),
        pixel_map.astype(jnp.int32).reshape(-1),
        m_alloc,
        P,
        AT,
        bg_elems,
        ts,
        int(tile_width),
        int(tile_height),
        n_isects,
        D,
        has_bg,
        has_mask,
        bg_shared,
        mask_shared,
        n_words_u32,
    )


# ---------------------------------------------------------------------------
# 3. Contributing Gaussian queries (Dense & Sparse: num, all-ids, top-K)
# ---------------------------------------------------------------------------


def _mlir_contrib_inner_step(
    *,
    mode: int,
    k_cap: int,
    reg_topk: bool,
    modulo_n_gauss: bool,
    n_gauss: int,
    gk: ir.Value,
    w: ir.Value,
    cnt: ir.Value,
    pix_out_idx: ir.Value,
    oidr: ir.Value,
    owr: ir.Value,
    tk_ids: list[ir.Value],
    tk_ws: list[ir.Value],
) -> tuple[list[ir.Value], list[ir.Value]]:
    """Emit mode-specific per-hit update for contributing Gaussian queries."""
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    c_kcap = arith.constant(i32, k_cap)
    c_kcap_idx = arith.constant(idx_ty, k_cap)

    if mode == 1:
        if_room = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, cnt, c_kcap))
        with ir.InsertionPoint(if_room.then_block):
            gid = arith.remui(gk, arith.constant(i32, n_gauss)) if modulo_n_gauss else gk
            slot = arith.addi(arith.muli(pix_out_idx, c_kcap_idx), arith.index_cast(idx_ty, cnt))
            memref_d.store(gid, oidr, [slot])
            memref_d.store(w, owr, [slot])
            scf.yield_([])
        return tk_ids, tk_ws

    if mode == 2 and k_cap > 0:
        if reg_topk:
            has_room = arith.cmpi(arith.CmpIPredicate.slt, cnt, c_kcap)
            if_rm = scf.IfOp(has_room, [i32] * k_cap + [ir.F32Type.get()] * k_cap, has_else=True)
            with ir.InsertionPoint(if_rm.then_block):
                n_ids = []
                n_ws = []
                for s in range(k_cap):
                    eq_s = arith.cmpi(arith.CmpIPredicate.eq, cnt, arith.constant(i32, s))
                    n_ids.append(arith.select(eq_s, gk, tk_ids[s]))
                    n_ws.append(arith.select(eq_s, w, tk_ws[s]))
                scf.yield_(n_ids + n_ws)
            with ir.InsertionPoint(if_rm.else_block):
                min_p = arith.constant(i32, 0)
                min_v = tk_ws[0]
                for s in range(1, k_cap):
                    lt_s = arith.cmpf(arith.CmpFPredicate.OLT, tk_ws[s], min_v)
                    min_v = arith.select(lt_s, tk_ws[s], min_v)
                    min_p = arith.select(lt_s, arith.constant(i32, s), min_p)
                do_rep = arith.cmpf(arith.CmpFPredicate.OGT, w, min_v)
                n_ids = []
                n_ws = []
                for s in range(k_cap - 1):
                    sh = arith.andi(
                        do_rep, arith.cmpi(arith.CmpIPredicate.sge, arith.constant(i32, s), min_p)
                    )
                    n_ids.append(arith.select(sh, tk_ids[s + 1], tk_ids[s]))
                    n_ws.append(arith.select(sh, tk_ws[s + 1], tk_ws[s]))
                n_ids.append(arith.select(do_rep, gk, tk_ids[k_cap - 1]))
                n_ws.append(arith.select(do_rep, w, tk_ws[k_cap - 1]))
                scf.yield_(n_ids + n_ws)
            return list(if_rm.results[:k_cap]), list(if_rm.results[k_cap:])

        # Fallback for large k_cap > 32: maintain sorted-by-arrival buffer directly in GMEM.
        c0_i32 = arith.constant(i32, 0)
        c1_i32 = arith.constant(i32, 1)
        base_out = arith.muli(pix_out_idx, c_kcap_idx)
        gid = arith.remui(gk, arith.constant(i32, n_gauss)) if modulo_n_gauss else gk
        if_rm = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, cnt, c_kcap), has_else=True)
        with ir.InsertionPoint(if_rm.then_block):
            sl = arith.addi(base_out, arith.index_cast(idx_ty, cnt))
            memref_d.store(gid, oidr, [sl])
            memref_d.store(w, owr, [sl])
            scf.yield_([])
        with ir.InsertionPoint(if_rm.else_block):
            min_v0 = memref_d.load(owr, [base_out])
            f_min = scf.ForOp(c1_i32, c_kcap, c1_i32, [c0_i32, min_v0])
            with ir.InsertionPoint(f_min.body):
                s_i32 = f_min.induction_variable
                mp_c, mv_c = f_min.inner_iter_args[0], f_min.inner_iter_args[1]
                ws_v = memref_d.load(owr, [arith.addi(base_out, arith.index_cast(idx_ty, s_i32))])
                lt_s = arith.cmpf(arith.CmpFPredicate.OLT, ws_v, mv_c)
                scf.yield_([arith.select(lt_s, s_i32, mp_c), arith.select(lt_s, ws_v, mv_c)])
            min_p = f_min.results[0]
            min_v = f_min.results[1]
            if_rep = scf.IfOp(arith.cmpf(arith.CmpFPredicate.OGT, w, min_v))
            with ir.InsertionPoint(if_rep.then_block):
                c_km1 = arith.constant(i32, k_cap - 1)
                f_sh = scf.ForOp(min_p, c_km1, c1_i32)
                with ir.InsertionPoint(f_sh.body):
                    s_i32 = f_sh.induction_variable
                    s_idx = arith.addi(base_out, arith.index_cast(idx_ty, s_i32))
                    sn_idx = arith.addi(s_idx, arith.constant(idx_ty, 1))
                    memref_d.store(memref_d.load(oidr, [sn_idx]), oidr, [s_idx])
                    memref_d.store(memref_d.load(owr, [sn_idx]), owr, [s_idx])
                    scf.yield_([])
                last_sl = arith.addi(base_out, arith.constant(idx_ty, k_cap - 1))
                memref_d.store(gid, oidr, [last_sl])
                memref_d.store(w, owr, [last_sl])
                scf.yield_([])
            scf.yield_([])
        return tk_ids, tk_ws

    return tk_ids, tk_ws


def _mlir_contrib_epilogue(
    *,
    mode: int,
    k_cap: int,
    reg_topk: bool,
    modulo_n_gauss: bool,
    n_gauss: int,
    t_out: ir.Value,
    cnt_out: ir.Value,
    pix_out_idx: ir.Value,
    ocntr: ir.Value,
    oalpr: ir.Value,
    oidr: ir.Value,
    owr: ir.Value,
    tk_ids: list[ir.Value],
    tk_ws: list[ir.Value],
) -> None:
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0_i32 = arith.constant(i32, 0)
    c1_i32 = arith.constant(i32, 1)
    cm1_i32 = arith.constant(i32, -1)
    c0_f = arith.constant(f32, 0.0)
    c1_f = arith.constant(f32, 1.0)
    c_kcap = arith.constant(i32, k_cap)
    c_kcap_idx = arith.constant(idx_ty, k_cap)

    if mode == 0:
        memref_d.store(cnt_out, ocntr, [pix_out_idx])
        memref_d.store(arith.subf(c1_f, t_out), oalpr, [pix_out_idx])
    elif mode == 1:
        base = arith.muli(pix_out_idx, c_kcap_idx)
        f_pad = scf.ForOp(cnt_out, c_kcap, c1_i32)
        with ir.InsertionPoint(f_pad.body):
            c_i = f_pad.induction_variable
            sl = arith.addi(base, arith.index_cast(idx_ty, c_i))
            memref_d.store(cm1_i32, oidr, [sl])
            memref_d.store(c0_f, owr, [sl])
            scf.yield_([])
    elif mode == 2 and k_cap > 0:
        base = arith.muli(pix_out_idx, c_kcap_idx)
        if reg_topk:
            c_ng = arith.constant(i32, n_gauss)
            for s in range(k_cap):
                raw_g = tk_ids[s]
                if modulo_n_gauss:
                    out_g = arith.select(
                        arith.cmpi(arith.CmpIPredicate.sge, raw_g, c0_i32),
                        arith.remui(raw_g, c_ng),
                        raw_g,
                    )
                else:
                    out_g = raw_g
                sl = base if s == 0 else arith.addi(base, arith.constant(idx_ty, s))
                memref_d.store(out_g, oidr, [sl])
                memref_d.store(tk_ws[s], owr, [sl])
        else:
            f_pad = scf.ForOp(cnt_out, c_kcap, c1_i32)
            with ir.InsertionPoint(f_pad.body):
                c_i = f_pad.induction_variable
                sl = arith.addi(base, arith.index_cast(idx_ty, c_i))
                memref_d.store(cm1_i32, oidr, [sl])
                memref_d.store(c0_f, owr, [sl])
                scf.yield_([])


def _contrib_dense_pallas(
    m2d_1d: Array,
    con_1d: Array,
    opa_1d: Array,
    offsets_1d: Array,
    fids_1d: Array,
    *,
    n_images: int,
    width: int,
    height: int,
    tile_size: int,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    n_gauss: int,
    k_cap: int,
    mode: int,
    modulo_n_gauss: bool,
) -> tuple[Array, Array, Array, Array]:
    pixels_per_tile = tile_size * tile_size
    num_threads = 1 if pixels_per_tile <= 128 else 2
    block_sz = 128 * num_threads
    pixels = n_images * height * width
    total_tiles = n_images * tiles_x * tiles_y
    reg_topk = mode == 2 and 0 < k_cap <= 32
    use_gmem_topk = mode == 2 and k_cap > 32

    def kernel(
        m2d_ref,
        con_ref,
        opa_ref,
        off_ref,
        fid_ref,
        ocnt_ref,
        oalp_ref,
        oid_ref,
        ow_ref,
        s_gid_ref,
        s_attr_ref,
    ):
        raw_tg = mgpu_program_id(0)
        if n_images == 1:
            ty_s, tx_s = mgpu_planar_snake_2d(raw_tg, tiles_y, tiles_x, tile_width=8)
            tile_global_arg = ty_s * jnp.int32(tiles_x) + tx_s
        else:
            ntpi_c = jnp.int32(tiles_x * tiles_y)
            img_s = raw_tg // ntpi_c
            ty_s, tx_s = mgpu_planar_snake_2d(raw_tg % ntpi_c, tiles_y, tiles_x, tile_width=8)
            tile_global_arg = img_s * ntpi_c + ty_s * jnp.int32(tiles_x) + tx_s

        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 5,
                _REF_WO,
                _REF_WO,
                _REF_RW if use_gmem_topk else _REF_WO,
                _REF_RW if use_gmem_topk else _REF_WO,
                _REF_RW,
                _REF_RW,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run(
            ctx, m2r, conr, opar, offr, fidr, ocntr, oalpr, oidr, owr, s_gid, s_attr, tile_g_fa
        ):
            del ctx
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()

            tid_idx = gpu_d.thread_id(gpu_d.Dimension.x)
            tile_global = _extract_splat(tile_g_fa)
            tile_idx = arith.index_cast(idx_ty, tile_global)
            tid_i32 = arith.index_cast(i32, tid_idx)

            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            c_bsz = arith.constant(i32, block_sz)
            c_ts = arith.constant(i32, tile_size)
            c_tx = arith.constant(i32, tiles_x)
            c_nt = arith.constant(i32, tiles_x * tiles_y)
            c_tot = arith.constant(i32, total_tiles)
            c_nis = arith.constant(i32, n_isects)

            c0_f = arith.constant(f32, 0.0)
            c05_f = arith.constant(f32, 0.5)
            c1_f = arith.constant(f32, 1.0)
            c_nlog2e = arith.constant(f32, float(_NEG_LOG2E))
            c_max_a = arith.constant(f32, float(MAX_ALPHA))
            c_a_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_t_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))

            img_id = arith.divui(tile_global, c_nt)
            tile_local = arith.subi(tile_global, arith.muli(img_id, c_nt))
            ty = arith.divui(tile_local, c_tx)
            tx = arith.subi(tile_local, arith.muli(ty, c_tx))

            ly = arith.divui(tid_i32, c_ts)
            lx = arith.subi(tid_i32, arith.muli(ly, c_ts))
            px = arith.addi(arith.muli(tx, c_ts), lx)
            py = arith.addi(arith.muli(ty, c_ts), ly)
            in_img = arith.andi(
                arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, pixels_per_tile)),
                arith.andi(
                    arith.cmpi(arith.CmpIPredicate.slt, px, arith.constant(i32, width)),
                    arith.cmpi(arith.CmpIPredicate.slt, py, arith.constant(i32, height)),
                ),
            )
            pix_i32 = arith.addi(
                arith.muli(
                    arith.addi(arith.muli(img_id, arith.constant(i32, height)), py),
                    arith.constant(i32, width),
                ),
                px,
            )
            pix_idx = arith.index_cast(idx_ty, pix_i32)
            px_f = arith.addf(arith.sitofp(f32, px), c05_f)
            py_f = arith.addf(arith.sitofp(f32, py), c05_f)

            start = arith.minsi(arith.maxsi(memref_d.load(offr, [tile_idx]), c0_i32), c_nis)
            if_next = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, arith.addi(tile_global, c1_i32), c_tot),
                [i32],
                has_else=True,
            )
            with ir.InsertionPoint(if_next.then_block):
                scf.yield_(
                    [
                        memref_d.load(
                            offr, [arith.index_cast(idx_ty, arith.addi(tile_global, c1_i32))]
                        )
                    ]
                )
            with ir.InsertionPoint(if_next.else_block):
                scf.yield_([c_nis])
            end = arith.minsi(arith.maxsi(if_next.results[0], start), c_nis)

            n_tk = k_cap if reg_topk else 0
            st_tys = [i1, f32, i32, *([i32] * n_tk), *([f32] * n_tk)]
            init_tk_ids = [cm1_i32] * n_tk
            init_tk_ws = [c0_f] * n_tk

            if n_isects > 0:
                init_any = _ptx_bar_red_or_cta(in_img)
                outer_tys = [i32, i1, *st_tys]
                outer_init = [start, init_any, in_img, c1_f, c0_i32, *init_tk_ids, *init_tk_ws]
                w_out = scf.WhileOp(outer_tys, outer_init)
                ob = w_out.before.blocks.append(*outer_tys)
                oa = w_out.after.blocks.append(*outer_tys)
                with ir.InsertionPoint(ob):
                    scf.ConditionOp(
                        arith.andi(
                            arith.cmpi(arith.CmpIPredicate.slt, ob.arguments[0], end),
                            ob.arguments[1],
                        ),
                        list(ob.arguments),
                    )
                with ir.InsertionPoint(oa):
                    b_start = oa.arguments[0]
                    alive_in = oa.arguments[2]
                    t_in = oa.arguments[3]
                    cnt_in = oa.arguments[4]
                    tk_ids_in = list(oa.arguments[5 : 5 + n_tk])
                    tk_ws_in = list(oa.arguments[5 + n_tk : 5 + 2 * n_tk])
                    b_len = arith.minsi(c_bsz, arith.subi(end, b_start))

                    if_ld = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, b_len))
                    with ir.InsertionPoint(if_ld.then_block):
                        g_pos = arith.index_cast(idx_ty, arith.addi(b_start, tid_i32))
                        g = memref_d.load(fidr, [g_pos])
                        memref_d.store(g, s_gid, [tid_idx])
                        if_g = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g, c0_i32))
                        with ir.InsertionPoint(if_g.then_block):
                            gi = arith.index_cast(idx_ty, g)
                            i64_ty = ir.IntegerType.get_signless(64)
                            g2_i64 = arith.shli(arith.extsi(i64_ty, g), arith.constant(i64_ty, 1))
                            g3 = arith.muli(gi, arith.constant(idx_ty, 3))
                            m2x, m2y = _ptx_ld_global_v2_f32(m2r, g2_i64)
                            memref_d.store(m2x, s_attr, [tid_idx])
                            memref_d.store(
                                m2y,
                                s_attr,
                                [arith.addi(arith.constant(idx_ty, block_sz), tid_idx)],
                            )
                            memref_d.store(
                                memref_d.load(conr, [g3]),
                                s_attr,
                                [arith.addi(arith.constant(idx_ty, 2 * block_sz), tid_idx)],
                            )
                            memref_d.store(
                                memref_d.load(conr, [arith.addi(g3, arith.constant(idx_ty, 1))]),
                                s_attr,
                                [arith.addi(arith.constant(idx_ty, 3 * block_sz), tid_idx)],
                            )
                            memref_d.store(
                                memref_d.load(conr, [arith.addi(g3, arith.constant(idx_ty, 2))]),
                                s_attr,
                                [arith.addi(arith.constant(idx_ty, 4 * block_sz), tid_idx)],
                            )
                            memref_d.store(
                                memref_d.load(opar, [gi]),
                                s_attr,
                                [arith.addi(arith.constant(idx_ty, 5 * block_sz), tid_idx)],
                            )
                            scf.yield_([])
                        scf.yield_([])
                    gpu_d.barrier()

                    if_al = scf.IfOp(alive_in, st_tys, has_else=True)
                    with ir.InsertionPoint(if_al.then_block):
                        in_tys = [i32, *st_tys]
                        w_in = scf.WhileOp(
                            in_tys, [c0_i32, c1_i1, t_in, cnt_in, *tk_ids_in, *tk_ws_in]
                        )
                        ib = w_in.before.blocks.append(*in_tys)
                        ia = w_in.after.blocks.append(*in_tys)
                        with ir.InsertionPoint(ib):
                            scf.ConditionOp(
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.slt, ib.arguments[0], b_len),
                                    ib.arguments[1],
                                ),
                                list(ib.arguments),
                            )
                        with ir.InsertionPoint(ia):
                            k_i32 = ia.arguments[0]
                            cur_t = ia.arguments[2]
                            cur_cnt = ia.arguments[3]
                            cur_ids = list(ia.arguments[4 : 4 + n_tk])
                            cur_ws = list(ia.arguments[4 + n_tk : 4 + 2 * n_tk])
                            k_idx = arith.index_cast(idx_ty, k_i32)
                            gk = memref_d.load(s_gid, [k_idx])
                            if_gk = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.sge, gk, c0_i32),
                                st_tys,
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_gk.then_block):
                                mx_k = memref_d.load(s_attr, [k_idx])
                                my_k = memref_d.load(
                                    s_attr, [arith.addi(arith.constant(idx_ty, block_sz), k_idx)]
                                )
                                c0_k = memref_d.load(
                                    s_attr,
                                    [arith.addi(arith.constant(idx_ty, 2 * block_sz), k_idx)],
                                )
                                c1_k = memref_d.load(
                                    s_attr,
                                    [arith.addi(arith.constant(idx_ty, 3 * block_sz), k_idx)],
                                )
                                c2_k = memref_d.load(
                                    s_attr,
                                    [arith.addi(arith.constant(idx_ty, 4 * block_sz), k_idx)],
                                )
                                dx = arith.subf(mx_k, px_f)
                                dy = arith.subf(my_k, py_f)
                                sigma = math_d.fma(
                                    c05_f,
                                    math_d.fma(
                                        c0_k,
                                        arith.mulf(dx, dx),
                                        arith.mulf(c2_k, arith.mulf(dy, dy)),
                                    ),
                                    arith.mulf(c1_k, arith.mulf(dx, dy)),
                                )
                                if_sig = scf.IfOp(
                                    arith.cmpf(arith.CmpFPredicate.OGE, sigma, c0_f),
                                    st_tys,
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_sig.then_block):
                                    op_k = memref_d.load(
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 5 * block_sz), k_idx)],
                                    )
                                    raw_a = arith.mulf(
                                        op_k, _ptx_ex2_approx(arith.mulf(c_nlog2e, sigma))
                                    )
                                    alpha = arith.select(
                                        arith.cmpf(arith.CmpFPredicate.OLT, raw_a, c_max_a),
                                        raw_a,
                                        c_max_a,
                                    )
                                    if_a = scf.IfOp(
                                        arith.cmpf(arith.CmpFPredicate.OGE, alpha, c_a_thr),
                                        st_tys,
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_a.then_block):
                                        next_t = arith.mulf(cur_t, arith.subf(c1_f, alpha))
                                        if_keep = scf.IfOp(
                                            arith.cmpf(arith.CmpFPredicate.OGT, next_t, c_t_thr),
                                            st_tys,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_keep.then_block):
                                            w_v = arith.mulf(alpha, cur_t)
                                            new_ids, new_ws = _mlir_contrib_inner_step(
                                                mode=mode,
                                                k_cap=k_cap,
                                                reg_topk=reg_topk,
                                                modulo_n_gauss=modulo_n_gauss,
                                                n_gauss=n_gauss,
                                                gk=gk,
                                                w=w_v,
                                                cnt=cur_cnt,
                                                pix_out_idx=pix_idx,
                                                oidr=oidr,
                                                owr=owr,
                                                tk_ids=cur_ids,
                                                tk_ws=cur_ws,
                                            )
                                            scf.yield_(
                                                [
                                                    c1_i1,
                                                    next_t,
                                                    arith.addi(cur_cnt, c1_i32),
                                                    *new_ids,
                                                    *new_ws,
                                                ]
                                            )
                                        with ir.InsertionPoint(if_keep.else_block):
                                            scf.yield_([c0_i1, cur_t, cur_cnt, *cur_ids, *cur_ws])
                                        scf.yield_(list(if_keep.results))
                                    with ir.InsertionPoint(if_a.else_block):
                                        scf.yield_([c1_i1, cur_t, cur_cnt, *cur_ids, *cur_ws])
                                    scf.yield_(list(if_a.results))
                                with ir.InsertionPoint(if_sig.else_block):
                                    scf.yield_([c1_i1, cur_t, cur_cnt, *cur_ids, *cur_ws])
                                scf.yield_(list(if_sig.results))
                            with ir.InsertionPoint(if_gk.else_block):
                                scf.yield_([c0_i1, cur_t, cur_cnt, *cur_ids, *cur_ws])
                            scf.yield_([arith.addi(k_i32, c1_i32), *list(if_gk.results)])
                        scf.yield_(list(w_in.results[1:]))
                    with ir.InsertionPoint(if_al.else_block):
                        scf.yield_([c0_i1, t_in, cnt_in, *tk_ids_in, *tk_ws_in])

                    res_st = list(if_al.results)
                    next_any = _ptx_bar_red_or_cta(res_st[0])
                    scf.yield_([arith.addi(b_start, c_bsz), next_any, *res_st])

                t_out = w_out.results[3]
                cnt_out = w_out.results[4]
                tk_ids_out = list(w_out.results[5 : 5 + n_tk])
                tk_ws_out = list(w_out.results[5 + n_tk : 5 + 2 * n_tk])
            else:
                t_out = c1_f
                cnt_out = c0_i32
                tk_ids_out = init_tk_ids
                tk_ws_out = init_tk_ws

            if_wr = scf.IfOp(in_img)
            with ir.InsertionPoint(if_wr.then_block):
                _mlir_contrib_epilogue(
                    mode=mode,
                    k_cap=k_cap,
                    reg_topk=reg_topk,
                    modulo_n_gauss=modulo_n_gauss,
                    n_gauss=n_gauss,
                    t_out=t_out,
                    cnt_out=cnt_out,
                    pix_out_idx=pix_idx,
                    ocntr=ocntr,
                    oalpr=oalpr,
                    oidr=oidr,
                    owr=owr,
                    tk_ids=tk_ids_out,
                    tk_ws=tk_ws_out,
                )
                scf.yield_([])

        _run(
            m2d_ref,
            con_ref,
            opa_ref,
            off_ref,
            fid_ref,
            ocnt_ref,
            oalp_ref,
            oid_ref,
            ow_ref,
            s_gid_ref,
            s_attr_ref,
            tile_global_arg,
        )

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((max(pixels, 1) if mode == 0 else 1,), jnp.int32),
            jax.ShapeDtypeStruct((max(pixels, 1) if mode == 0 else 1,), jnp.float32),
            jax.ShapeDtypeStruct((max(pixels * k_cap, 1) if mode != 0 else 1,), jnp.int32),
            jax.ShapeDtypeStruct((max(pixels * k_cap, 1) if mode != 0 else 1,), jnp.float32),
        ),
        grid=(total_tiles,),
        scratch_types=(
            plgpu.SMEM((block_sz,), jnp.int32),
            plgpu.SMEM((6 * block_sz,), jnp.float32),
        ),
        num_threads=num_threads,
        compiler_params=_NO_REDUCE,
        pdl_wait=True,
        pdl_launch=True,
    )(m2d_1d, con_1d, opa_1d, offsets_1d, fids_1d)


def _contrib_sparse_pallas(
    m2d_1d: Array,
    con_1d: Array,
    opa_1d: Array,
    active_tiles: Array,
    tile_offsets: Array,
    fids_1d: Array,
    tpm_u32: Array,
    tpc_1d: Array,
    pmap_1d: Array,
    *,
    n_pix: int,
    n_at: int,
    tile_size: int,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    n_gauss: int,
    k_cap: int,
    mode: int,
    modulo_n_gauss: bool,
    n_words_u32: int,
) -> tuple[Array, Array, Array, Array]:
    batch_sz = 256
    tiles_per_img = tiles_x * tiles_y
    reg_topk = mode == 2 and 0 < k_cap <= 32
    use_gmem_topk = mode == 2 and k_cap > 32
    c_len = max(n_pix, 1) if mode == 0 else 1
    id_len = max(n_pix * k_cap, 1) if mode != 0 else 1

    # Initialize output buffers defensively so any skipped pixel (e.g. partial active_tiles) is deterministic.
    init_cnt = jnp.zeros((c_len,), dtype=jnp.int32)
    init_alp = jnp.zeros((c_len,), dtype=jnp.float32)
    init_ids = jnp.full((id_len,), -1, dtype=jnp.int32)
    init_ws = jnp.zeros((id_len,), dtype=jnp.float32)

    def kernel(
        m2d_ref,
        con_ref,
        opa_ref,
        at_ref,
        off_ref,
        fid_ref,
        tpm_ref,
        tpc_ref,
        pmap_ref,
        _ic_in,
        _ia_in,
        _ii_in,
        _iw_in,
        ocnt_ref,
        oalp_ref,
        oid_ref,
        ow_ref,
        s_wcnt_ref,
        s_pits_ref,
        s_gid_ref,
        s_attr_ref,
    ):
        del _ic_in, _ia_in, _ii_in, _iw_in

        @plgpu.inline_mgpu(
            arg_types=(*(_REF_RO,) * 9, *(_REF_RW,) * 4, *(_REF_RW,) * 4),
            return_type=(),
        )
        def _run(
            ctx,
            m2r,
            conr,
            opar,
            atr,
            offr,
            fidr,
            tpmr,
            tpcr,
            pmapr,
            ocntr,
            oalpr,
            oidr,
            owr,
            s_wcnt,
            s_pits,
            s_gid,
            s_attr,
        ):
            del ctx
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()

            tid_idx = gpu_d.thread_id(gpu_d.Dimension.x)
            at_idx = gpu_d.block_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid_idx)
            at_idx_i32 = arith.index_cast(i32, at_idx)
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_idx = arith.index_cast(idx_ty, warp_i32)

            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            c_bsz = arith.constant(i32, batch_sz)
            c_ts = arith.constant(i32, tile_size)
            c_tx = arith.constant(i32, tiles_x)
            c_tpi = arith.constant(i32, tiles_per_img)
            c_nis = arith.constant(i32, n_isects)

            c0_f = arith.constant(f32, 0.0)
            c05_f = arith.constant(f32, 0.5)
            c1_f = arith.constant(f32, 1.0)
            c_nlog2e = arith.constant(f32, float(_NEG_LOG2E))
            c_max_a = arith.constant(f32, float(MAX_ALPHA))
            c_a_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_t_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))

            tile_id = memref_d.load(atr, [at_idx])
            if_tid = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, tile_id, c0_i32))
            with ir.InsertionPoint(if_tid.then_block):
                if_gt0 = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.sgt, at_idx_i32, c0_i32), [i32], has_else=True
                )
                with ir.InsertionPoint(if_gt0.then_block):
                    scf.yield_(
                        [
                            memref_d.load(
                                tpcr, [arith.index_cast(idx_ty, arith.subi(at_idx_i32, c1_i32))]
                            )
                        ]
                    )
                with ir.InsertionPoint(if_gt0.else_block):
                    scf.yield_([c0_i32])
                prev_c = if_gt0.results[0]
                cur_c = memref_d.load(tpcr, [at_idx])
                n_pix_t = arith.subi(cur_c, prev_c)

                if_npix = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sgt, n_pix_t, c0_i32))
                with ir.InsertionPoint(if_npix.then_block):
                    _mlir_decode_active_tile_pits(
                        tpmr,
                        at_idx_i32,
                        tid_i32,
                        tid_idx,
                        warp_i32,
                        warp_idx,
                        lane_i32,
                        s_wcnt,
                        s_pits,
                        tile_size=tile_size,
                        n_words_u32=n_words_u32,
                    )

                    img_id = arith.divui(tile_id, c_tpi)
                    rem = arith.subi(tile_id, arith.muli(img_id, c_tpi))
                    ty = arith.divui(rem, c_tx)
                    tx = arith.subi(rem, arith.muli(ty, c_tx))

                    active_pix = arith.cmpi(arith.CmpIPredicate.slt, tid_i32, n_pix_t)
                    if_ap = scf.IfOp(active_pix, [f32, f32, i32], has_else=True)
                    with ir.InsertionPoint(if_ap.then_block):
                        pit = memref_d.load(s_pits, [tid_idx])
                        ly = arith.divui(pit, c_ts)
                        lx = arith.subi(pit, arith.muli(ly, c_ts))
                        py = arith.addi(arith.muli(ty, c_ts), ly)
                        px = arith.addi(arith.muli(tx, c_ts), lx)
                        op_v = memref_d.load(
                            pmapr, [arith.index_cast(idx_ty, arith.addi(prev_c, tid_i32))]
                        )
                        scf.yield_(
                            [
                                arith.addf(arith.sitofp(f32, px), c05_f),
                                arith.addf(arith.sitofp(f32, py), c05_f),
                                op_v,
                            ]
                        )
                    with ir.InsertionPoint(if_ap.else_block):
                        scf.yield_([c0_f, c0_f, c0_i32])
                    px_f, py_f, orig_p = if_ap.results[0], if_ap.results[1], if_ap.results[2]
                    orig_p_idx = arith.index_cast(idx_ty, orig_p)

                    start = arith.minsi(arith.maxsi(memref_d.load(offr, [at_idx]), c0_i32), c_nis)
                    end_raw = memref_d.load(
                        offr, [arith.index_cast(idx_ty, arith.addi(at_idx_i32, c1_i32))]
                    )
                    end = arith.minsi(arith.maxsi(end_raw, start), c_nis)

                    n_tk = k_cap if reg_topk else 0
                    st_tys = [i1, f32, i32, *([i32] * n_tk), *([f32] * n_tk)]
                    init_tk_ids = [cm1_i32] * n_tk
                    init_tk_ws = [c0_f] * n_tk

                    if n_isects > 0:
                        init_any = _ptx_bar_red_or_cta(active_pix)
                        outer_tys = [i32, i1, *st_tys]
                        outer_init = [
                            start,
                            init_any,
                            active_pix,
                            c1_f,
                            c0_i32,
                            *init_tk_ids,
                            *init_tk_ws,
                        ]
                        w_out = scf.WhileOp(outer_tys, outer_init)
                        ob = w_out.before.blocks.append(*outer_tys)
                        oa = w_out.after.blocks.append(*outer_tys)
                        with ir.InsertionPoint(ob):
                            scf.ConditionOp(
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.slt, ob.arguments[0], end),
                                    ob.arguments[1],
                                ),
                                list(ob.arguments),
                            )
                        with ir.InsertionPoint(oa):
                            b_start = oa.arguments[0]
                            alive_in = oa.arguments[2]
                            t_in = oa.arguments[3]
                            cnt_in = oa.arguments[4]
                            tk_ids_in = list(oa.arguments[5 : 5 + n_tk])
                            tk_ws_in = list(oa.arguments[5 + n_tk : 5 + 2 * n_tk])
                            b_len = arith.minsi(c_bsz, arith.subi(end, b_start))

                            if_ld = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, b_len))
                            with ir.InsertionPoint(if_ld.then_block):
                                g_pos = arith.index_cast(idx_ty, arith.addi(b_start, tid_i32))
                                g = memref_d.load(fidr, [g_pos])
                                memref_d.store(g, s_gid, [tid_idx])
                                if_g = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g, c0_i32))
                                with ir.InsertionPoint(if_g.then_block):
                                    gi = arith.index_cast(idx_ty, g)
                                    i64_ty = ir.IntegerType.get_signless(64)
                                    g2_i64 = arith.shli(
                                        arith.extsi(i64_ty, g), arith.constant(i64_ty, 1)
                                    )
                                    g3 = arith.muli(gi, arith.constant(idx_ty, 3))
                                    m2x, m2y = _ptx_ld_global_v2_f32(m2r, g2_i64)
                                    memref_d.store(m2x, s_attr, [tid_idx])
                                    memref_d.store(
                                        m2y,
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(conr, [g3]),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 2 * batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(
                                            conr, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                        ),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 3 * batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(
                                            conr, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                        ),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 4 * batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(opar, [gi]),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 5 * batch_sz), tid_idx)],
                                    )
                                    scf.yield_([])
                                scf.yield_([])
                            gpu_d.barrier()

                            if_al = scf.IfOp(alive_in, st_tys, has_else=True)
                            with ir.InsertionPoint(if_al.then_block):
                                in_tys = [i32, *st_tys]
                                w_in = scf.WhileOp(
                                    in_tys, [c0_i32, c1_i1, t_in, cnt_in, *tk_ids_in, *tk_ws_in]
                                )
                                ib = w_in.before.blocks.append(*in_tys)
                                ia = w_in.after.blocks.append(*in_tys)
                                with ir.InsertionPoint(ib):
                                    scf.ConditionOp(
                                        arith.andi(
                                            arith.cmpi(
                                                arith.CmpIPredicate.slt, ib.arguments[0], b_len
                                            ),
                                            ib.arguments[1],
                                        ),
                                        list(ib.arguments),
                                    )
                                with ir.InsertionPoint(ia):
                                    k_i32 = ia.arguments[0]
                                    cur_t = ia.arguments[2]
                                    cur_cnt = ia.arguments[3]
                                    cur_ids = list(ia.arguments[4 : 4 + n_tk])
                                    cur_ws = list(ia.arguments[4 + n_tk : 4 + 2 * n_tk])
                                    k_idx = arith.index_cast(idx_ty, k_i32)
                                    gk = memref_d.load(s_gid, [k_idx])
                                    if_gk = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.sge, gk, c0_i32),
                                        st_tys,
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_gk.then_block):
                                        mx_k = memref_d.load(s_attr, [k_idx])
                                        my_k = memref_d.load(
                                            s_attr,
                                            [arith.addi(arith.constant(idx_ty, batch_sz), k_idx)],
                                        )
                                        c0_k = memref_d.load(
                                            s_attr,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 2 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        c1_k = memref_d.load(
                                            s_attr,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 3 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        c2_k = memref_d.load(
                                            s_attr,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 4 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        dx = arith.subf(mx_k, px_f)
                                        dy = arith.subf(my_k, py_f)
                                        sigma = math_d.fma(
                                            c05_f,
                                            math_d.fma(
                                                c0_k,
                                                arith.mulf(dx, dx),
                                                arith.mulf(c2_k, arith.mulf(dy, dy)),
                                            ),
                                            arith.mulf(c1_k, arith.mulf(dx, dy)),
                                        )
                                        if_sig = scf.IfOp(
                                            arith.cmpf(arith.CmpFPredicate.OGE, sigma, c0_f),
                                            st_tys,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_sig.then_block):
                                            op_k = memref_d.load(
                                                s_attr,
                                                [
                                                    arith.addi(
                                                        arith.constant(idx_ty, 5 * batch_sz), k_idx
                                                    )
                                                ],
                                            )
                                            raw_a = arith.mulf(
                                                op_k, _ptx_ex2_approx(arith.mulf(c_nlog2e, sigma))
                                            )
                                            alpha = arith.select(
                                                arith.cmpf(arith.CmpFPredicate.OLT, raw_a, c_max_a),
                                                raw_a,
                                                c_max_a,
                                            )
                                            if_a = scf.IfOp(
                                                arith.cmpf(arith.CmpFPredicate.OGE, alpha, c_a_thr),
                                                st_tys,
                                                has_else=True,
                                            )
                                            with ir.InsertionPoint(if_a.then_block):
                                                next_t = arith.mulf(cur_t, arith.subf(c1_f, alpha))
                                                if_keep = scf.IfOp(
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.OGT, next_t, c_t_thr
                                                    ),
                                                    st_tys,
                                                    has_else=True,
                                                )
                                                with ir.InsertionPoint(if_keep.then_block):
                                                    w_v = arith.mulf(alpha, cur_t)
                                                    new_ids, new_ws = _mlir_contrib_inner_step(
                                                        mode=mode,
                                                        k_cap=k_cap,
                                                        reg_topk=reg_topk,
                                                        modulo_n_gauss=modulo_n_gauss,
                                                        n_gauss=n_gauss,
                                                        gk=gk,
                                                        w=w_v,
                                                        cnt=cur_cnt,
                                                        pix_out_idx=orig_p_idx,
                                                        oidr=oidr,
                                                        owr=owr,
                                                        tk_ids=cur_ids,
                                                        tk_ws=cur_ws,
                                                    )
                                                    scf.yield_(
                                                        [
                                                            c1_i1,
                                                            next_t,
                                                            arith.addi(cur_cnt, c1_i32),
                                                            *new_ids,
                                                            *new_ws,
                                                        ]
                                                    )
                                                with ir.InsertionPoint(if_keep.else_block):
                                                    scf.yield_(
                                                        [c0_i1, cur_t, cur_cnt, *cur_ids, *cur_ws]
                                                    )
                                                scf.yield_(list(if_keep.results))
                                            with ir.InsertionPoint(if_a.else_block):
                                                scf.yield_(
                                                    [c1_i1, cur_t, cur_cnt, *cur_ids, *cur_ws]
                                                )
                                            scf.yield_(list(if_a.results))
                                        with ir.InsertionPoint(if_sig.else_block):
                                            scf.yield_([c1_i1, cur_t, cur_cnt, *cur_ids, *cur_ws])
                                        scf.yield_(list(if_sig.results))
                                    with ir.InsertionPoint(if_gk.else_block):
                                        scf.yield_([c0_i1, cur_t, cur_cnt, *cur_ids, *cur_ws])
                                    scf.yield_([arith.addi(k_i32, c1_i32), *list(if_gk.results)])
                                scf.yield_(list(w_in.results[1:]))
                            with ir.InsertionPoint(if_al.else_block):
                                scf.yield_([c0_i1, t_in, cnt_in, *tk_ids_in, *tk_ws_in])

                            res_st = list(if_al.results)
                            next_any = _ptx_bar_red_or_cta(res_st[0])
                            scf.yield_([arith.addi(b_start, c_bsz), next_any, *res_st])

                        t_out = w_out.results[3]
                        cnt_out = w_out.results[4]
                        tk_ids_out = list(w_out.results[5 : 5 + n_tk])
                        tk_ws_out = list(w_out.results[5 + n_tk : 5 + 2 * n_tk])
                    else:
                        t_out = c1_f
                        cnt_out = c0_i32
                        tk_ids_out = init_tk_ids
                        tk_ws_out = init_tk_ws

                    if_wr = scf.IfOp(active_pix)
                    with ir.InsertionPoint(if_wr.then_block):
                        _mlir_contrib_epilogue(
                            mode=mode,
                            k_cap=k_cap,
                            reg_topk=reg_topk,
                            modulo_n_gauss=modulo_n_gauss,
                            n_gauss=n_gauss,
                            t_out=t_out,
                            cnt_out=cnt_out,
                            pix_out_idx=orig_p_idx,
                            ocntr=ocntr,
                            oalpr=oalpr,
                            oidr=oidr,
                            owr=owr,
                            tk_ids=tk_ids_out,
                            tk_ws=tk_ws_out,
                        )
                        scf.yield_([])
                    scf.yield_([])
                scf.yield_([])

        _run(
            m2d_ref,
            con_ref,
            opa_ref,
            at_ref,
            off_ref,
            fid_ref,
            tpm_ref,
            tpc_ref,
            pmap_ref,
            ocnt_ref,
            oalp_ref,
            oid_ref,
            ow_ref,
            s_wcnt_ref,
            s_pits_ref,
            s_gid_ref,
            s_attr_ref,
        )

    del use_gmem_topk
    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((c_len,), jnp.int32),
            jax.ShapeDtypeStruct((c_len,), jnp.float32),
            jax.ShapeDtypeStruct((id_len,), jnp.int32),
            jax.ShapeDtypeStruct((id_len,), jnp.float32),
        ),
        grid=(n_at,),
        input_output_aliases={9: 0, 10: 1, 11: 2, 12: 3},
        scratch_types=(
            plgpu.SMEM((8,), jnp.int32),
            plgpu.SMEM((256,), jnp.int32),
            plgpu.SMEM((batch_sz,), jnp.int32),
            plgpu.SMEM((6 * batch_sz,), jnp.float32),
        ),
        num_threads=2,
        compiler_params=_NO_REDUCE,
        pdl_wait=True,
        pdl_launch=True,
    )(
        m2d_1d,
        con_1d,
        opa_1d,
        active_tiles,
        tile_offsets,
        fids_1d,
        tpm_u32,
        tpc_1d,
        pmap_1d,
        init_cnt,
        init_alp,
        init_ids,
        init_ws,
    )


def rasterize_num_contributing_gaussians_pallas(
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_offsets: Array,
    flatten_ids: Array,
    packed: bool = False,
) -> tuple[Array, Array]:
    """Pallas Mosaic GPU dense per-pixel count & alpha of contributing Gaussians."""
    del packed
    ts = int(tile_size)
    if ts <= 0 or ts > 16:
        raise ValueError(
            f"rasterize_num_contributing_gaussians_pallas requires 1 <= tile_size <= 16, got {ts}"
        )
    offsets = jnp.asarray(tile_offsets, dtype=jnp.int32)
    batch_shape = offsets.shape[:-2]
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(batch_shape)) if batch_shape else 1
    if n_imgs == 0 or int(image_width) == 0 or int(image_height) == 0 or TH == 0 or TW == 0:
        out_shape = (*batch_shape, int(image_height), int(image_width))
        return jnp.zeros(out_shape, dtype=jnp.int32), jnp.zeros(out_shape, dtype=jnp.float32)
    n_isects = int(flatten_ids.shape[0])
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    m2d_s, con_s, opa_s = _safe_contrib_inputs(means2d, conics, opacities)
    cnt, alp, _, _ = _contrib_dense_pallas(
        m2d_s,
        con_s,
        opa_s,
        offsets.reshape(-1),
        fids_safe,
        n_images=n_imgs,
        width=int(image_width),
        height=int(image_height),
        tile_size=ts,
        tiles_x=TW,
        tiles_y=TH,
        n_isects=n_isects,
        n_gauss=1,
        k_cap=0,
        mode=0,
        modulo_n_gauss=False,
    )
    pixels = n_imgs * int(image_height) * int(image_width)
    return (
        cnt[:pixels].reshape(*batch_shape, int(image_height), int(image_width)),
        alp[:pixels].reshape(*batch_shape, int(image_height), int(image_width)),
    )


def rasterize_contributing_gaussian_ids_pallas(
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_offsets: Array,
    flatten_ids: Array,
    num_contributing_gaussians: Array,
    packed: bool = False,
) -> tuple[Array, Array]:
    """Pallas Mosaic GPU dense contributing Gaussian IDs and alpha-blending weights."""
    ts = int(tile_size)
    if ts <= 0 or ts > 16:
        raise ValueError(
            f"rasterize_contributing_gaussian_ids_pallas requires 1 <= tile_size <= 16, got {ts}"
        )
    offsets = jnp.asarray(tile_offsets, dtype=jnp.int32)
    batch_shape = offsets.shape[:-2]
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(batch_shape)) if batch_shape else 1
    n_isects = int(flatten_ids.shape[0])
    n_gauss = 1 if packed else max(int(opacities.shape[-1]), 1)
    if num_contributing_gaussians.size == 0:
        K = 0
    elif isinstance(num_contributing_gaussians, jax.core.Tracer):
        K = min(int(opacities.shape[-1]) if not packed else int(opacities.size), n_isects)
    else:
        K = int(jnp.max(num_contributing_gaussians))
    if (
        K == 0
        or n_imgs == 0
        or int(image_width) == 0
        or int(image_height) == 0
        or TH == 0
        or TW == 0
    ):
        return (
            jnp.zeros((*batch_shape, int(image_height), int(image_width), K), dtype=jnp.int32),
            jnp.zeros((*batch_shape, int(image_height), int(image_width), K), dtype=jnp.float32),
        )
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    m2d_s, con_s, opa_s = _safe_contrib_inputs(means2d, conics, opacities)
    _, _, ids, ws = _contrib_dense_pallas(
        m2d_s,
        con_s,
        opa_s,
        offsets.reshape(-1),
        fids_safe,
        n_images=n_imgs,
        width=int(image_width),
        height=int(image_height),
        tile_size=ts,
        tiles_x=TW,
        tiles_y=TH,
        n_isects=n_isects,
        n_gauss=n_gauss,
        k_cap=K,
        mode=1,
        modulo_n_gauss=not packed,
    )
    pixels = n_imgs * int(image_height) * int(image_width)
    return (
        ids[: pixels * K].reshape(*batch_shape, int(image_height), int(image_width), K),
        ws[: pixels * K].reshape(*batch_shape, int(image_height), int(image_width), K),
    )


def rasterize_top_contributing_gaussian_ids_pallas(
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_offsets: Array,
    flatten_ids: Array,
    num_depth_samples: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    """Pallas Mosaic GPU dense top-K contributing Gaussian IDs & weights in arrival order."""
    ts = int(tile_size)
    if ts <= 0 or ts > 16:
        raise ValueError(
            "rasterize_top_contributing_gaussian_ids_pallas requires 1 <= tile_size <= 16, "
            f"got {ts}"
        )
    offsets = jnp.asarray(tile_offsets, dtype=jnp.int32)
    batch_shape = offsets.shape[:-2]
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(batch_shape)) if batch_shape else 1
    n_isects = int(flatten_ids.shape[0])
    n_gauss = 1 if packed else max(int(opacities.shape[-1]), 1)
    S = int(num_depth_samples)
    if (
        S <= 0
        or n_imgs == 0
        or int(image_width) == 0
        or int(image_height) == 0
        or TH == 0
        or TW == 0
    ):
        return (
            jnp.zeros(
                (*batch_shape, int(image_height), int(image_width), max(S, 0)), dtype=jnp.int32
            ),
            jnp.zeros(
                (*batch_shape, int(image_height), int(image_width), max(S, 0)), dtype=jnp.float32
            ),
        )
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    m2d_s, con_s, opa_s = _safe_contrib_inputs(means2d, conics, opacities)
    _, _, ids, ws = _contrib_dense_pallas(
        m2d_s,
        con_s,
        opa_s,
        offsets.reshape(-1),
        fids_safe,
        n_images=n_imgs,
        width=int(image_width),
        height=int(image_height),
        tile_size=ts,
        tiles_x=TW,
        tiles_y=TH,
        n_isects=n_isects,
        n_gauss=n_gauss,
        k_cap=S,
        mode=2,
        modulo_n_gauss=not packed,
    )
    pixels = n_imgs * int(image_height) * int(image_width)
    return (
        ids[: pixels * S].reshape(*batch_shape, int(image_height), int(image_width), S),
        ws[: pixels * S].reshape(*batch_shape, int(image_height), int(image_width), S),
    )


def rasterize_num_contributing_gaussians_sparse_pallas(
    means2d: Array,
    conics: Array,
    opacities: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    """Pallas Mosaic GPU sparse-pixel count & alpha of contributing Gaussians."""
    del image_width, image_height, packed
    ts = int(tile_size)
    if ts <= 0 or ts > 16:
        raise ValueError(
            "rasterize_num_contributing_gaussians_sparse_pallas requires 1 <= tile_size <= 16, "
            f"got {ts}"
        )
    P = int(pixel_map.shape[0])
    AT = int(active_tiles.shape[0])
    if P == 0 or AT == 0:
        return jnp.zeros((P,), dtype=jnp.int32), jnp.zeros((P,), dtype=jnp.float32)
    n_isects = int(flatten_ids.shape[0])
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    m2d_s, con_s, opa_s = _safe_contrib_inputs(means2d, conics, opacities)
    tpm_u32, n_words_u32 = _tpm_to_u32(tile_pixel_mask)
    cnt, alp, _, _ = _contrib_sparse_pallas(
        m2d_s,
        con_s,
        opa_s,
        active_tiles.astype(jnp.int32).reshape(-1),
        tile_offsets.astype(jnp.int32).reshape(-1),
        fids_safe,
        tpm_u32,
        tile_pixel_cumsum.astype(jnp.int32).reshape(-1),
        pixel_map.astype(jnp.int32).reshape(-1),
        n_pix=P,
        n_at=AT,
        tile_size=ts,
        tiles_x=int(tile_width),
        tiles_y=int(tile_height),
        n_isects=n_isects,
        n_gauss=1,
        k_cap=0,
        mode=0,
        modulo_n_gauss=False,
        n_words_u32=n_words_u32,
    )
    return cnt[:P], alp[:P]


def rasterize_contributing_gaussian_ids_sparse_pallas(
    means2d: Array,
    conics: Array,
    opacities: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    num_contributing_gaussians: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    """Pallas Mosaic GPU sparse-pixel contributing Gaussian IDs and weights."""
    del image_width, image_height
    ts = int(tile_size)
    if ts <= 0 or ts > 16:
        raise ValueError(
            "rasterize_contributing_gaussian_ids_sparse_pallas requires 1 <= tile_size <= 16, "
            f"got {ts}"
        )
    P = int(pixel_map.shape[0])
    AT = int(active_tiles.shape[0])
    if P == 0:
        return jnp.zeros((0, 0), dtype=jnp.int32), jnp.zeros((0, 0), dtype=jnp.float32)
    n_isects = int(flatten_ids.shape[0])
    n_gauss = 1 if packed else max(int(opacities.shape[-1]), 1)
    if isinstance(num_contributing_gaussians, jax.core.Tracer):
        K = min(int(opacities.shape[-1]) if not packed else int(opacities.size), n_isects)
    else:
        K = int(jnp.max(num_contributing_gaussians))
    if K == 0 or AT == 0:
        return jnp.full((P, K), -1, dtype=jnp.int32), jnp.zeros((P, K), dtype=jnp.float32)
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    m2d_s, con_s, opa_s = _safe_contrib_inputs(means2d, conics, opacities)
    tpm_u32, n_words_u32 = _tpm_to_u32(tile_pixel_mask)
    _, _, ids, ws = _contrib_sparse_pallas(
        m2d_s,
        con_s,
        opa_s,
        active_tiles.astype(jnp.int32).reshape(-1),
        tile_offsets.astype(jnp.int32).reshape(-1),
        fids_safe,
        tpm_u32,
        tile_pixel_cumsum.astype(jnp.int32).reshape(-1),
        pixel_map.astype(jnp.int32).reshape(-1),
        n_pix=P,
        n_at=AT,
        tile_size=ts,
        tiles_x=int(tile_width),
        tiles_y=int(tile_height),
        n_isects=n_isects,
        n_gauss=n_gauss,
        k_cap=K,
        mode=1,
        modulo_n_gauss=not packed,
        n_words_u32=n_words_u32,
    )
    return ids[: P * K].reshape(P, K), ws[: P * K].reshape(P, K)


def rasterize_top_contributing_gaussian_ids_sparse_pallas(
    means2d: Array,
    conics: Array,
    opacities: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    num_depth_samples: int,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    """Pallas Mosaic GPU sparse-pixel top-K contributing Gaussian IDs & weights in arrival order."""
    del image_width, image_height
    ts = int(tile_size)
    if ts <= 0 or ts > 16:
        raise ValueError(
            "rasterize_top_contributing_gaussian_ids_sparse_pallas requires 1 <= tile_size <= 16, "
            f"got {ts}"
        )
    P = int(pixel_map.shape[0])
    S = int(num_depth_samples)
    AT = int(active_tiles.shape[0])
    if P == 0 or S <= 0:
        return jnp.zeros((P, max(S, 0)), dtype=jnp.int32), jnp.zeros(
            (P, max(S, 0)), dtype=jnp.float32
        )
    if AT == 0:
        return jnp.full((P, S), -1, dtype=jnp.int32), jnp.zeros((P, S), dtype=jnp.float32)
    n_isects = int(flatten_ids.shape[0])
    n_gauss = 1 if packed else max(int(opacities.shape[-1]), 1)
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    m2d_s, con_s, opa_s = _safe_contrib_inputs(means2d, conics, opacities)
    tpm_u32, n_words_u32 = _tpm_to_u32(tile_pixel_mask)
    _, _, ids, ws = _contrib_sparse_pallas(
        m2d_s,
        con_s,
        opa_s,
        active_tiles.astype(jnp.int32).reshape(-1),
        tile_offsets.astype(jnp.int32).reshape(-1),
        fids_safe,
        tpm_u32,
        tile_pixel_cumsum.astype(jnp.int32).reshape(-1),
        pixel_map.astype(jnp.int32).reshape(-1),
        n_pix=P,
        n_at=AT,
        tile_size=ts,
        tiles_x=int(tile_width),
        tiles_y=int(tile_height),
        n_isects=n_isects,
        n_gauss=n_gauss,
        k_cap=S,
        mode=2,
        modulo_n_gauss=not packed,
        n_words_u32=n_words_u32,
    )
    return ids[: P * S].reshape(P, S), ws[: P * S].reshape(P, S)


# ---------------------------------------------------------------------------
# 4. rasterize_to_indices_in_range[_2dgs] (2-pass GPU count + coalesced emit)
# ---------------------------------------------------------------------------


def _indices_in_range_pass_pallas(
    t_1d: Array,
    m2d_1d: Array,
    geom_1d: Array,
    opa_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    pix_off_1d: Array,
    *,
    range_start: int,
    range_end: int,
    n_images: int,
    width: int,
    height: int,
    tile_size: int,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    total_out: int,
    is_2dgs: bool,
    emit: bool,
) -> tuple[Array, Array, Array, Array]:
    pixels_per_tile = tile_size * tile_size
    num_threads = 1 if pixels_per_tile <= 128 else 2
    block_sz = 128 * num_threads
    batch_sz = 128 if (is_2dgs or emit) else block_sz
    total_tiles = n_images * tiles_x * tiles_y
    n_slots = total_tiles * pixels_per_tile
    c_n = max(n_slots, 1) if not emit else 1
    o_n = max(total_out, 1) if emit else 1

    def kernel(
        t_ref,
        m2d_ref,
        geom_ref,
        opa_ref,
        off_ref,
        fid_ref,
        poff_ref,
        ocnt_ref,
        og_ref,
        op_ref,
        oi_ref,
        s_gid_ref,
        s_base_ref,
        s_geom_ref,
        s_buf_ref,
    ):
        @plgpu.inline_mgpu(
            arg_types=(*(_REF_RO,) * 7, *(_REF_WO,) * 4, *(_REF_RW,) * 4),
            return_type=(),
        )
        def _run(
            ctx,
            tr,
            m2r,
            gr,
            opar,
            offr,
            fidr,
            poffr,
            ocntr,
            ogr,
            opr,
            oir,
            s_gid,
            s_base,
            s_geom,
            s_buf,
        ):
            del ctx
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()

            tid_idx = gpu_d.thread_id(gpu_d.Dimension.x)
            tile_idx = gpu_d.block_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid_idx)
            tile_global = arith.index_cast(i32, tile_idx)
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            lane_idx = arith.index_cast(idx_ty, lane_i32)

            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c8_i32 = arith.constant(i32, 8)
            c16_i32 = arith.constant(i32, 16)
            c17_i32 = arith.constant(i32, 17)
            c_bsz = arith.constant(i32, batch_sz)
            c_ts = arith.constant(i32, tile_size)
            c_ppt = arith.constant(i32, pixels_per_tile)
            c_tx = arith.constant(i32, tiles_x)
            c_nt = arith.constant(i32, tiles_x * tiles_y)
            c_tot = arith.constant(i32, total_tiles)
            c_nis = arith.constant(i32, n_isects)
            c_w = arith.constant(i32, width)
            c_h = arith.constant(i32, height)

            c0_f = arith.constant(f32, 0.0)
            c05_f = arith.constant(f32, 0.5)
            c1_f = arith.constant(f32, 1.0)
            c_nlog2e = arith.constant(f32, float(_NEG_LOG2E))
            c_max_a = arith.constant(f32, float(MAX_ALPHA))
            c_a_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_t_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))
            c_eps = arith.constant(f32, 1e-12)
            c_neps = arith.constant(f32, -1e-12)
            c_f2d = arith.constant(f32, float(FILTER_INV_SQUARE_2DGS))

            img_id = arith.divui(tile_global, c_nt)
            tile_local = arith.subi(tile_global, arith.muli(img_id, c_nt))
            ty = arith.divui(tile_local, c_tx)
            tx = arith.subi(tile_local, arith.muli(ty, c_tx))

            ly = arith.divui(tid_i32, c_ts)
            lx = arith.subi(tid_i32, arith.muli(ly, c_ts))
            px = arith.addi(arith.muli(tx, c_ts), lx)
            py = arith.addi(arith.muli(ty, c_ts), ly)
            in_tile = arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_ppt)
            in_img = arith.andi(
                in_tile,
                arith.andi(
                    arith.cmpi(arith.CmpIPredicate.slt, px, c_w),
                    arith.cmpi(arith.CmpIPredicate.slt, py, c_h),
                ),
            )
            pt_i32 = arith.addi(arith.muli(tile_global, c_ppt), tid_i32)
            pt_idx = arith.index_cast(idx_ty, pt_i32)
            pix_in_img = arith.addi(arith.muli(py, c_w), px)
            px_f = arith.addf(arith.sitofp(f32, px), c05_f)
            py_f = arith.addf(arith.sitofp(f32, py), c05_f)

            t_start = arith.minsi(arith.maxsi(memref_d.load(offr, [tile_idx]), c0_i32), c_nis)
            if_next = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, arith.addi(tile_global, c1_i32), c_tot),
                [i32],
                has_else=True,
            )
            with ir.InsertionPoint(if_next.then_block):
                scf.yield_(
                    [
                        memref_d.load(
                            offr, [arith.index_cast(idx_ty, arith.addi(tile_global, c1_i32))]
                        )
                    ]
                )
            with ir.InsertionPoint(if_next.else_block):
                scf.yield_([c_nis])
            t_end = arith.minsi(arith.maxsi(if_next.results[0], t_start), c_nis)
            b_start = arith.addi(t_start, arith.constant(i32, range_start * pixels_per_tile))
            b_end = arith.minsi(
                t_end, arith.addi(t_start, arith.constant(i32, range_end * pixels_per_tile))
            )

            if_in = scf.IfOp(in_img, [f32, i32], has_else=True)
            with ir.InsertionPoint(if_in.then_block):
                t_pos = arith.index_cast(
                    idx_ty, arith.addi(arith.muli(img_id, arith.muli(c_h, c_w)), pix_in_img)
                )
                t_v = memref_d.load(tr, [t_pos])
                p_v = memref_d.load(poffr, [pt_idx]) if emit else c0_i32
                scf.yield_([t_v, p_v])
            with ir.InsertionPoint(if_in.else_block):
                scf.yield_([c0_f, c0_i32])
            t0, pos0 = if_in.results[0], if_in.results[1]
            alive0 = arith.andi(in_img, arith.cmpf(arith.CmpFPredicate.OGT, t0, c_t_thr))

            def _eval_gauss(k_idx: ir.Value) -> tuple[ir.Value, ir.Value]:
                """Evaluate (valid_g, sigma) for SMEM slot ``k_idx``."""
                if is_2dgs:
                    rb = arith.muli(k_idx, arith.constant(idx_ty, 9))
                    r6 = memref_d.load(s_geom, [arith.addi(rb, arith.constant(idx_ty, 6))])
                    r7 = memref_d.load(s_geom, [arith.addi(rb, arith.constant(idx_ty, 7))])
                    r8 = memref_d.load(s_geom, [arith.addi(rb, arith.constant(idx_ty, 8))])
                    z2 = math_d.fma(r6, px_f, math_d.fma(r7, py_f, r8))
                    z2_ok = arith.ori(
                        arith.cmpf(arith.CmpFPredicate.OGT, z2, c_eps),
                        arith.cmpf(arith.CmpFPredicate.OLT, z2, c_neps),
                    )
                    if_z2 = scf.IfOp(z2_ok, [i1, f32], has_else=True)
                    with ir.InsertionPoint(if_z2.then_block):
                        r0 = memref_d.load(s_geom, [rb])
                        r1 = memref_d.load(s_geom, [arith.addi(rb, arith.constant(idx_ty, 1))])
                        r2 = memref_d.load(s_geom, [arith.addi(rb, arith.constant(idx_ty, 2))])
                        r3 = memref_d.load(s_geom, [arith.addi(rb, arith.constant(idx_ty, 3))])
                        r4 = memref_d.load(s_geom, [arith.addi(rb, arith.constant(idx_ty, 4))])
                        r5 = memref_d.load(s_geom, [arith.addi(rb, arith.constant(idx_ty, 5))])
                        z0 = math_d.fma(r0, px_f, math_d.fma(r1, py_f, r2))
                        z1 = math_d.fma(r3, px_f, math_d.fma(r4, py_f, r5))
                        inv_z = arith.divf(c1_f, z2)
                        u = arith.mulf(z0, inv_z)
                        v = arith.mulf(z1, inv_z)
                        gw3 = math_d.fma(u, u, arith.mulf(v, v))
                        mx_k = memref_d.load(s_base, [k_idx])
                        my_k = memref_d.load(
                            s_base, [arith.addi(arith.constant(idx_ty, batch_sz), k_idx)]
                        )
                        dx = arith.subf(mx_k, px_f)
                        dy = arith.subf(my_k, py_f)
                        gw2 = arith.mulf(c_f2d, math_d.fma(dx, dx, arith.mulf(dy, dy)))
                        gw = arith.select(arith.cmpf(arith.CmpFPredicate.OLT, gw3, gw2), gw3, gw2)
                        scf.yield_([c1_i1, arith.mulf(c05_f, gw)])
                    with ir.InsertionPoint(if_z2.else_block):
                        scf.yield_([c0_i1, c0_f])
                    return if_z2.results[0], if_z2.results[1]

                mx_k = memref_d.load(s_base, [k_idx])
                my_k = memref_d.load(s_base, [arith.addi(arith.constant(idx_ty, batch_sz), k_idx)])
                c0_k = memref_d.load(s_geom, [k_idx])
                c1_k = memref_d.load(s_geom, [arith.addi(arith.constant(idx_ty, batch_sz), k_idx)])
                c2_k = memref_d.load(
                    s_geom, [arith.addi(arith.constant(idx_ty, 2 * batch_sz), k_idx)]
                )
                dx = arith.subf(mx_k, px_f)
                dy = arith.subf(my_k, py_f)
                sigma = math_d.fma(
                    c05_f,
                    math_d.fma(c0_k, arith.mulf(dx, dx), arith.mulf(c2_k, arith.mulf(dy, dy))),
                    arith.mulf(c1_k, arith.mulf(dx, dy)),
                )
                return arith.cmpf(arith.CmpFPredicate.OGE, sigma, c0_f), sigma

            def _emit_warp_flush(mask_v: ir.Value, bufn_v: ir.Value, pos_v: ir.Value) -> None:
                """Coalesced warp-cooperative flush of buffered Gaussian indices from ``s_buf``."""
                wf = scf.WhileOp([i32], [mask_v])
                wfb = wf.before.blocks.append(i32)
                wfa = wf.after.blocks.append(i32)
                with ir.InsertionPoint(wfb):
                    scf.ConditionOp(
                        arith.cmpi(arith.CmpIPredicate.ne, wfb.arguments[0], c0_i32),
                        [wfb.arguments[0]],
                    )
                with ir.InsertionPoint(wfa):
                    m_cur = wfa.arguments[0]
                    t_lane = _ptx_clz(_ptx_brev(m_cur))
                    m_nxt = arith.andi(m_cur, arith.subi(m_cur, c1_i32))
                    n_t = _ptx_shfl_idx_i32(bufn_v, t_lane)
                    p_t = _ptx_shfl_idx_i32(pos_v, t_lane)
                    px_t = _ptx_shfl_idx_i32(pix_in_img, t_lane)
                    if_l = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, lane_i32, n_t))
                    with ir.InsertionPoint(if_l.then_block):
                        src_t = arith.addi(arith.shli(warp_i32, arith.constant(i32, 5)), t_lane)
                        s_slot = arith.addi(
                            arith.index_cast(idx_ty, arith.muli(src_t, c17_i32)), lane_idx
                        )
                        dst = arith.index_cast(idx_ty, arith.addi(p_t, lane_i32))
                        memref_d.store(memref_d.load(s_buf, [s_slot]), ogr, [dst])
                        memref_d.store(px_t, opr, [dst])
                        memref_d.store(img_id, oir, [dst])
                        scf.yield_([])
                    scf.yield_([m_nxt])

            if_work = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, b_start, b_end),
                [i32],
                has_else=True,
            )
            with ir.InsertionPoint(if_work.then_block):
                init_any = _ptx_bar_red_or_cta(alive0)
                if emit:
                    # State: [batch_start, block_active, alive, T, pos, buf_n]
                    out_tys = [i32, i1, i1, f32, i32, i32]
                    out_init = [b_start, init_any, alive0, t0, pos0, c0_i32]
                else:
                    # State: [batch_start, block_active, alive, T, cnt]
                    out_tys = [i32, i1, i1, f32, i32]
                    out_init = [b_start, init_any, alive0, t0, c0_i32]

                w_out = scf.WhileOp(out_tys, out_init)
                ob = w_out.before.blocks.append(*out_tys)
                oa = w_out.after.blocks.append(*out_tys)
                with ir.InsertionPoint(ob):
                    scf.ConditionOp(
                        arith.andi(
                            arith.cmpi(arith.CmpIPredicate.slt, ob.arguments[0], b_end),
                            ob.arguments[1],
                        ),
                        list(ob.arguments),
                    )
                with ir.InsertionPoint(oa):
                    bs = oa.arguments[0]
                    al_in = oa.arguments[2]
                    t_in = oa.arguments[3]
                    b_len = arith.minsi(c_bsz, arith.subi(b_end, bs))

                    # Cooperative SMEM load of Gaussian batch.
                    if_ld = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, b_len))
                    with ir.InsertionPoint(if_ld.then_block):
                        g_pos = arith.index_cast(idx_ty, arith.addi(bs, tid_i32))
                        g = memref_d.load(fidr, [g_pos])
                        memref_d.store(g, s_gid, [tid_idx])
                        if_g = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g, c0_i32))
                        with ir.InsertionPoint(if_g.then_block):
                            gi = arith.index_cast(idx_ty, g)
                            g2 = arith.muli(gi, arith.constant(idx_ty, 2))
                            memref_d.store(memref_d.load(m2r, [g2]), s_base, [tid_idx])
                            memref_d.store(
                                memref_d.load(m2r, [arith.addi(g2, arith.constant(idx_ty, 1))]),
                                s_base,
                                [arith.addi(arith.constant(idx_ty, batch_sz), tid_idx)],
                            )
                            memref_d.store(
                                memref_d.load(opar, [gi]),
                                s_base,
                                [arith.addi(arith.constant(idx_ty, 2 * batch_sz), tid_idx)],
                            )
                            if is_2dgs:
                                gb = arith.muli(gi, arith.constant(idx_ty, 9))
                                m00 = memref_d.load(gr, [gb])
                                m01 = memref_d.load(gr, [arith.addi(gb, arith.constant(idx_ty, 1))])
                                m02 = memref_d.load(gr, [arith.addi(gb, arith.constant(idx_ty, 2))])
                                m10 = memref_d.load(gr, [arith.addi(gb, arith.constant(idx_ty, 3))])
                                m11 = memref_d.load(gr, [arith.addi(gb, arith.constant(idx_ty, 4))])
                                m12 = memref_d.load(gr, [arith.addi(gb, arith.constant(idx_ty, 5))])
                                m20 = memref_d.load(gr, [arith.addi(gb, arith.constant(idx_ty, 6))])
                                m21 = memref_d.load(gr, [arith.addi(gb, arith.constant(idx_ty, 7))])
                                m22 = memref_d.load(gr, [arith.addi(gb, arith.constant(idx_ty, 8))])
                                rb = arith.muli(tid_idx, arith.constant(idx_ty, 9))
                                cofs = [
                                    arith.subf(arith.mulf(m22, m11), arith.mulf(m21, m12)),
                                    arith.subf(arith.mulf(m02, m21), arith.mulf(m01, m22)),
                                    arith.subf(arith.mulf(m01, m12), arith.mulf(m02, m11)),
                                    arith.subf(arith.mulf(m20, m12), arith.mulf(m22, m10)),
                                    arith.subf(arith.mulf(m00, m22), arith.mulf(m02, m20)),
                                    arith.subf(arith.mulf(m02, m10), arith.mulf(m00, m12)),
                                    arith.subf(arith.mulf(m21, m10), arith.mulf(m20, m11)),
                                    arith.subf(arith.mulf(m01, m20), arith.mulf(m00, m21)),
                                    arith.subf(arith.mulf(m00, m11), arith.mulf(m01, m10)),
                                ]
                                for r_i, cv in enumerate(cofs):
                                    memref_d.store(
                                        cv,
                                        s_geom,
                                        [
                                            rb
                                            if r_i == 0
                                            else arith.addi(rb, arith.constant(idx_ty, r_i))
                                        ],
                                    )
                            else:
                                g3 = arith.muli(gi, arith.constant(idx_ty, 3))
                                memref_d.store(memref_d.load(gr, [g3]), s_geom, [tid_idx])
                                memref_d.store(
                                    memref_d.load(gr, [arith.addi(g3, arith.constant(idx_ty, 1))]),
                                    s_geom,
                                    [arith.addi(arith.constant(idx_ty, batch_sz), tid_idx)],
                                )
                                memref_d.store(
                                    memref_d.load(gr, [arith.addi(g3, arith.constant(idx_ty, 2))]),
                                    s_geom,
                                    [arith.addi(arith.constant(idx_ty, 2 * batch_sz), tid_idx)],
                                )
                            scf.yield_([])
                        scf.yield_([])
                    gpu_d.barrier()

                    if emit:
                        pos_in = oa.arguments[4]
                        bufn_in = oa.arguments[5]
                        # Warp-convergent k loop so buffered coalesced flushes run safely.
                        k_tys = [i32, i1, f32, i32, i32]
                        w_k = scf.WhileOp(k_tys, [c0_i32, al_in, t_in, pos_in, bufn_in])
                        kb = w_k.before.blocks.append(*k_tys)
                        ka = w_k.after.blocks.append(*k_tys)
                        with ir.InsertionPoint(kb):
                            scf.ConditionOp(
                                arith.cmpi(arith.CmpIPredicate.slt, kb.arguments[0], b_len),
                                list(kb.arguments),
                            )
                        with ir.InsertionPoint(ka):
                            k_i32, cur_al, cur_t, cur_pos, cur_bn = ka.arguments
                            k_idx = arith.index_cast(idx_ty, k_i32)
                            if_al = scf.IfOp(cur_al, [i1, f32, i32], has_else=True)
                            with ir.InsertionPoint(if_al.then_block):
                                gk = memref_d.load(s_gid, [k_idx])
                                if_g = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.sge, gk, c0_i32),
                                    [i1, f32, i32],
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_g.then_block):
                                    vg, sig = _eval_gauss(k_idx)
                                    if_vg = scf.IfOp(vg, [i1, f32, i32], has_else=True)
                                    with ir.InsertionPoint(if_vg.then_block):
                                        op_k = memref_d.load(
                                            s_base,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 2 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        raw_a = arith.mulf(
                                            op_k, _ptx_ex2_approx(arith.mulf(c_nlog2e, sig))
                                        )
                                        alpha = arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OLT, raw_a, c_max_a),
                                            raw_a,
                                            c_max_a,
                                        )
                                        if_a = scf.IfOp(
                                            arith.cmpf(arith.CmpFPredicate.OGE, alpha, c_a_thr),
                                            [i1, f32, i32],
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_a.then_block):
                                            next_t = arith.mulf(cur_t, arith.subf(c1_f, alpha))
                                            if_kp = scf.IfOp(
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OGT, next_t, c_t_thr
                                                ),
                                                [i1, f32, i32],
                                                has_else=True,
                                            )
                                            with ir.InsertionPoint(if_kp.then_block):
                                                bslot = arith.index_cast(
                                                    idx_ty,
                                                    arith.addi(
                                                        arith.muli(tid_i32, c17_i32), cur_bn
                                                    ),
                                                )
                                                memref_d.store(gk, s_buf, [bslot])
                                                scf.yield_(
                                                    [c1_i1, next_t, arith.addi(cur_bn, c1_i32)]
                                                )
                                            with ir.InsertionPoint(if_kp.else_block):
                                                scf.yield_([c0_i1, cur_t, cur_bn])
                                            scf.yield_(list(if_kp.results))
                                        with ir.InsertionPoint(if_a.else_block):
                                            scf.yield_([c1_i1, cur_t, cur_bn])
                                        scf.yield_(list(if_a.results))
                                    with ir.InsertionPoint(if_vg.else_block):
                                        scf.yield_([c1_i1, cur_t, cur_bn])
                                    scf.yield_(list(if_vg.results))
                                with ir.InsertionPoint(if_g.else_block):
                                    scf.yield_([c1_i1, cur_t, cur_bn])
                                scf.yield_(list(if_g.results))
                            with ir.InsertionPoint(if_al.else_block):
                                scf.yield_([c0_i1, cur_t, cur_bn])

                            nxt_al, nxt_t, nxt_bn = (
                                if_al.results[0],
                                if_al.results[1],
                                if_al.results[2],
                            )
                            need_flush = _ptx_vote_any(
                                arith.cmpi(arith.CmpIPredicate.eq, nxt_bn, c16_i32)
                            )
                            if_fl = scf.IfOp(need_flush, [i32, i32], has_else=True)
                            with ir.InsertionPoint(if_fl.then_block):
                                ge8 = arith.cmpi(arith.CmpIPredicate.sge, nxt_bn, c8_i32)
                                fmask = _ptx_vote_ballot(ge8)
                                _emit_warp_flush(fmask, nxt_bn, cur_pos)
                                _ptx_bar_warp_sync()
                                p_new = arith.select(ge8, arith.addi(cur_pos, nxt_bn), cur_pos)
                                bn_new = arith.select(ge8, c0_i32, nxt_bn)
                                scf.yield_([p_new, bn_new])
                            with ir.InsertionPoint(if_fl.else_block):
                                scf.yield_([cur_pos, nxt_bn])
                            scf.yield_(
                                [
                                    arith.addi(k_i32, c1_i32),
                                    nxt_al,
                                    nxt_t,
                                    if_fl.results[0],
                                    if_fl.results[1],
                                ]
                            )

                        next_any = _ptx_bar_red_or_cta(w_k.results[1])
                        scf.yield_(
                            [
                                arith.addi(bs, c_bsz),
                                next_any,
                                w_k.results[1],
                                w_k.results[2],
                                w_k.results[3],
                                w_k.results[4],
                            ]
                        )
                    else:
                        cnt_in = oa.arguments[4]
                        if_al = scf.IfOp(al_in, [i1, f32, i32], has_else=True)
                        with ir.InsertionPoint(if_al.then_block):
                            k_tys = [i32, i1, f32, i32]
                            w_k = scf.WhileOp(k_tys, [c0_i32, c1_i1, t_in, cnt_in])
                            kb = w_k.before.blocks.append(*k_tys)
                            ka = w_k.after.blocks.append(*k_tys)
                            with ir.InsertionPoint(kb):
                                scf.ConditionOp(
                                    arith.andi(
                                        arith.cmpi(arith.CmpIPredicate.slt, kb.arguments[0], b_len),
                                        kb.arguments[1],
                                    ),
                                    list(kb.arguments),
                                )
                            with ir.InsertionPoint(ka):
                                k_i32, _, cur_t, cur_c = ka.arguments
                                k_idx = arith.index_cast(idx_ty, k_i32)
                                gk = memref_d.load(s_gid, [k_idx])
                                if_g = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.sge, gk, c0_i32),
                                    [i1, f32, i32],
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_g.then_block):
                                    vg, sig = _eval_gauss(k_idx)
                                    if_vg = scf.IfOp(vg, [i1, f32, i32], has_else=True)
                                    with ir.InsertionPoint(if_vg.then_block):
                                        op_k = memref_d.load(
                                            s_base,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 2 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        raw_a = arith.mulf(
                                            op_k, _ptx_ex2_approx(arith.mulf(c_nlog2e, sig))
                                        )
                                        alpha = arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OLT, raw_a, c_max_a),
                                            raw_a,
                                            c_max_a,
                                        )
                                        if_a = scf.IfOp(
                                            arith.cmpf(arith.CmpFPredicate.OGE, alpha, c_a_thr),
                                            [i1, f32, i32],
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_a.then_block):
                                            next_t = arith.mulf(cur_t, arith.subf(c1_f, alpha))
                                            if_kp = scf.IfOp(
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OGT, next_t, c_t_thr
                                                ),
                                                [i1, f32, i32],
                                                has_else=True,
                                            )
                                            with ir.InsertionPoint(if_kp.then_block):
                                                scf.yield_(
                                                    [c1_i1, next_t, arith.addi(cur_c, c1_i32)]
                                                )
                                            with ir.InsertionPoint(if_kp.else_block):
                                                scf.yield_([c0_i1, cur_t, cur_c])
                                            scf.yield_(list(if_kp.results))
                                        with ir.InsertionPoint(if_a.else_block):
                                            scf.yield_([c1_i1, cur_t, cur_c])
                                        scf.yield_(list(if_a.results))
                                    with ir.InsertionPoint(if_vg.else_block):
                                        scf.yield_([c1_i1, cur_t, cur_c])
                                    scf.yield_(list(if_vg.results))
                                with ir.InsertionPoint(if_g.else_block):
                                    scf.yield_([c1_i1, cur_t, cur_c])
                                scf.yield_([arith.addi(k_i32, c1_i32), *list(if_g.results)])
                            scf.yield_(list(w_k.results[1:]))
                        with ir.InsertionPoint(if_al.else_block):
                            scf.yield_([c0_i1, t_in, cnt_in])

                        next_any = _ptx_bar_red_or_cta(if_al.results[0])
                        scf.yield_(
                            [
                                arith.addi(bs, c_bsz),
                                next_any,
                                if_al.results[0],
                                if_al.results[1],
                                if_al.results[2],
                            ]
                        )

                if emit:
                    # Final coalesced flush of any remaining buffered indices.
                    rem_pos = w_out.results[4]
                    rem_bn = w_out.results[5]
                    fmask_end = _ptx_vote_ballot(
                        arith.cmpi(arith.CmpIPredicate.sgt, rem_bn, c0_i32)
                    )
                    _emit_warp_flush(fmask_end, rem_bn, rem_pos)
                    scf.yield_([c0_i32])
                else:
                    scf.yield_([w_out.results[4]])
            with ir.InsertionPoint(if_work.else_block):
                scf.yield_([c0_i32])

            if not emit:
                if_st = scf.IfOp(in_tile)
                with ir.InsertionPoint(if_st.then_block):
                    memref_d.store(if_work.results[0], ocntr, [pt_idx])
                    scf.yield_([])

        _run(
            t_ref,
            m2d_ref,
            geom_ref,
            opa_ref,
            off_ref,
            fid_ref,
            poff_ref,
            ocnt_ref,
            og_ref,
            op_ref,
            oi_ref,
            s_gid_ref,
            s_base_ref,
            s_geom_ref,
            s_buf_ref,
        )

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((c_n,), jnp.int32),
            jax.ShapeDtypeStruct((o_n,), jnp.int32),
            jax.ShapeDtypeStruct((o_n,), jnp.int32),
            jax.ShapeDtypeStruct((o_n,), jnp.int32),
        ),
        grid=(total_tiles,),
        scratch_types=(
            plgpu.SMEM((batch_sz,), jnp.int32),
            plgpu.SMEM((3 * batch_sz,), jnp.float32),
            plgpu.SMEM((batch_sz * 9 if is_2dgs else 3 * batch_sz,), jnp.float32),
            plgpu.SMEM((block_sz * 17 if emit else 1,), jnp.int32),
        ),
        num_threads=num_threads,
        compiler_params=_NO_REDUCE,
        pdl_wait=True,
        pdl_launch=True,
    )(t_1d, m2d_1d, geom_1d, opa_1d, off_1d, fid_1d, pix_off_1d)


def _rasterize_to_indices_in_range_pallas_impl(
    range_start: int,
    range_end: int,
    transmittances: Array,
    means2d: Array,
    geom: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    *,
    is_2dgs: bool,
) -> tuple[Array, Array, Array]:
    ts = int(tile_size)
    if ts <= 0 or ts > 16:
        raise ValueError(
            f"rasterize_to_indices_in_range_pallas requires 1 <= tile_size <= 16, got {ts}"
        )
    offsets = jnp.asarray(isect_offsets, dtype=jnp.int32)
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(offsets.shape[:-2])) if offsets.ndim > 2 else 1
    n_isects = int(flatten_ids.shape[0])
    if (
        n_imgs == 0
        or int(image_width) == 0
        or int(image_height) == 0
        or TH == 0
        or TW == 0
        or n_isects == 0
        or range_end <= range_start
        or int(opacities.size) == 0
    ):
        z = jnp.zeros((0,), dtype=jnp.int32)
        return z, z, z

    # A tile holds at most n_isects intersections, so batches from ceil(n_isects / ts**2) on
    # are empty. Clamping to that bound leaves the result unchanged and keeps the kernel's
    # int32 constants range * ts**2 from wrapping for huge ranges such as 2**30 or 10**10.
    max_batches = -(-n_isects // (ts * ts))
    range_start = min(int(range_start), max_batches)
    range_end = min(int(range_end), max_batches)

    t_f = jnp.asarray(transmittances, dtype=jnp.float32).reshape(-1)
    m_f = jnp.asarray(means2d, dtype=jnp.float32).reshape(-1)
    g_f = jnp.asarray(geom, dtype=jnp.float32).reshape(-1)
    o_f = jnp.asarray(opacities, dtype=jnp.float32).reshape(-1)
    off_f = offsets.reshape(-1)
    fids_f = jnp.asarray(flatten_ids, dtype=jnp.int32).reshape(-1)
    d_i32 = jnp.zeros((1,), dtype=jnp.int32)

    counts = _indices_in_range_pass_pallas(
        t_f,
        m_f,
        g_f,
        o_f,
        off_f,
        fids_f,
        d_i32,
        range_start=int(range_start),
        range_end=int(range_end),
        n_images=n_imgs,
        width=int(image_width),
        height=int(image_height),
        tile_size=ts,
        tiles_x=TW,
        tiles_y=TH,
        n_isects=n_isects,
        total_out=0,
        is_2dgs=is_2dgs,
        emit=False,
    )[0]
    n_slots = n_imgs * TH * TW * ts * ts
    counts = counts[:n_slots]
    cum = jnp.cumsum(counts, dtype=jnp.int32)
    if isinstance(cum, jax.core.Tracer):
        raise ValueError(
            "rasterize_to_indices_in_range has a data-dependent output shape and cannot be traced inside jax.jit"
        )
    total = int(cum[-1])
    if total == 0:
        z = jnp.zeros((0,), dtype=jnp.int32)
        return z, z, z
    pix_offsets = cum - counts
    alloc_out = _bucket_pairs(total)
    _, out_g, out_p, out_i = _indices_in_range_pass_pallas(
        t_f,
        m_f,
        g_f,
        o_f,
        off_f,
        fids_f,
        pix_offsets,
        range_start=int(range_start),
        range_end=int(range_end),
        n_images=n_imgs,
        width=int(image_width),
        height=int(image_height),
        tile_size=ts,
        tiles_x=TW,
        tiles_y=TH,
        n_isects=n_isects,
        total_out=alloc_out,
        is_2dgs=is_2dgs,
        emit=True,
    )
    return out_g[:total], out_p[:total], out_i[:total]


def rasterize_to_indices_in_range_pallas(
    range_start: int,
    range_end: int,
    transmittances: Array,
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
) -> tuple[Array, Array, Array]:
    """Pallas Mosaic GPU 3DGS contributing ``(gaussian_ids, pixel_ids, image_ids)`` in batch range."""
    return _rasterize_to_indices_in_range_pallas_impl(
        range_start,
        range_end,
        transmittances,
        means2d,
        conics,
        opacities,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
        is_2dgs=False,
    )


def rasterize_to_indices_in_range_2dgs_pallas(
    range_start: int,
    range_end: int,
    transmittances: Array,
    means2d: Array,
    ray_transforms: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
) -> tuple[Array, Array, Array]:
    """Pallas Mosaic GPU 2DGS contributing ``(gaussian_ids, pixel_ids, image_ids)`` in batch range."""
    return _rasterize_to_indices_in_range_pallas_impl(
        range_start,
        range_end,
        transmittances,
        means2d,
        ray_transforms,
        opacities,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
        is_2dgs=True,
    )


__all__ = [
    "isect_tiles_sparse_pallas",
    "rasterize_contributing_gaussian_ids_pallas",
    "rasterize_contributing_gaussian_ids_sparse_pallas",
    "rasterize_num_contributing_gaussians_pallas",
    "rasterize_num_contributing_gaussians_sparse_pallas",
    "rasterize_to_indices_in_range_2dgs_pallas",
    "rasterize_to_indices_in_range_pallas",
    "rasterize_to_pixels_sparse_pallas",
    "rasterize_top_contributing_gaussian_ids_pallas",
    "rasterize_top_contributing_gaussian_ids_sparse_pallas",
]
