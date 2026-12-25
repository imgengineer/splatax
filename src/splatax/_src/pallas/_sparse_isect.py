# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU sparse active-tile intersection kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import (
    cdiv,
    mosaic_gpu as plgpu,
)
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    gpu as gpu_d,
    math as math_d,
    memref as memref_d,
    scf,
)

from ..kernel_utils import _bucket_pairs, _check_isects, _isect_end_offsets
from ._isect_compact import _fill_tail_pallas, _gather_scan_counts_pallas
from ._mgpu import mgpu_call
from ._mgpu_mem import _REF_RO, _REF_WO
from .isect import isect_offset_encode_pallas
from .pair_sort import _radix_sort_pairs_pallas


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
        grid=(cdiv(m_count, block),),
        num_threads=2,
        uninit_outputs=True,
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
        grid=(cdiv(m_count, block),),
        num_threads=2,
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
        cum_ord = _isect_end_offsets(counts_ord, at)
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
        total = _check_isects(int(pair_count))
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
