"""Pallas Mosaic GPU tile intersection (AABB + AccuTile), depth-first sort & offset encode."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.experimental import pallas as pl
from jax.experimental.mosaic import gpu as mgpu
from jax.experimental.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, scf
from jaxlib.mlir.dialects import gpu as gpu_d
from jaxlib.mlir.dialects import memref as memref_d

from .._constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND, bits_for_count
from ._mgpu import (
    mgpu_any_cta,
    mgpu_arange,
    mgpu_call,
    mgpu_ceil,
    mgpu_floor,
    mgpu_full,
    mgpu_load,
    mgpu_program_id,
    mgpu_store,
    mgpu_zeros,
)


def _bucket_pairs(n: int) -> int:
    if n <= 1024:
        return 1024
    bit = 1 << (n - 1).bit_length()
    half = (bit >> 1) + (bit >> 2)
    return half if n <= half else bit


def _accutile_chord(px, py, a, b, c, disc, t, is_y, coord):
    pu = jnp.where(is_y, py, px)
    pv = jnp.where(is_y, px, py)
    coeff = jnp.where(is_y, a, c)
    delta = coord - pu
    rad = jnp.maximum(disc * delta * delta + t * coeff, jnp.float32(0.0))
    root = jnp.sqrt(rad)
    mid = -b * delta
    safe_coeff = jnp.where(coeff != 0.0, coeff, jnp.float32(1.0))
    return (mid - root) / safe_coeff + pv, (mid + root) / safe_coeff + pv


def _accutile_setup(mx, my, a, b, c, opa, tile_size: int, tile_width: int, tile_height: int):
    """Vectorized AccuTile ellipse bounding-box and scan-axis setup."""
    disc = b * b - a * c
    valid = (disc < 0.0) & (a > 0.0) & (c > 0.0) & (opa >= jnp.float32(ALPHA_THRESHOLD))
    safe_opa = jnp.where(valid, opa, jnp.float32(1.0))
    t = jnp.minimum(
        jnp.float32(GAUSSIAN_EXTEND * GAUSSIAN_EXTEND),
        jnp.float32(2.0) * jnp.log(safe_opa / jnp.float32(ALPHA_THRESHOLD)),
    )
    valid = valid & (t > 0.0)
    safe_disc = jnp.where(valid, disc, jnp.float32(-1.0))
    safe_a = jnp.where(valid, a, jnp.float32(1.0))
    safe_c = jnp.where(valid, c, jnp.float32(1.0))

    px = mx - jnp.float32(0.5)
    py = my - jnp.float32(0.5)
    x_ext = jnp.sqrt(jnp.maximum(-t * safe_c / safe_disc, jnp.float32(0.0)))
    y_ext = jnp.sqrt(jnp.maximum(-t * safe_a / safe_disc, jnp.float32(0.0)))
    xmin, xmax = px - x_ext, px + x_ext
    ymin, ymax = py - y_ext, py + y_ext

    inv_ts = jnp.float32(1.0 / tile_size)
    x0 = jnp.clip(mgpu_floor(xmin * inv_ts).astype(jnp.int32), 0, tile_width)
    x1 = jnp.clip(
        mgpu_floor((xmax + jnp.float32(tile_size)) * inv_ts).astype(jnp.int32), 0, tile_width
    )
    y0 = jnp.clip(mgpu_floor(ymin * inv_ts).astype(jnp.int32), 0, tile_height)
    y1 = jnp.clip(
        mgpu_floor((ymax + jnp.float32(tile_size)) * inv_ts).astype(jnp.int32), 0, tile_height
    )
    valid = valid & (x1 > x0) & (y1 > y0)

    argmin_x = py + b * x_ext / safe_c
    argmax_x = py - b * x_ext / safe_c
    argmin_y = px + b * y_ext / safe_a
    argmax_y = px - b * y_ext / safe_a
    is_y = (y1 - y0) < (x1 - x0)

    u0 = jnp.where(is_y, y0, x0)
    u1 = jnp.where(is_y, y1, x1)
    v0 = jnp.where(is_y, x0, y0)
    v1 = jnp.where(is_y, x1, y1)
    bu_min = jnp.where(is_y, ymin, xmin)
    bu_max = jnp.where(is_y, ymax, xmax)
    bv_min = jnp.where(is_y, xmin, ymin)
    bv_max = jnp.where(is_y, xmax, ymax)
    arg_min = jnp.where(is_y, argmin_x, argmin_y)
    arg_max = jnp.where(is_y, argmax_x, argmax_y)
    return (
        valid,
        px,
        py,
        safe_a,
        b,
        safe_c,
        safe_disc,
        t,
        is_y,
        u0,
        u1,
        v0,
        v1,
        bu_min,
        bu_max,
        bv_min,
        bv_max,
        arg_min,
        arg_max,
    )


def _count_tiles_pallas(
    m2d_1d: Array,
    rad_1d: Array,
    con_1d: Array,
    opa_1d: Array,
    *,
    n_entries: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    use_accutile: bool,
) -> Array:
    block = 128

    def kernel(m2d_ref, rad_ref, con_ref, opa_ref, out_ref):
        pid = mgpu_program_id(0)
        offs = pid * jnp.int32(block) + mgpu_arange(block, jnp.int32)
        in_b = offs < jnp.int32(n_entries)
        rx = mgpu_load(rad_ref, offs * jnp.int32(2), mask=in_b, other=jnp.int32(0))
        ry = mgpu_load(rad_ref, offs * jnp.int32(2) + jnp.int32(1), mask=in_b, other=jnp.int32(0))
        vis = in_b & (rx > 0) & (ry > 0)
        mx = mgpu_load(m2d_ref, offs * jnp.int32(2), mask=vis, other=jnp.float32(0.0))
        my = mgpu_load(
            m2d_ref, offs * jnp.int32(2) + jnp.int32(1), mask=vis, other=jnp.float32(0.0)
        )

        if use_accutile:
            a = mgpu_load(con_ref, offs * jnp.int32(3), mask=vis, other=jnp.float32(0.0))
            b = mgpu_load(
                con_ref, offs * jnp.int32(3) + jnp.int32(1), mask=vis, other=jnp.float32(0.0)
            )
            c = mgpu_load(
                con_ref, offs * jnp.int32(3) + jnp.int32(2), mask=vis, other=jnp.float32(0.0)
            )
            opa = mgpu_load(opa_ref, offs, mask=vis, other=jnp.float32(0.0))
            (
                valid,
                px,
                py,
                sa,
                sb,
                sc,
                sdisc,
                t,
                is_y,
                u0,
                u1,
                v0,
                v1,
                bu_min,
                bu_max,
                bv_min,
                bv_max,
                arg_min,
                arg_max,
            ) = _accutile_setup(mx, my, a, b, c, opa, tile_size, tile_width, tile_height)
            valid = valid & vis
            line0 = (u0 * jnp.int32(tile_size)).astype(jnp.float32)
            in_ch0 = valid & (bu_min <= line0) & (line0 <= bu_max)
            cmin0, cmax0 = _accutile_chord(px, py, sa, sb, sc, sdisc, t, is_y, line0)
            lmin0 = jnp.where(in_ch0, cmin0, bv_max)
            lmax0 = jnp.where(in_ch0, cmax0, bv_min)
            inv_ts = jnp.float32(1.0 / tile_size)

            def cond(carry):
                u, _, _, _, _ = carry
                return mgpu_any_cta(valid & (u < u1))

            def body(carry):
                u, line, lmin, lmax, cnt = carry
                act = valid & (u < u1)
                next_line = line + jnp.float32(tile_size)
                in_ch = act & (bu_min <= next_line) & (next_line <= bu_max)
                cmin, cmax = _accutile_chord(px, py, sa, sb, sc, sdisc, t, is_y, next_line)
                umin = jnp.where(in_ch, cmin, bv_max)
                umax = jnp.where(in_ch, cmax, bv_min)
                emin = jnp.minimum(lmin, umin)
                emax = jnp.maximum(lmax, umax)
                emin = jnp.where((line <= arg_min) & (arg_min < next_line), bv_min, emin)
                emax = jnp.where((line <= arg_max) & (arg_max < next_line), bv_max, emax)
                first = jnp.clip(mgpu_floor(emin * inv_ts).astype(jnp.int32), v0, v1)
                end = jnp.clip(
                    (mgpu_floor(emax * inv_ts) + jnp.float32(1.0)).astype(jnp.int32), v0, v1
                )
                span = jnp.maximum(end - first, jnp.int32(0))
                cnt = jnp.where(act, cnt + span, cnt)
                return (
                    jnp.where(act, u + jnp.int32(1), u),
                    jnp.where(act, next_line, line),
                    jnp.where(act, umin, lmin),
                    jnp.where(act, umax, lmax),
                    cnt,
                )

            _, _, _, _, cnt = lax.while_loop(
                cond, body, (u0, line0, lmin0, lmax0, mgpu_zeros(block, jnp.int32))
            )
            mgpu_store(out_ref, offs, cnt, mask=in_b)
        else:
            inv_ts = jnp.float32(1.0 / tile_size)
            rx_f = rx.astype(jnp.float32)
            ry_f = ry.astype(jnp.float32)
            x0 = jnp.clip(mgpu_floor((mx - rx_f) * inv_ts).astype(jnp.int32), 0, tile_width)
            x1 = jnp.clip(mgpu_ceil((mx + rx_f) * inv_ts).astype(jnp.int32), 0, tile_width)
            y0 = jnp.clip(mgpu_floor((my - ry_f) * inv_ts).astype(jnp.int32), 0, tile_height)
            y1 = jnp.clip(mgpu_ceil((my + ry_f) * inv_ts).astype(jnp.int32), 0, tile_height)
            cnt = jnp.where(vis & (x1 > x0) & (y1 > y0), (x1 - x0) * (y1 - y0), jnp.int32(0))
            mgpu_store(out_ref, offs, cnt, mask=in_b)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_entries,), jnp.int32),
        grid=(pl.cdiv(n_entries, block),),
    )(m2d_1d, rad_1d, con_1d, opa_1d)


def _emit_tiles_pallas(
    m2d_1d: Array,
    rad_1d: Array,
    con_1d: Array,
    opa_1d: Array,
    img_1d: Array,
    order: Array,
    counts_ord: Array,
    end_offsets_ord: Array,
    *,
    n_entries: int,
    n_gauss_per_img: int,
    packed: bool,
    ordered: bool,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tile_n_bits: int,
    max_pairs: int,
    use_accutile: bool,
) -> tuple[Array, Array]:
    block = 128

    def kernel(
        m2d_ref,
        rad_ref,
        con_ref,
        opa_ref,
        img_ref,
        ord_ref,
        cnt_ref,
        end_ref,
        out_keys_ref,
        out_fids_ref,
    ):
        pid = mgpu_program_id(0)
        j = pid * jnp.int32(block) + mgpu_arange(block, jnp.int32)
        in_b = j < jnp.int32(n_entries)
        cnt = mgpu_load(cnt_ref, j, mask=in_b, other=jnp.int32(0))
        has_work = in_b & (cnt > 0)
        end_off = mgpu_load(end_ref, j, mask=has_work, other=jnp.int32(0))
        base_slot = end_off - cnt

        if ordered:
            flat_id = mgpu_load(ord_ref, j, mask=has_work, other=jnp.int32(0))
        else:
            flat_id = j
        if packed:
            img_id = mgpu_load(img_ref, flat_id, mask=has_work, other=jnp.int32(0))
        else:
            img_id = flat_id // jnp.int32(n_gauss_per_img)
        prefix = img_id.astype(jnp.uint32) << jnp.uint32(tile_n_bits)

        mx = mgpu_load(m2d_ref, flat_id * jnp.int32(2), mask=has_work, other=jnp.float32(0.0))
        my = mgpu_load(
            m2d_ref, flat_id * jnp.int32(2) + jnp.int32(1), mask=has_work, other=jnp.float32(0.0)
        )

        if use_accutile:
            a = mgpu_load(con_ref, flat_id * jnp.int32(3), mask=has_work, other=jnp.float32(0.0))
            b = mgpu_load(
                con_ref,
                flat_id * jnp.int32(3) + jnp.int32(1),
                mask=has_work,
                other=jnp.float32(0.0),
            )
            c = mgpu_load(
                con_ref,
                flat_id * jnp.int32(3) + jnp.int32(2),
                mask=has_work,
                other=jnp.float32(0.0),
            )
            opa = mgpu_load(opa_ref, flat_id, mask=has_work, other=jnp.float32(0.0))
            (
                valid,
                px,
                py,
                sa,
                sb,
                sc,
                sdisc,
                t,
                is_y,
                u0,
                u1,
                v0,
                v1,
                bu_min,
                bu_max,
                bv_min,
                bv_max,
                arg_min,
                arg_max,
            ) = _accutile_setup(mx, my, a, b, c, opa, tile_size, tile_width, tile_height)
            valid = valid & has_work
            line0 = (u0 * jnp.int32(tile_size)).astype(jnp.float32)
            in_ch0 = valid & (bu_min <= line0) & (line0 <= bu_max)
            cmin0, cmax0 = _accutile_chord(px, py, sa, sb, sc, sdisc, t, is_y, line0)
            lmin0 = jnp.where(in_ch0, cmin0, bv_max)
            lmax0 = jnp.where(in_ch0, cmax0, bv_min)
            inv_ts = jnp.float32(1.0 / tile_size)

            def u_cond(carry):
                u, _, _, _, _ = carry
                return mgpu_any_cta(valid & (u < u1))

            def u_body(carry):
                u, line, lmin, lmax, slot = carry
                act = valid & (u < u1)
                next_line = line + jnp.float32(tile_size)
                in_ch = act & (bu_min <= next_line) & (next_line <= bu_max)
                cmin, cmax = _accutile_chord(px, py, sa, sb, sc, sdisc, t, is_y, next_line)
                umin = jnp.where(in_ch, cmin, bv_max)
                umax = jnp.where(in_ch, cmax, bv_min)
                emin = jnp.minimum(lmin, umin)
                emax = jnp.maximum(lmax, umax)
                emin = jnp.where((line <= arg_min) & (arg_min < next_line), bv_min, emin)
                emax = jnp.where((line <= arg_max) & (arg_max < next_line), bv_max, emax)
                first = jnp.clip(mgpu_floor(emin * inv_ts).astype(jnp.int32), v0, v1)
                end = jnp.clip(
                    (mgpu_floor(emax * inv_ts) + jnp.float32(1.0)).astype(jnp.int32), v0, v1
                )

                def v_cond(v_carry):
                    v, _ = v_carry
                    return mgpu_any_cta(act & (v < end))

                def v_body(v_carry):
                    v, sl = v_carry
                    emit = act & (v < end)
                    can_write = emit & (sl < jnp.int32(max_pairs))
                    tid = jnp.where(
                        is_y, u * jnp.int32(tile_width) + v, v * jnp.int32(tile_width) + u
                    )
                    key = prefix | tid.astype(jnp.uint32)
                    mgpu_store(out_keys_ref, sl, key, mask=can_write)
                    mgpu_store(out_fids_ref, sl, flat_id, mask=can_write)
                    return (
                        jnp.where(emit, v + jnp.int32(1), v),
                        jnp.where(emit, sl + jnp.int32(1), sl),
                    )

                _, slot_n = lax.while_loop(v_cond, v_body, (first, slot))
                return (
                    jnp.where(act, u + jnp.int32(1), u),
                    jnp.where(act, next_line, line),
                    jnp.where(act, umin, lmin),
                    jnp.where(act, umax, lmax),
                    slot_n,
                )

            lax.while_loop(u_cond, u_body, (u0, line0, lmin0, lmax0, base_slot))
        else:
            inv_ts = jnp.float32(1.0 / tile_size)
            rx = mgpu_load(
                rad_ref, flat_id * jnp.int32(2), mask=has_work, other=jnp.int32(0)
            ).astype(jnp.float32)
            ry = mgpu_load(
                rad_ref, flat_id * jnp.int32(2) + jnp.int32(1), mask=has_work, other=jnp.int32(0)
            ).astype(jnp.float32)
            x0 = jnp.clip(mgpu_floor((mx - rx) * inv_ts).astype(jnp.int32), 0, tile_width)
            x1 = jnp.clip(mgpu_ceil((mx + rx) * inv_ts).astype(jnp.int32), 0, tile_width)
            y0 = jnp.clip(mgpu_floor((my - ry) * inv_ts).astype(jnp.int32), 0, tile_height)
            y1 = jnp.clip(mgpu_ceil((my + ry) * inv_ts).astype(jnp.int32), 0, tile_height)
            w = jnp.maximum(x1 - x0, jnp.int32(1))
            total_k = jnp.where(
                has_work & (x1 > x0) & (y1 > y0), (x1 - x0) * (y1 - y0), jnp.int32(0)
            )

            def k_cond(k):
                return mgpu_any_cta(k < total_k)

            def k_body(k):
                emit = k < total_k
                sl = base_slot + k
                can_write = emit & (sl < jnp.int32(max_pairs))
                ty = y0 + (k // w)
                tx = x0 + (k % w)
                tid = ty * jnp.int32(tile_width) + tx
                key = prefix | tid.astype(jnp.uint32)
                mgpu_store(out_keys_ref, sl, key, mask=can_write)
                mgpu_store(out_fids_ref, sl, flat_id, mask=can_write)
                return k + jnp.int32(1)

            lax.while_loop(k_cond, k_body, jnp.int32(0))

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((max_pairs,), jnp.uint32),
            jax.ShapeDtypeStruct((max_pairs,), jnp.int32),
        ),
        grid=(pl.cdiv(n_entries, block),),
    )(m2d_1d, rad_1d, con_1d, opa_1d, img_1d, order, counts_ord, end_offsets_ord)


def _digit_plan(num_tiles: int) -> tuple[int, int]:
    """(passes, digit_bits) for keys below ``num_tiles``; up to 8 bits per pass."""
    bits = max(1, (num_tiles - 1).bit_length())
    passes = -(-bits // 8)
    return passes, -(-bits // passes)


def _mlir_exclusive_scan_128(
    val_i32: ir.Value,
    shared_smem: ir.Value,
    lane_i32: ir.Value,
    warp_i32: ir.Value,
) -> tuple[ir.Value, ir.Value]:
    """128-thread block exclusive prefix sum; returns ``(prefix, total)`` across CTA."""
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    c0_i32 = arith.constant(i32, 0)
    c4_i32 = arith.constant(i32, 4)
    c31_i32 = arith.constant(i32, 31)

    inc = val_i32
    for level in range(5):
        delta = 1 << level
        nbr = mgpu.utils.inline_ptx(
            f"shfl.sync.up.b32 $0, $1, {delta}, 0, 0xffffffff;",
            inc,
            result_types=i32,
            has_side_effects=True,
            convergent=True,
        )
        ge = arith.cmpi(arith.CmpIPredicate.sge, lane_i32, arith.constant(i32, delta))
        inc = arith.select(ge, arith.addi(inc, nbr), inc)

    warp_idx = arith.index_cast(idx_ty, warp_i32)
    if_l31 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c31_i32))
    with ir.InsertionPoint(if_l31.then_block):
        memref_d.store(inc, shared_smem, [warp_idx])
        scf.yield_([])
    gpu_d.barrier()

    if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp_i32, c0_i32))
    with ir.InsertionPoint(if_w0.then_block):
        lt4 = arith.cmpi(arith.CmpIPredicate.slt, lane_i32, c4_i32)
        if_lt4 = scf.IfOp(lt4, [i32], has_else=True)
        with ir.InsertionPoint(if_lt4.then_block):
            scf.yield_([memref_d.load(shared_smem, [arith.index_cast(idx_ty, lane_i32)])])
        with ir.InsertionPoint(if_lt4.else_block):
            scf.yield_([c0_i32])
        w_tot = if_lt4.results[0]
        w_inc = w_tot
        for level in range(2):
            delta = 1 << level
            nbr = mgpu.utils.inline_ptx(
                f"shfl.sync.up.b32 $0, $1, {delta}, 0, 0xffffffff;",
                w_inc,
                result_types=i32,
                has_side_effects=True,
                convergent=True,
            )
            ge = arith.cmpi(arith.CmpIPredicate.sge, lane_i32, arith.constant(i32, delta))
            w_inc = arith.select(ge, arith.addi(w_inc, nbr), w_inc)
        if_st = scf.IfOp(lt4)
        with ir.InsertionPoint(if_st.then_block):
            memref_d.store(
                arith.subi(w_inc, w_tot), shared_smem, [arith.index_cast(idx_ty, lane_i32)]
            )
            scf.yield_([])
        if_tot = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, arith.constant(i32, 3)))
        with ir.InsertionPoint(if_tot.then_block):
            memref_d.store(w_inc, shared_smem, [arith.constant(idx_ty, 4)])
            scf.yield_([])
        scf.yield_([])
    gpu_d.barrier()

    prefix = arith.subi(arith.addi(memref_d.load(shared_smem, [warp_idx]), inc), val_i32)
    total = memref_d.load(shared_smem, [arith.constant(idx_ty, 4)])
    gpu_d.barrier()
    return prefix, total


def _radix_sort_pairs_pallas(
    tile_keys: Array,
    flatten_ids: Array,
    pair_count: Array,
    alloc_pairs: int,
    num_tile_keys: int,
) -> tuple[Array, Array]:
    """Stable 6-8 bit LSD radix sort with in-kernel scan and ``match.any`` SMEM staging."""
    if num_tile_keys <= 1:
        return tile_keys, flatten_ids
    n_passes, digit_bits = _digit_plan(num_tile_keys)
    radix_r = 1 << digit_bits
    block = 128
    warps = 4
    items = 8
    chunk = block * items  # 1024 pairs per block
    max_blocks = pl.cdiv(alloc_pairs, chunk)
    pc_arr = jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)

    def _hist_pass(k_in: Array, shift: int) -> Array:
        def kernel(k_ref, pc_ref, h_ref, s_cnt_ref):
            @plgpu.inline_mgpu(
                arg_types=(
                    plgpu.RefType(write=False),
                    plgpu.RefType(write=False),
                    plgpu.RefType(read=False),
                    plgpu.RefType(),
                ),
                return_type=(),
            )
            def _run_hist(ctx, kr, pcr, hr, scnt):
                del ctx
                idx_ty = ir.IndexType.get()
                i32 = ir.IntegerType.get_signless(32)
                tid = gpu_d.thread_id(gpu_d.Dimension.x)
                bid = gpu_d.block_id(gpu_d.Dimension.x)
                tid_i32 = arith.index_cast(i32, tid)
                bid_i32 = arith.index_cast(i32, bid)
                c0_idx = arith.constant(idx_ty, 0)
                c0_i32 = arith.constant(i32, 0)
                c1_i32 = arith.constant(i32, 1)
                c_rad_i32 = arith.constant(i32, radix_r)
                c_mask_i32 = arith.constant(i32, radix_r - 1)
                c_alloc = arith.constant(i32, alloc_pairs)
                c_shift = arith.constant(i32, shift)
                c_maxb = arith.constant(idx_ty, max_blocks)
                n_waves = (radix_r + block - 1) // block

                pc = arith.minsi(arith.maxsi(memref_d.load(pcr, [c0_idx]), c0_i32), c_alloc)
                first = arith.muli(bid_i32, arith.constant(i32, chunk))
                if_cta = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, first, pc))
                with ir.InsertionPoint(if_cta.then_block):
                    for d in range(n_waves):
                        dig_z = arith.addi(arith.constant(i32, d * block), tid_i32)
                        need_guard = d * block + block > radix_r
                        if need_guard:
                            if_z = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, dig_z, c_rad_i32))
                            with ir.InsertionPoint(if_z.then_block):
                                memref_d.store(c0_i32, scnt, [arith.index_cast(idx_ty, dig_z)])
                                scf.yield_([])
                        else:
                            memref_d.store(c0_i32, scnt, [arith.index_cast(idx_ty, dig_z)])
                    gpu_d.barrier()

                    for s in range(items):
                        off = arith.addi(arith.addi(first, arith.constant(i32, s * block)), tid_i32)
                        if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, off, pc))
                        with ir.InsertionPoint(if_in.then_block):
                            kv = memref_d.load(kr, [arith.index_cast(idx_ty, off)])
                            shv = kv if shift == 0 else arith.shrui(kv, c_shift)
                            dig = arith.andi(shv, c_mask_i32)
                            memref_d.atomic_rmw(
                                arith.AtomicRMWKind.addi,
                                c1_i32,
                                scnt,
                                [arith.index_cast(idx_ty, dig)],
                            )
                            scf.yield_([])
                    gpu_d.barrier()

                    for d in range(n_waves):
                        dig_s = arith.addi(arith.constant(i32, d * block), tid_i32)
                        need_guard = d * block + block > radix_r
                        if need_guard:
                            if_s = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, dig_s, c_rad_i32))
                            with ir.InsertionPoint(if_s.then_block):
                                d_idx = arith.index_cast(idx_ty, dig_s)
                                out_i = arith.addi(arith.muli(d_idx, c_maxb), bid)
                                memref_d.store(memref_d.load(scnt, [d_idx]), hr, [out_i])
                                scf.yield_([])
                        else:
                            d_idx = arith.index_cast(idx_ty, dig_s)
                            out_i = arith.addi(arith.muli(d_idx, c_maxb), bid)
                            memref_d.store(memref_d.load(scnt, [d_idx]), hr, [out_i])
                    scf.yield_([])

            _run_hist(k_ref, pc_ref, h_ref, s_cnt_ref)

        return mgpu_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((radix_r * max_blocks,), jnp.int32),
            grid=(max_blocks,),
            scratch_types=(plgpu.SMEM((radix_r,), jnp.int32),),
        )(k_in, pc_arr)

    def _scan_blocks_pass(histograms: Array) -> tuple[Array, Array]:
        def kernel(h_ref, pc_ref, bo_ref, dt_ref, s_scan_ref):
            @plgpu.inline_mgpu(
                arg_types=(
                    plgpu.RefType(write=False),
                    plgpu.RefType(write=False),
                    plgpu.RefType(read=False),
                    plgpu.RefType(read=False),
                    plgpu.RefType(),
                ),
                return_type=(),
            )
            def _run_scan(ctx, hr, pcr, bor, dtr, sscan):
                del ctx
                idx_ty = ir.IndexType.get()
                i32 = ir.IntegerType.get_signless(32)
                tid = gpu_d.thread_id(gpu_d.Dimension.x)
                dig = gpu_d.block_id(gpu_d.Dimension.x)
                tid_i32 = arith.index_cast(i32, tid)
                lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
                warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
                c0_idx = arith.constant(idx_ty, 0)
                c0_i32 = arith.constant(i32, 0)
                c_block_i32 = arith.constant(i32, block)
                c_maxb = arith.constant(idx_ty, max_blocks)
                dig_base = arith.muli(dig, c_maxb)

                pc = arith.minsi(
                    arith.maxsi(memref_d.load(pcr, [c0_idx]), c0_i32),
                    arith.constant(i32, alloc_pairs),
                )
                blocks = arith.divui(
                    arith.addi(pc, arith.constant(i32, chunk - 1)), arith.constant(i32, chunk)
                )

                while_op = scf.WhileOp([i32, i32], [c0_i32, c0_i32])
                before_b = while_op.before.blocks.append(i32, i32)
                after_b = while_op.after.blocks.append(i32, i32)
                with ir.InsertionPoint(before_b):
                    st_v, _ = before_b.arguments
                    scf.ConditionOp(
                        arith.cmpi(arith.CmpIPredicate.slt, st_v, blocks),
                        list(before_b.arguments),
                    )
                with ir.InsertionPoint(after_b):
                    st_v, carry_v = after_b.arguments
                    b_v = arith.addi(st_v, tid_i32)
                    in_b = arith.cmpi(arith.CmpIPredicate.slt, b_v, blocks)
                    hb_idx = arith.addi(dig_base, arith.index_cast(idx_ty, b_v))
                    if_ld = scf.IfOp(in_b, [i32], has_else=True)
                    with ir.InsertionPoint(if_ld.then_block):
                        scf.yield_([memref_d.load(hr, [hb_idx])])
                    with ir.InsertionPoint(if_ld.else_block):
                        scf.yield_([c0_i32])
                    pref, tot = _mlir_exclusive_scan_128(
                        if_ld.results[0], sscan, lane_i32, warp_i32
                    )
                    if_st = scf.IfOp(in_b)
                    with ir.InsertionPoint(if_st.then_block):
                        memref_d.store(arith.addi(carry_v, pref), bor, [hb_idx])
                        scf.yield_([])
                    scf.yield_([arith.addi(st_v, c_block_i32), arith.addi(carry_v, tot)])

                if_dt = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_dt.then_block):
                    memref_d.store(while_op.results[1], dtr, [dig])
                    scf.yield_([])

            _run_scan(h_ref, pc_ref, bo_ref, dt_ref, s_scan_ref)

        return mgpu_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((radix_r * max_blocks,), jnp.int32),
                jax.ShapeDtypeStruct((radix_r,), jnp.int32),
            ),
            grid=(radix_r,),
            scratch_types=(plgpu.SMEM((warps + 1,), jnp.int32),),
        )(histograms, pc_arr)

    def _scatter_pass(
        k_in: Array, v_in: Array, blk_offs: Array, digit_totals: Array, shift: int
    ) -> tuple[Array, Array]:
        def kernel(
            k_ref,
            v_ref,
            bo_ref,
            dt_ref,
            pc_ref,
            k_out,
            v_out,
            s_scan_ref,
            s_wc_ref,
            s_bo_ref,
            s_oo_ref,
            s_sk_ref,
            s_sv_ref,
        ):
            @plgpu.inline_mgpu(
                arg_types=(
                    *(plgpu.RefType(write=False),) * 5,
                    plgpu.RefType(read=False),
                    plgpu.RefType(read=False),
                    *(plgpu.RefType(),) * 6,
                ),
                return_type=(),
            )
            def _run_scatter(
                ctx, kr, vr, bor, dtr, pcr, kout, vout, sscan, swc, sbo, soo, ssk, ssv
            ):
                del ctx
                idx_ty = ir.IndexType.get()
                i32 = ir.IntegerType.get_signless(32)
                tid = gpu_d.thread_id(gpu_d.Dimension.x)
                bid = gpu_d.block_id(gpu_d.Dimension.x)
                tid_i32 = arith.index_cast(i32, tid)
                bid_i32 = arith.index_cast(i32, bid)
                lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
                warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
                c0_idx = arith.constant(idx_ty, 0)
                c0_i32 = arith.constant(i32, 0)
                c1_i32 = arith.constant(i32, 1)
                c_neg1 = arith.constant(i32, -1)
                c_rad_i32 = arith.constant(i32, radix_r)
                c_rad_idx = arith.constant(idx_ty, radix_r)
                c_mask_i32 = arith.constant(i32, radix_r - 1)
                c_alloc = arith.constant(i32, alloc_pairs)
                c_shift = arith.constant(i32, shift)
                c_maxb = arith.constant(idx_ty, max_blocks)
                warp_rad = arith.muli(arith.index_cast(idx_ty, warp_i32), c_rad_idx)
                n_waves = (radix_r + block - 1) // block

                pc = arith.minsi(arith.maxsi(memref_d.load(pcr, [c0_idx]), c0_i32), c_alloc)
                first = arith.muli(bid_i32, arith.constant(i32, chunk))
                if_cta = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, first, pc))
                with ir.InsertionPoint(if_cta.then_block):
                    # 1. Zero warp_counts[4, radix]
                    for d in range(n_waves):
                        d_i32 = arith.addi(arith.constant(i32, d * block), tid_i32)
                        need_guard = d * block + block > radix_r
                        if need_guard:
                            if_zw = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, d_i32, c_rad_i32))
                            with ir.InsertionPoint(if_zw.then_block):
                                d_idx = arith.index_cast(idx_ty, d_i32)
                                for w in range(warps):
                                    w_off = arith.addi(arith.constant(idx_ty, w * radix_r), d_idx)
                                    memref_d.store(c0_i32, swc, [w_off])
                                scf.yield_([])
                        else:
                            d_idx = arith.index_cast(idx_ty, d_i32)
                            for w in range(warps):
                                w_off = arith.addi(arith.constant(idx_ty, w * radix_r), d_idx)
                                memref_d.store(c0_i32, swc, [w_off])
                    gpu_d.barrier()

                    # 2. Rank 8 consecutive warp waves using match.any.sync.b32
                    below = arith.subi(arith.shli(c1_i32, lane_i32), c1_i32)
                    warp_base = arith.addi(
                        first, arith.muli(warp_i32, arith.constant(i32, items * 32))
                    )
                    own_keys: list[ir.Value] = []
                    own_vals: list[ir.Value] = []
                    own_digs: list[ir.Value] = []
                    own_ranks: list[ir.Value] = []
                    for r in range(items):
                        i_r = arith.addi(
                            arith.addi(warp_base, arith.constant(i32, r * 32)), lane_i32
                        )
                        if_ld = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.slt, i_r, pc),
                            [i32, i32, i32],
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_ld.then_block):
                            i_idx = arith.index_cast(idx_ty, i_r)
                            kv = memref_d.load(kr, [i_idx])
                            vv = memref_d.load(vr, [i_idx])
                            shv = kv if shift == 0 else arith.shrui(kv, c_shift)
                            dig_v = arith.andi(shv, c_mask_i32)
                            scf.yield_([kv, vv, dig_v])
                        with ir.InsertionPoint(if_ld.else_block):
                            scf.yield_([c0_i32, c0_i32, c_neg1])
                        kv_r, vv_r, dig_r = if_ld.results[0], if_ld.results[1], if_ld.results[2]

                        peers = mgpu.utils.inline_ptx(
                            "match.any.sync.b32 $0, $1, 0xffffffff;",
                            dig_r,
                            result_types=i32,
                            has_side_effects=True,
                            convergent=True,
                        )
                        lt_mask = arith.andi(peers, below)
                        dig_ok = arith.cmpi(arith.CmpIPredicate.sge, dig_r, c0_i32)
                        wc_slot = arith.addi(warp_rad, arith.index_cast(idx_ty, dig_r))

                        if_rk = scf.IfOp(dig_ok, [i32], has_else=True)
                        with ir.InsertionPoint(if_rk.then_block):
                            lt_cnt = mgpu.utils.inline_ptx(
                                "popc.b32 $0, $1;", lt_mask, result_types=i32
                            )
                            scf.yield_([arith.addi(memref_d.load(swc, [wc_slot]), lt_cnt)])
                        with ir.InsertionPoint(if_rk.else_block):
                            scf.yield_([c0_i32])
                        rank_r = if_rk.results[0]
                        mgpu.utils.warp_barrier()

                        is_leader = arith.andi(
                            dig_ok, arith.cmpi(arith.CmpIPredicate.eq, lt_mask, c0_i32)
                        )
                        if_up = scf.IfOp(is_leader)
                        with ir.InsertionPoint(if_up.then_block):
                            tot_p = mgpu.utils.inline_ptx(
                                "popc.b32 $0, $1;", peers, result_types=i32
                            )
                            memref_d.store(
                                arith.addi(memref_d.load(swc, [wc_slot]), tot_p), swc, [wc_slot]
                            )
                            scf.yield_([])
                        mgpu.utils.warp_barrier()

                        own_keys.append(kv_r)
                        own_vals.append(vv_r)
                        own_digs.append(dig_r)
                        own_ranks.append(rank_r)
                    gpu_d.barrier()

                    # 3. Warp offsets & block offsets (carry across waves when radix > 128)
                    carry_blk = c0_i32
                    for d in range(n_waves):
                        d_i32 = arith.addi(arith.constant(i32, d * block), tid_i32)
                        in_rad = arith.cmpi(arith.CmpIPredicate.slt, d_i32, c_rad_i32)
                        d_idx = arith.index_cast(idx_ty, d_i32)
                        if_tot = scf.IfOp(in_rad, [i32], has_else=True)
                        with ir.InsertionPoint(if_tot.then_block):
                            tot_w = c0_i32
                            for w in range(warps):
                                wc_off = arith.addi(arith.constant(idx_ty, w * radix_r), d_idx)
                                p_w = memref_d.load(swc, [wc_off])
                                memref_d.store(tot_w, swc, [wc_off])
                                tot_w = arith.addi(tot_w, p_w)
                            scf.yield_([tot_w])
                        with ir.InsertionPoint(if_tot.else_block):
                            scf.yield_([c0_i32])
                        pref_b, wave_tot_b = _mlir_exclusive_scan_128(
                            if_tot.results[0], sscan, lane_i32, warp_i32
                        )
                        if_sb = scf.IfOp(in_rad)
                        with ir.InsertionPoint(if_sb.then_block):
                            memref_d.store(arith.addi(carry_blk, pref_b), sbo, [d_idx])
                            scf.yield_([])
                        carry_blk = arith.addi(carry_blk, wave_tot_b)

                    # 4. Global output offsets per digit (carry across waves when radix > 128)
                    carry_out = c0_i32
                    for d in range(n_waves):
                        d_i32 = arith.addi(arith.constant(i32, d * block), tid_i32)
                        in_rad = arith.cmpi(arith.CmpIPredicate.slt, d_i32, c_rad_i32)
                        d_idx = arith.index_cast(idx_ty, d_i32)
                        if_dt = scf.IfOp(in_rad, [i32], has_else=True)
                        with ir.InsertionPoint(if_dt.then_block):
                            scf.yield_([memref_d.load(dtr, [d_idx])])
                        with ir.InsertionPoint(if_dt.else_block):
                            scf.yield_([c0_i32])
                        pref_o, wave_tot_o = _mlir_exclusive_scan_128(
                            if_dt.results[0], sscan, lane_i32, warp_i32
                        )
                        if_so = scf.IfOp(in_rad)
                        with ir.InsertionPoint(if_so.then_block):
                            h_idx = arith.addi(arith.muli(d_idx, c_maxb), bid)
                            bo_g = memref_d.load(bor, [h_idx])
                            memref_d.store(
                                arith.addi(arith.addi(carry_out, pref_o), bo_g), soo, [d_idx]
                            )
                            scf.yield_([])
                        carry_out = arith.addi(carry_out, wave_tot_o)
                    gpu_d.barrier()

                    # 5. Stage sorted block into SMEM
                    for r in range(items):
                        dig_r = own_digs[r]
                        if_st_sm = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, dig_r, c0_i32))
                        with ir.InsertionPoint(if_st_sm.then_block):
                            d_idx = arith.index_cast(idx_ty, dig_r)
                            wc_off = arith.addi(warp_rad, d_idx)
                            slot = arith.addi(
                                arith.addi(
                                    memref_d.load(sbo, [d_idx]), memref_d.load(swc, [wc_off])
                                ),
                                own_ranks[r],
                            )
                            slot_idx = arith.index_cast(idx_ty, slot)
                            memref_d.store(own_keys[r], ssk, [slot_idx])
                            memref_d.store(own_vals[r], ssv, [slot_idx])
                            scf.yield_([])
                    gpu_d.barrier()

                    # 6. Coalesced GMEM scatter
                    size = arith.minsi(arith.subi(pc, first), arith.constant(i32, chunk))
                    for k in range(items):
                        slot = arith.addi(arith.constant(i32, k * block), tid_i32)
                        if_wr = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, slot, size))
                        with ir.InsertionPoint(if_wr.then_block):
                            slot_idx = arith.index_cast(idx_ty, slot)
                            key_v = memref_d.load(ssk, [slot_idx])
                            val_v = memref_d.load(ssv, [slot_idx])
                            shv = key_v if shift == 0 else arith.shrui(key_v, c_shift)
                            dig_w = arith.index_cast(idx_ty, arith.andi(shv, c_mask_i32))
                            pos = arith.subi(
                                arith.addi(memref_d.load(soo, [dig_w]), slot),
                                memref_d.load(sbo, [dig_w]),
                            )
                            pos_idx = arith.index_cast(idx_ty, pos)
                            memref_d.store(key_v, kout, [pos_idx])
                            memref_d.store(val_v, vout, [pos_idx])
                            scf.yield_([])
                    scf.yield_([])

            _run_scatter(
                k_ref,
                v_ref,
                bo_ref,
                dt_ref,
                pc_ref,
                k_out,
                v_out,
                s_scan_ref,
                s_wc_ref,
                s_bo_ref,
                s_oo_ref,
                s_sk_ref,
                s_sv_ref,
            )

        return mgpu_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((alloc_pairs,), jnp.uint32),
                jax.ShapeDtypeStruct((alloc_pairs,), jnp.int32),
            ),
            grid=(max_blocks,),
            scratch_types=(
                plgpu.SMEM((warps + 1,), jnp.int32),
                plgpu.SMEM((warps * radix_r,), jnp.int32),
                plgpu.SMEM((radix_r,), jnp.int32),
                plgpu.SMEM((radix_r,), jnp.int32),
                plgpu.SMEM((chunk,), jnp.uint32),
                plgpu.SMEM((chunk,), jnp.int32),
            ),
        )(k_in, v_in, blk_offs, digit_totals, pc_arr)

    k, v = tile_keys, flatten_ids
    for p in range(n_passes):
        shift = p * digit_bits
        h = _hist_pass(k, shift)
        blk_offs, digit_totals = _scan_blocks_pass(h)
        k, v = _scatter_pass(k, v, blk_offs, digit_totals, shift)
    return k, v


def _fill_tail_pallas(
    tile_keys: Array, flatten_ids: Array, pair_count: Array, max_pairs: int
) -> tuple[Array, Array]:
    block = 256

    def kernel(keys_in_ref, fids_in_ref, pc_ref, keys_out_ref, fids_out_ref):
        del keys_in_ref, fids_in_ref
        pid = mgpu_program_id(0)
        cnt = jnp.clip(pc_ref[jnp.int32(0)], jnp.int32(0), jnp.int32(max_pairs))
        offs = cnt + pid * jnp.int32(block) + mgpu_arange(block, jnp.int32)
        mask = offs < jnp.int32(max_pairs)
        mgpu_store(
            keys_out_ref, offs, mgpu_full(block, jnp.uint32(0xFFFFFFFF), jnp.uint32), mask=mask
        )
        mgpu_store(fids_out_ref, offs, mgpu_full(block, jnp.int32(-1), jnp.int32), mask=mask)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((max_pairs,), jnp.uint32),
            jax.ShapeDtypeStruct((max_pairs,), jnp.int32),
        ),
        grid=(pl.cdiv(max_pairs, block),),
        input_output_aliases={0: 0, 1: 1},
    )(tile_keys, flatten_ids, jnp.asarray(pair_count, jnp.int32).reshape(1))


def isect_offset_encode_pallas(
    isect_ids: Array,
    n_images: int,
    tile_width: int,
    tile_height: int,
    *,
    pair_count: Array | None = None,
) -> Array:
    """Pallas Mosaic GPU tile offset encoder returning ``[n_images, tile_height, tile_width]``."""
    num_tiles = tile_width * tile_height
    total_tiles = n_images * num_tiles
    tile_n_bits = bits_for_count(num_tiles)
    n_isects = int(isect_ids.shape[0])
    is_i64 = isect_ids.dtype in (jnp.int64, jnp.uint64)
    out_dtype = jnp.int64 if jax.config.jax_enable_x64 else jnp.int32
    if total_tiles == 0 or n_isects == 0:
        return jnp.zeros((n_images, tile_height, tile_width), dtype=out_dtype)

    ids_in = (
        jax.lax.bitcast_convert_type(isect_ids.astype(jnp.uint64), jnp.uint32).reshape(-1)
        if is_i64
        else isect_ids.astype(jnp.uint32).reshape(-1)
    )
    has_pc = pair_count is not None
    pc_in = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    block = 128

    def kernel(ids_ref, pc_ref, out_ref):
        pid = mgpu_program_id(0)
        t = pid * jnp.int32(block) + mgpu_arange(block, jnp.int32)
        mask = t < jnp.int32(total_tiles)
        img_id = t // jnp.int32(num_tiles)
        tile_id = t % jnp.int32(num_tiles)
        qkey = (img_id.astype(jnp.uint32) << jnp.uint32(tile_n_bits)) | tile_id.astype(jnp.uint32)

        lo0 = mgpu_zeros(block, jnp.int32)
        if has_pc:
            hi_bound = jnp.clip(pc_ref[jnp.int32(0)], jnp.int32(0), jnp.int32(n_isects))
            hi0 = mgpu_full(block, hi_bound, jnp.int32)
        else:
            hi0 = mgpu_full(block, jnp.int32(n_isects), jnp.int32)

        def cond(carry):
            lo, hi = carry
            return mgpu_any_cta(mask & (lo < hi))

        def body(carry):
            lo, hi = carry
            active = mask & (lo < hi)
            mid = (lo + hi) >> jnp.int32(1)
            if is_i64:
                k_mid = mgpu_load(
                    ids_ref,
                    mid * jnp.int32(2) + jnp.int32(1),
                    mask=active,
                    other=jnp.uint32(0xFFFFFFFF),
                )
            else:
                k_mid = mgpu_load(ids_ref, mid, mask=active, other=jnp.uint32(0xFFFFFFFF))
            go_right = active & (k_mid < qkey)
            lo_n = jnp.where(go_right, mid + jnp.int32(1), lo)
            hi_n = jnp.where(active & (k_mid >= qkey), mid, hi)
            return (lo_n, hi_n)

        lo, _ = lax.while_loop(cond, body, (lo0, hi0))
        mgpu_store(out_ref, t, lo, mask=mask)

    offsets = mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((total_tiles,), jnp.int32),
        grid=(pl.cdiv(total_tiles, block),),
    )(ids_in, pc_in)
    return offsets.astype(out_dtype).reshape(n_images, tile_height, tile_width)


def isect_tiles_pallas(
    means2d: Array,
    radii: Array,
    depths: Array,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    sort: bool = True,
    packed: bool = False,
    n_images: int | None = None,
    image_ids: Array | None = None,
    conics: Array | None = None,
    opacities: Array | None = None,
    *,
    max_isects: int | None = None,
    skip_tail: bool = False,
    return_pair_count: bool = False,
):
    """Pallas Mosaic GPU tile intersection matching isect_tiles_cute semantics 1:1."""
    x64 = bool(jax.config.jax_enable_x64)
    key_dtype = jnp.int64 if x64 else jnp.uint32
    orig_shape = depths.shape
    n_entries = int(depths.size)
    if n_entries == 0:
        res_empty = (
            jnp.zeros(orig_shape, dtype=jnp.int32),
            jnp.zeros((0,), dtype=key_dtype),
            jnp.zeros((0,), dtype=jnp.int32),
        )
        if return_pair_count:
            return (*res_empty, jnp.zeros((1,), dtype=jnp.int32))
        return res_empty

    n_gauss_per_img = 1 if packed else int(depths.shape[-1])
    n_imgs_total = (
        int(n_images)
        if (packed and n_images is not None)
        else (1 if packed else max(n_entries // max(n_gauss_per_img, 1), 1))
    )
    use_accutile = conics is not None and opacities is not None
    tile_n_bits = bits_for_count(tile_width * tile_height)
    num_tile_keys = max(n_imgs_total << tile_n_bits, 1)

    m2d_1d = means2d.astype(jnp.float32).reshape(-1)
    rad_1d = radii.astype(jnp.int32).reshape(-1)
    dep_1d = depths.astype(jnp.float32).reshape(-1)
    con_1d = (
        conics.astype(jnp.float32).reshape(-1) if use_accutile else jnp.zeros((1,), jnp.float32)
    )
    opa_1d = (
        opacities.astype(jnp.float32).reshape(-1) if use_accutile else jnp.zeros((1,), jnp.float32)
    )
    img_1d = (
        image_ids.astype(jnp.int32).reshape(-1)
        if (packed and image_ids is not None)
        else jnp.zeros((1,), jnp.int32)
    )

    counts = _count_tiles_pallas(
        m2d_1d,
        rad_1d,
        con_1d,
        opa_1d,
        n_entries=n_entries,
        tile_size=tile_size,
        tile_width=tile_width,
        tile_height=tile_height,
        use_accutile=use_accutile,
    )

    use_depth_first = sort and num_tile_keys <= (1 << 24)
    if use_depth_first:
        _, order = jax.lax.sort(
            (dep_1d, jnp.arange(n_entries, dtype=jnp.int32)), num_keys=1, is_stable=True
        )
        counts_ord = counts[order]
    else:
        order = jnp.zeros((1,), dtype=jnp.int32)
        counts_ord = counts

    end_offsets_ord = jnp.cumsum(counts_ord, dtype=jnp.int32)
    pair_count = end_offsets_ord[-1]

    slice_exact: int | None = None
    is_padded = max_isects is not None
    if max_isects is None:
        if isinstance(end_offsets_ord, jax.core.Tracer):
            pairs_per_gauss = 64 if tile_size <= 8 else 32
            alloc_pairs = min(
                n_entries * tile_width * tile_height, max(n_entries * pairs_per_gauss, 8192)
            )
            is_padded = True
        else:
            total_isects = int(pair_count)
            if total_isects == 0:
                res_zero = (
                    counts.reshape(orig_shape),
                    jnp.zeros((0,), dtype=key_dtype),
                    jnp.zeros((0,), dtype=jnp.int32),
                )
                if return_pair_count:
                    return (*res_zero, jnp.zeros((1,), dtype=jnp.int32))
                return res_zero
            alloc_pairs = _bucket_pairs(total_isects)
            slice_exact = total_isects
            is_padded = alloc_pairs > total_isects
    else:
        alloc_pairs = int(max_isects)
        if alloc_pairs <= 0:
            res_empty = (
                counts.reshape(orig_shape),
                jnp.zeros((0,), dtype=key_dtype),
                jnp.zeros((0,), dtype=jnp.int32),
            )
            if return_pair_count:
                return (*res_empty, jnp.zeros((1,), dtype=jnp.int32))
            return res_empty

    clamped_pair_count = jnp.minimum(pair_count, jnp.int32(alloc_pairs))

    tile_keys, flatten_ids = _emit_tiles_pallas(
        m2d_1d,
        rad_1d,
        con_1d,
        opa_1d,
        img_1d,
        order,
        counts_ord,
        end_offsets_ord,
        n_entries=n_entries,
        n_gauss_per_img=n_gauss_per_img,
        packed=packed,
        ordered=use_depth_first,
        tile_size=tile_size,
        tile_width=tile_width,
        tile_height=tile_height,
        tile_n_bits=tile_n_bits,
        max_pairs=alloc_pairs,
        use_accutile=use_accutile,
    )

    use_dynamic_radix = use_depth_first and alloc_pairs >= 16384 and num_tile_keys <= (1 << 24)
    if use_dynamic_radix:
        tile_keys, flatten_ids = _radix_sort_pairs_pallas(
            tile_keys, flatten_ids, clamped_pair_count, alloc_pairs, num_tile_keys
        )
        if is_padded and not skip_tail:
            tile_keys, flatten_ids = _fill_tail_pallas(
                tile_keys, flatten_ids, clamped_pair_count, alloc_pairs
            )
    else:
        if is_padded and (sort or not skip_tail):
            tile_keys, flatten_ids = _fill_tail_pallas(
                tile_keys, flatten_ids, clamped_pair_count, alloc_pairs
            )

        if use_depth_first:
            tile_keys, flatten_ids = jax.lax.sort(
                (tile_keys, flatten_ids), num_keys=1, is_stable=True
            )
        elif sort:
            raw_u32 = jax.lax.bitcast_convert_type(dep_1d[jnp.maximum(flatten_ids, 0)], jnp.uint32)
            depth_keys = raw_u32 ^ jnp.where(
                (raw_u32 >> jnp.uint32(31)) != jnp.uint32(0),
                jnp.uint32(0xFFFFFFFF),
                jnp.uint32(0x80000000),
            )
            if is_padded:
                depth_keys = jnp.where(flatten_ids >= 0, depth_keys, jnp.uint32(0xFFFFFFFF))
            tile_keys, depth_keys, flatten_ids = jax.lax.sort(
                (tile_keys, depth_keys, flatten_ids), num_keys=2, is_stable=True
            )

    if slice_exact is not None:
        tile_keys = tile_keys[:slice_exact]
        flatten_ids = flatten_ids[:slice_exact]

    if x64:
        depth_keys = jax.lax.bitcast_convert_type(dep_1d[jnp.maximum(flatten_ids, 0)], jnp.uint32)
        if is_padded and slice_exact is None:
            depth_keys = jnp.where(flatten_ids >= 0, depth_keys, jnp.uint32(0xFFFFFFFF))
        isect_ids = (tile_keys.astype(jnp.int64) << jnp.int64(32)) | depth_keys.astype(jnp.int64)
    else:
        isect_ids = tile_keys

    if return_pair_count:
        return counts.reshape(orig_shape), isect_ids, flatten_ids, clamped_pair_count.reshape(1)
    return counts.reshape(orig_shape), isect_ids, flatten_ids


__all__ = ["isect_offset_encode_pallas", "isect_tiles_pallas"]
