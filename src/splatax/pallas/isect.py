"""Pallas-Triton GPU tile intersection (AABB + AccuTile), depth-first sort & offset encode."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from .._constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND, bits_for_count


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
    x0 = jnp.clip(jnp.floor(xmin * inv_ts).astype(jnp.int32), 0, tile_width)
    x1 = jnp.clip(
        jnp.floor((xmax + jnp.float32(tile_size)) * inv_ts).astype(jnp.int32), 0, tile_width
    )
    y0 = jnp.clip(jnp.floor(ymin * inv_ts).astype(jnp.int32), 0, tile_height)
    y1 = jnp.clip(
        jnp.floor((ymax + jnp.float32(tile_size)) * inv_ts).astype(jnp.int32), 0, tile_height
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
        pid = pl.program_id(0)
        offs = pid * block + jnp.arange(block, dtype=jnp.int32)
        in_b = offs < n_entries
        rx = plgpu.load(rad_ref.at[offs * 2], mask=in_b, other=jnp.int32(0))
        ry = plgpu.load(rad_ref.at[offs * 2 + 1], mask=in_b, other=jnp.int32(0))
        vis = in_b & (rx > 0) & (ry > 0)
        mx = plgpu.load(m2d_ref.at[offs * 2], mask=vis, other=jnp.float32(0.0))
        my = plgpu.load(m2d_ref.at[offs * 2 + 1], mask=vis, other=jnp.float32(0.0))

        if use_accutile:
            a = plgpu.load(con_ref.at[offs * 3], mask=vis, other=jnp.float32(0.0))
            b = plgpu.load(con_ref.at[offs * 3 + 1], mask=vis, other=jnp.float32(0.0))
            c = plgpu.load(con_ref.at[offs * 3 + 2], mask=vis, other=jnp.float32(0.0))
            opa = plgpu.load(opa_ref.at[offs], mask=vis, other=jnp.float32(0.0))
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
            line0 = (u0 * tile_size).astype(jnp.float32)
            in_ch0 = valid & (bu_min <= line0) & (line0 <= bu_max)
            cmin0, cmax0 = _accutile_chord(px, py, sa, sb, sc, sdisc, t, is_y, line0)
            lmin0 = jnp.where(in_ch0, cmin0, bv_max)
            lmax0 = jnp.where(in_ch0, cmax0, bv_min)
            inv_ts = jnp.float32(1.0 / tile_size)

            def cond(carry):
                u, _, _, _, _ = carry
                return jnp.max((valid & (u < u1)).astype(jnp.int32)) > 0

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
                first = jnp.clip(jnp.floor(emin * inv_ts).astype(jnp.int32), v0, v1)
                end = jnp.clip(
                    (jnp.floor(emax * inv_ts) + jnp.float32(1.0)).astype(jnp.int32), v0, v1
                )
                span = jnp.maximum(end - first, jnp.int32(0))
                cnt = jnp.where(act, cnt + span, cnt)
                return (
                    jnp.where(act, u + 1, u),
                    jnp.where(act, next_line, line),
                    jnp.where(act, umin, lmin),
                    jnp.where(act, umax, lmax),
                    cnt,
                )

            _, _, _, _, cnt = lax.while_loop(
                cond, body, (u0, line0, lmin0, lmax0, jnp.zeros((block,), dtype=jnp.int32))
            )
            plgpu.store(out_ref.at[offs], cnt, mask=in_b)
        else:
            inv_ts = jnp.float32(1.0 / tile_size)
            rx_f = rx.astype(jnp.float32)
            ry_f = ry.astype(jnp.float32)
            x0 = jnp.clip(jnp.floor((mx - rx_f) * inv_ts).astype(jnp.int32), 0, tile_width)
            x1 = jnp.clip(jnp.ceil((mx + rx_f) * inv_ts).astype(jnp.int32), 0, tile_width)
            y0 = jnp.clip(jnp.floor((my - ry_f) * inv_ts).astype(jnp.int32), 0, tile_height)
            y1 = jnp.clip(jnp.ceil((my + ry_f) * inv_ts).astype(jnp.int32), 0, tile_height)
            cnt = jnp.where(vis & (x1 > x0) & (y1 > y0), (x1 - x0) * (y1 - y0), jnp.int32(0))
            plgpu.store(out_ref.at[offs], cnt, mask=in_b)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_entries,), jnp.int32),
        grid=(pl.cdiv(n_entries, block),),
        compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=2),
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
    block = 64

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
        pid = pl.program_id(0)
        j = pid * block + jnp.arange(block, dtype=jnp.int32)
        in_b = j < n_entries
        cnt = plgpu.load(cnt_ref.at[j], mask=in_b, other=jnp.int32(0))
        has_work = in_b & (cnt > 0)
        end_off = plgpu.load(end_ref.at[j], mask=has_work, other=jnp.int32(0))
        base_slot = end_off - cnt

        if ordered:
            flat_id = plgpu.load(ord_ref.at[j], mask=has_work, other=jnp.int32(0))
        else:
            flat_id = j
        if packed:
            img_id = plgpu.load(img_ref.at[flat_id], mask=has_work, other=jnp.int32(0))
        else:
            img_id = flat_id // jnp.int32(n_gauss_per_img)
        prefix = img_id.astype(jnp.uint32) << jnp.uint32(tile_n_bits)

        mx = plgpu.load(m2d_ref.at[flat_id * 2], mask=has_work, other=jnp.float32(0.0))
        my = plgpu.load(m2d_ref.at[flat_id * 2 + 1], mask=has_work, other=jnp.float32(0.0))

        if use_accutile:
            a = plgpu.load(con_ref.at[flat_id * 3], mask=has_work, other=jnp.float32(0.0))
            b = plgpu.load(con_ref.at[flat_id * 3 + 1], mask=has_work, other=jnp.float32(0.0))
            c = plgpu.load(con_ref.at[flat_id * 3 + 2], mask=has_work, other=jnp.float32(0.0))
            opa = plgpu.load(opa_ref.at[flat_id], mask=has_work, other=jnp.float32(0.0))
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
            line0 = (u0 * tile_size).astype(jnp.float32)
            in_ch0 = valid & (bu_min <= line0) & (line0 <= bu_max)
            cmin0, cmax0 = _accutile_chord(px, py, sa, sb, sc, sdisc, t, is_y, line0)
            lmin0 = jnp.where(in_ch0, cmin0, bv_max)
            lmax0 = jnp.where(in_ch0, cmax0, bv_min)
            inv_ts = jnp.float32(1.0 / tile_size)

            def u_cond(carry):
                u, _, _, _, _ = carry
                return jnp.max((valid & (u < u1)).astype(jnp.int32)) > 0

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
                first = jnp.clip(jnp.floor(emin * inv_ts).astype(jnp.int32), v0, v1)
                end = jnp.clip(
                    (jnp.floor(emax * inv_ts) + jnp.float32(1.0)).astype(jnp.int32), v0, v1
                )

                def v_cond(v_carry):
                    v, _ = v_carry
                    return jnp.max((act & (v < end)).astype(jnp.int32)) > 0

                def v_body(v_carry):
                    v, sl = v_carry
                    emit = act & (v < end)
                    can_write = emit & (sl < max_pairs)
                    tid = jnp.where(is_y, u * tile_width + v, v * tile_width + u)
                    key = prefix | tid.astype(jnp.uint32)
                    plgpu.store(out_keys_ref.at[sl], key, mask=can_write)
                    plgpu.store(out_fids_ref.at[sl], flat_id, mask=can_write)
                    return (jnp.where(emit, v + 1, v), jnp.where(emit, sl + 1, sl))

                _, slot_n = lax.while_loop(v_cond, v_body, (first, slot))
                return (
                    jnp.where(act, u + 1, u),
                    jnp.where(act, next_line, line),
                    jnp.where(act, umin, lmin),
                    jnp.where(act, umax, lmax),
                    slot_n,
                )

            lax.while_loop(u_cond, u_body, (u0, line0, lmin0, lmax0, base_slot))
        else:
            inv_ts = jnp.float32(1.0 / tile_size)
            rx = plgpu.load(rad_ref.at[flat_id * 2], mask=has_work, other=jnp.int32(0)).astype(
                jnp.float32
            )
            ry = plgpu.load(rad_ref.at[flat_id * 2 + 1], mask=has_work, other=jnp.int32(0)).astype(
                jnp.float32
            )
            x0 = jnp.clip(jnp.floor((mx - rx) * inv_ts).astype(jnp.int32), 0, tile_width)
            x1 = jnp.clip(jnp.ceil((mx + rx) * inv_ts).astype(jnp.int32), 0, tile_width)
            y0 = jnp.clip(jnp.floor((my - ry) * inv_ts).astype(jnp.int32), 0, tile_height)
            y1 = jnp.clip(jnp.ceil((my + ry) * inv_ts).astype(jnp.int32), 0, tile_height)
            w = jnp.maximum(x1 - x0, jnp.int32(1))
            total_k = jnp.where(
                has_work & (x1 > x0) & (y1 > y0), (x1 - x0) * (y1 - y0), jnp.int32(0)
            )

            def k_cond(k):
                return jnp.max((k < total_k).astype(jnp.int32)) > 0

            def k_body(k):
                emit = k < total_k
                sl = base_slot + k
                can_write = emit & (sl < max_pairs)
                ty = y0 + (k // w)
                tx = x0 + (k % w)
                tid = ty * tile_width + tx
                key = prefix | tid.astype(jnp.uint32)
                plgpu.store(out_keys_ref.at[sl], key, mask=can_write)
                plgpu.store(out_fids_ref.at[sl], flat_id, mask=can_write)
                return k + jnp.int32(1)

            lax.while_loop(k_cond, k_body, jnp.int32(0))

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((max_pairs,), jnp.uint32),
            jax.ShapeDtypeStruct((max_pairs,), jnp.int32),
        ),
        grid=(pl.cdiv(n_entries, block),),
        compiler_params=plgpu.CompilerParams(num_warps=1, num_stages=2),
    )(m2d_1d, rad_1d, con_1d, opa_1d, img_1d, order, counts_ord, end_offsets_ord)


def _radix_sort_pairs_pallas(
    tile_keys: Array,
    flatten_ids: Array,
    pair_count: Array,
    alloc_pairs: int,
    n_bits: int,
) -> tuple[Array, Array]:
    """Stable 4-bit LSD radix sort operating exclusively on ``[0, pair_count)``."""
    if n_bits <= 0:
        return tile_keys, flatten_ids
    radix_r = 16
    chunk = 1024
    block = 64
    n_steps = chunk // block
    n_ctas = pl.cdiv(alloc_pairs, chunk)
    n_passes = (n_bits + 3) // 4
    pc_arr = jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)

    def _hist_pass(k_in: Array, shift: int) -> Array:
        def kernel(k_ref, pc_ref, h_ref):
            cta = pl.program_id(0)
            pc = jnp.clip(pc_ref[0], jnp.int32(0), jnp.int32(alloc_pairs))
            base = cta * jnp.int32(chunk)
            bins = jnp.arange(radix_r, dtype=jnp.int32)

            def _do_cta(_):
                h0 = jnp.zeros((radix_r,), dtype=jnp.int32)

                def step_fn(s, h):
                    idx = base + s * jnp.int32(block) + jnp.arange(block, dtype=jnp.int32)
                    ok = idx < pc
                    kv = plgpu.load(k_ref.at[idx], mask=ok, other=jnp.uint32(0))
                    b = ((kv >> jnp.uint32(shift)) & jnp.uint32(15)).astype(jnp.int32)
                    eq = (b[:, None] == bins[None, :]) & ok[:, None]
                    return h + jnp.sum(eq.astype(jnp.int32), axis=0)

                return lax.fori_loop(0, n_steps, step_fn, h0)

            h_out = lax.cond(
                base < pc, _do_cta, lambda _: jnp.zeros((radix_r,), dtype=jnp.int32), None
            )
            plgpu.store(h_ref.at[cta * jnp.int32(radix_r) + bins], h_out)

        return pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((n_ctas * radix_r,), jnp.int32),
            grid=(n_ctas,),
            compiler_params=plgpu.CompilerParams(num_warps=1, num_stages=2),
        )(k_in, pc_arr).reshape(n_ctas, radix_r)

    def _scatter_pass(k_in: Array, v_in: Array, blk_offs: Array, shift: int) -> tuple[Array, Array]:
        def kernel(k_ref, v_ref, bo_ref, pc_ref, k_out, v_out):
            cta = pl.program_id(0)
            pc = jnp.clip(pc_ref[0], jnp.int32(0), jnp.int32(alloc_pairs))
            base = cta * jnp.int32(chunk)
            bins = jnp.arange(radix_r, dtype=jnp.int32)

            def _do_cta(_):
                offs0 = plgpu.load(bo_ref.at[cta * jnp.int32(radix_r) + bins])

                def step_fn(s, offs):
                    idx = base + s * jnp.int32(block) + jnp.arange(block, dtype=jnp.int32)
                    ok = idx < pc
                    kv = plgpu.load(k_ref.at[idx], mask=ok, other=jnp.uint32(0))
                    vv = plgpu.load(v_ref.at[idx], mask=ok, other=jnp.int32(0))
                    b = ((kv >> jnp.uint32(shift)) & jnp.uint32(15)).astype(jnp.int32)
                    eq = ((b[:, None] == bins[None, :]) & ok[:, None]).astype(jnp.int32)
                    ranks = jnp.cumsum(eq, axis=0) - jnp.int32(1)
                    dst = jnp.sum(eq * (offs[None, :] + ranks), axis=1)
                    plgpu.store(k_out.at[dst], kv, mask=ok)
                    plgpu.store(v_out.at[dst], vv, mask=ok)
                    return offs + jnp.sum(eq, axis=0)

                lax.fori_loop(0, n_steps, step_fn, offs0)
                return None

            lax.cond(base < pc, _do_cta, lambda _: None, None)

        return pl.pallas_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((alloc_pairs,), jnp.uint32),
                jax.ShapeDtypeStruct((alloc_pairs,), jnp.int32),
            ),
            grid=(n_ctas,),
            compiler_params=plgpu.CompilerParams(num_warps=1, num_stages=2),
        )(k_in, v_in, blk_offs.reshape(-1), pc_arr)

    k, v = tile_keys, flatten_ids
    for p in range(n_passes):
        shift = p * 4
        h = _hist_pass(k, shift)
        totals = jnp.sum(h, axis=0)
        b_base = jnp.cumsum(totals) - totals
        blk_offs = jnp.cumsum(h, axis=0) - h + b_base[None, :]
        k, v = _scatter_pass(k, v, blk_offs, shift)
    return k, v


def _fill_tail_pallas(
    tile_keys: Array, flatten_ids: Array, pair_count: Array, max_pairs: int
) -> tuple[Array, Array]:
    block = 256

    def kernel(keys_in_ref, fids_in_ref, pc_ref, keys_out_ref, fids_out_ref):
        del keys_in_ref, fids_in_ref
        pid = pl.program_id(0)
        cnt = jnp.clip(pc_ref[0], jnp.int32(0), jnp.int32(max_pairs))
        offs = cnt + pid * block + jnp.arange(block, dtype=jnp.int32)
        mask = offs < max_pairs
        plgpu.store(keys_out_ref.at[offs], jnp.full((block,), jnp.uint32(0xFFFFFFFF)), mask=mask)
        plgpu.store(fids_out_ref.at[offs], jnp.full((block,), jnp.int32(-1)), mask=mask)

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((max_pairs,), jnp.uint32),
            jax.ShapeDtypeStruct((max_pairs,), jnp.int32),
        ),
        grid=(pl.cdiv(max_pairs, block),),
        input_output_aliases={0: 0, 1: 1},
        compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=2),
    )(tile_keys, flatten_ids, jnp.asarray(pair_count, jnp.int32).reshape(1))


def isect_offset_encode_pallas(
    isect_ids: Array,
    n_images: int,
    tile_width: int,
    tile_height: int,
    *,
    pair_count: Array | None = None,
) -> Array:
    """Pallas-Triton GPU tile offset encoder returning ``[n_images, tile_height, tile_width]``."""
    num_tiles = tile_width * tile_height
    total_tiles = n_images * num_tiles
    tile_n_bits = bits_for_count(num_tiles)
    n_isects = int(isect_ids.shape[0])
    is_i64 = isect_ids.dtype in (jnp.int64, jnp.uint64)
    out_dtype = jnp.int64 if jax.config.jax_enable_x64 else jnp.int32
    if total_tiles == 0 or n_isects == 0:
        return jnp.zeros((n_images, tile_height, tile_width), dtype=out_dtype)

    ids_in = isect_ids.astype(jnp.uint64 if is_i64 else jnp.uint32).reshape(-1)
    has_pc = pair_count is not None
    pc_in = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    block = 128

    def kernel(ids_ref, pc_ref, out_ref):
        pid = pl.program_id(0)
        t = pid * block + jnp.arange(block, dtype=jnp.int32)
        mask = t < total_tiles
        img_id = t // jnp.int32(num_tiles)
        tile_id = t % jnp.int32(num_tiles)
        qkey = (img_id.astype(jnp.uint32) << jnp.uint32(tile_n_bits)) | tile_id.astype(jnp.uint32)

        lo0 = jnp.zeros((block,), dtype=jnp.int32)
        if has_pc:
            hi_bound = jnp.clip(pc_ref[0], jnp.int32(0), jnp.int32(n_isects))
            hi0 = jnp.full((block,), hi_bound, dtype=jnp.int32)
        else:
            hi0 = jnp.full((block,), jnp.int32(n_isects), dtype=jnp.int32)

        def cond(carry):
            lo, hi = carry
            return jnp.max((mask & (lo < hi)).astype(jnp.int32)) > 0

        def body(carry):
            lo, hi = carry
            active = mask & (lo < hi)
            mid = (lo + hi) >> jnp.int32(1)
            if is_i64:
                raw = plgpu.load(ids_ref.at[mid], mask=active, other=jnp.uint64(0xFFFFFFFFFFFFFFFF))
                k_mid = (raw >> jnp.uint64(32)).astype(jnp.uint32)
            else:
                k_mid = plgpu.load(ids_ref.at[mid], mask=active, other=jnp.uint32(0xFFFFFFFF))
            go_right = active & (k_mid < qkey)
            lo_n = jnp.where(go_right, mid + 1, lo)
            hi_n = jnp.where(active & (~go_right), mid, hi)
            return (lo_n, hi_n)

        lo, _ = lax.while_loop(cond, body, (lo0, hi0))
        plgpu.store(out_ref.at[t], lo, mask=mask)

    offsets = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((total_tiles,), jnp.int32),
        grid=(pl.cdiv(total_tiles, block),),
        compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=2),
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
    """Pallas-Triton GPU tile intersection matching isect_tiles_cute semantics 1:1."""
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

    use_dynamic_radix = (
        use_depth_first and is_padded and alloc_pairs >= 16384 and num_tile_keys <= (1 << 16)
    )
    if use_dynamic_radix:
        n_key_bits = bits_for_count(num_tile_keys) if num_tile_keys > 1 else 0
        tile_keys, flatten_ids = _radix_sort_pairs_pallas(
            tile_keys, flatten_ids, pair_count, alloc_pairs, n_key_bits
        )
        if not skip_tail:
            tile_keys, flatten_ids = _fill_tail_pallas(
                tile_keys, flatten_ids, pair_count, alloc_pairs
            )
    else:
        if is_padded and (sort or not skip_tail):
            tile_keys, flatten_ids = _fill_tail_pallas(
                tile_keys, flatten_ids, pair_count, alloc_pairs
            )

        if use_depth_first:
            tile_keys, flatten_ids = jax.lax.sort(
                (tile_keys, flatten_ids), num_keys=1, is_stable=True
            )
        elif sort:
            depth_keys = jax.lax.bitcast_convert_type(
                dep_1d[jnp.maximum(flatten_ids, 0)], jnp.uint32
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
        return counts.reshape(orig_shape), isect_ids, flatten_ids, pair_count.reshape(1)
    return counts.reshape(orig_shape), isect_ids, flatten_ids


__all__ = ["isect_offset_encode_pallas", "isect_tiles_pallas"]
