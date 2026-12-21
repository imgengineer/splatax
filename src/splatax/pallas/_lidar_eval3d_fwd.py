# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU spinning-LiDAR Eval3D forward kernels."""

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

from .._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from ._lidar_isect import (
    _mlir_clamp_i32 as _mlir_clamp_i32,
    _mlir_fmax_f32 as _mlir_fmax_f32,
    _mlir_fmin_f32 as _mlir_fmin_f32,
)
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _extract_splat,
    _is_blackwell,
    _ptx_bar_red_or_cta,
    _ptx_ex2_approx,
    _ptx_ld_global_v4_f32,
    _ptx_rcp_approx,
    _ptx_rsqrt_approx,
    _ptx_st_global_v4_f32,
    _ptx_st_global_v4_i32,
    _ptx_st_global_v8_f32,
    _ptx_st_global_v8_i32,
    _ptx_vote_any,
    mgpu_call,
    mgpu_program_id,
)
from ._mlir_math import _mlir_quat_to_rot

_NEG_HALF_LOG2E: float = -0.7213475204444817


def _init_lidar_fwd_pallas(
    n_pix: int, cdim: int, return_normals: bool
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Initialize all 6 forward LiDAR output buffers in a single v8/v4 Mosaic GPU kernel."""
    n_rgb = n_pix * cdim
    n_nor = n_pix * 3 if return_normals else 1
    max_sz = max(n_rgb, n_pix, n_nor)
    threads = 256
    use_v8 = bool(_is_blackwell())
    vec_w = 8 if use_v8 else 4
    vec_shift = 3 if use_v8 else 2
    unroll = 4
    step = threads * unroll * vec_w

    specs = (
        (n_rgb, "f32", 0.0),
        (n_pix, "f32", 0.0),
        (n_nor, "f32", 0.0),
        (n_pix, "f32", 1.0),
        (n_pix, "i32", -1),
        (n_pix, "i32", 0),
    )

    def kernel(rgb_r, alpha_r, nor_r, ft_r, ll_r, cnt_r):
        @plgpu.inline_mgpu(arg_types=(_REF_WO,) * 6, return_type=())
        def _run_init(ctx, *refs_ir):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            base_v = arith.addi(arith.muli(bid_i32, arith.constant(i32, threads * unroll)), tid_i32)
            c0_i32 = arith.constant(i32, 0)

            for ref_ir, (sz, kind, val) in zip(refs_ir, specs, strict=True):
                v_c = (
                    arith.constant(f32, float(val))
                    if kind == "f32"
                    else arith.constant(i32, int(val))
                )
                n_vec = sz // vec_w
                tail_start = n_vec * vec_w
                if n_vec > 0:
                    c_nv = arith.constant(i32, n_vec)
                    for u in range(unroll):
                        if u * threads < n_vec:
                            vi = (
                                base_v
                                if u == 0
                                else arith.addi(base_v, arith.constant(i32, u * threads))
                            )
                            if_v = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, vi, c_nv))
                            with ir.InsertionPoint(if_v.then_block):
                                elem_i64 = arith.shli(
                                    arith.extsi(i64, vi), arith.constant(i64, vec_shift)
                                )
                                if use_v8:
                                    if kind == "f32":
                                        _ptx_st_global_v8_f32(
                                            v_c, v_c, v_c, v_c, v_c, v_c, v_c, v_c, ref_ir, elem_i64
                                        )
                                    else:
                                        _ptx_st_global_v8_i32(
                                            (v_c, v_c, v_c, v_c, v_c, v_c, v_c, v_c),
                                            ref_ir,
                                            elem_i64,
                                        )
                                elif kind == "f32":
                                    _ptx_st_global_v4_f32(v_c, v_c, v_c, v_c, ref_ir, elem_i64)
                                else:
                                    _ptx_st_global_v4_i32(v_c, v_c, v_c, v_c, ref_ir, elem_i64)
                                scf.yield_([])
                tail = sz - tail_start
                if tail > 0:
                    is_tail = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.eq, bid_i32, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, tail)),
                    )
                    if_t = scf.IfOp(is_tail)
                    with ir.InsertionPoint(if_t.then_block):
                        t_idx = arith.index_cast(
                            idx_ty, arith.addi(arith.constant(i32, tail_start), tid_i32)
                        )
                        memref_d.store(v_c, ref_ir, [t_idx])
                        scf.yield_([])

        _run_init(rgb_r, alpha_r, nor_r, ft_r, ll_r, cnt_r)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_rgb,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.float32),
            jax.ShapeDtypeStruct((n_nor,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.int32),
            jax.ShapeDtypeStruct((n_pix,), jnp.int32),
        ),
        grid=(max(cdiv(max_sz, step), 1),),
        num_threads=2,
        uninit_outputs=True,
        pdl_launch=True,
    )()


def _eval3d_lidar_fwd_pallas(
    m_1d: Array,
    q_1d: Array,
    s_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    ro_1d: Array,
    rd_1d: Array,
    rv_1d: Array,
    tpack_1d: Array,
    t2e_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    pc_1d: Array,
    *,
    n_imgs: int,
    C: int,
    N_safe: int,
    width: int,
    height: int,
    n_tiles_per_img: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    has_pair_count: bool,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """256-thread Pallas Mosaic GPU Eval3D LiDAR forward kernel for cdim <= 64."""
    n_pix = n_imgs * height * width
    total_tiles = n_imgs * n_tiles_per_img
    fwd_batch = 128 if cdim <= 8 else 64
    cache_col = cdim <= 16
    n_col_stored = cdim - 1 if use_hit_distance else cdim
    n_nor_rows = 3 if return_normals else 0
    n_sc_rows = 3 if use_hit_distance else 0
    # SoA SMEM rows: [0..8]=RS, [9..11]=m, [12]=op, [13..]=s?, rn?, col?
    row_s = 13
    row_rn = row_s + n_sc_rows
    row_col = row_rn + n_nor_rows
    n_attr = row_col + (n_col_stored if cache_col else 0)

    init_bufs = _init_lidar_fwd_pallas(n_pix, cdim, return_normals)
    n_ro = 15
    n_out = 6

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_out : n_ro + 2 * n_out]
        s_fgid_ref, s_attr_ref = k_args[n_ro + 2 * n_out :]
        tile_global_arg = mgpu_program_id(0)

        @plgpu.inline_mgpu(
            arg_types=(
                *((_REF_RO,) * n_ro),
                *((_REF_RW,) * n_out),
                _REF_RW,
                _REF_RW,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run_fwd(ctx, *ir_args):
            del ctx
            (
                m_ir,
                q_ir,
                s_ir,
                col_ir,
                opa_ir,
                ro_ir,
                rd_ir,
                rv_ir,
                tpack_ir,
                t2e_ir,
                off_ir,
                fid_ir,
                bg_ir,
                msk_ir,
                pc_ir,
            ) = ir_args[:n_ro]
            out_rgb_ir, out_alpha_ir, out_nor_ir, out_ft_ir, out_ll_ir, out_cnt_ir = ir_args[
                n_ro : n_ro + n_out
            ]
            s_fgid_ir = ir_args[n_ro + n_out]
            s_attr_ir = ir_args[n_ro + n_out + 1]
            tile_global = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)

            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            c256_i32 = arith.constant(i32, 256)
            c_batch_i32 = arith.constant(i32, fwd_batch)
            c_nisects = arith.constant(i32, n_isects)
            c_total_tiles = arith.constant(i32, total_tiles)
            c_w_idx = arith.constant(idx_ty, width)
            c_h_idx = arith.constant(idx_ty, height)

            c0_f32 = arith.constant(f32, 0.0)
            c1_f32 = arith.constant(f32, 1.0)
            cm1_f32 = arith.constant(f32, -1.0)
            c_neg_half_log2e = arith.constant(f32, float(_NEG_HALF_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_trans_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))
            c_s_eps = arith.constant(f32, 1e-8)
            c_grd_eps = arith.constant(f32, 1e-16)

            img_id = arith.divui(tile_global, arith.constant(i32, n_tiles_per_img))
            b_idx = arith.divui(img_id, arith.constant(i32, C))
            b_off_i32 = arith.muli(b_idx, arith.constant(i32, N_safe))
            local_tile = arith.remui(tile_global, arith.constant(i32, n_tiles_per_img))
            lt2 = arith.muli(arith.index_cast(idx_ty, local_tile), arith.constant(idx_ty, 2))
            elem_offset = memref_d.load(tpack_ir, [lt2])
            elem_count = memref_d.load(tpack_ir, [arith.addi(lt2, arith.constant(idx_ty, 1))])

            if_has_elem = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sgt, elem_count, c0_i32))
            with ir.InsertionPoint(if_has_elem.then_block):
                tile_idx = arith.index_cast(idx_ty, tile_global)
                if has_mask:
                    msk_raw = memref_d.load(msk_ir, [tile_idx])
                    tile_enabled = arith.cmpi(
                        arith.CmpIPredicate.ne, msk_raw, arith.constant(msk_raw.type, 0)
                    )
                else:
                    tile_enabled = c1_i1

                if has_pair_count:
                    pc_raw = memref_d.load(pc_ir, [arith.constant(idx_ty, 0)])
                    total_isects = _mlir_clamp_i32(pc_raw, c0_i32, c_nisects)
                else:
                    total_isects = c_nisects

                start_raw = memref_d.load(off_ir, [tile_idx])
                start = _mlir_clamp_i32(start_raw, c0_i32, total_isects)
                next_tg = arith.addi(tile_global, c1_i32)
                if_next = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.slt, next_tg, c_total_tiles),
                    [i32],
                    has_else=True,
                )
                with ir.InsertionPoint(if_next.then_block):
                    end_next = memref_d.load(off_ir, [arith.index_cast(idx_ty, next_tg)])
                    scf.yield_([arith.minsi(end_next, total_isects)])
                with ir.InsertionPoint(if_next.else_block):
                    scf.yield_([total_isects])
                end_cand = if_next.results[0]
                end = arith.select(
                    arith.andi(tile_enabled, arith.cmpi(arith.CmpIPredicate.sge, end_cand, start)),
                    end_cand,
                    start,
                )

                # Outer stripe loop over elements in this tile (256 elements per stripe)
                s_loop = scf.WhileOp([i32], [c0_i32])
                s_before = s_loop.before.blocks.append(i32)
                s_after = s_loop.after.blocks.append(i32)
                with ir.InsertionPoint(s_before):
                    scf.ConditionOp(
                        arith.cmpi(arith.CmpIPredicate.slt, s_before.arguments[0], elem_count),
                        [s_before.arguments[0]],
                    )
                with ir.InsertionPoint(s_after):
                    stripe = s_after.arguments[0]
                    loc_e = arith.addi(stripe, tid_i32)
                    in_elem = arith.cmpi(arith.CmpIPredicate.slt, loc_e, elem_count)

                    if_ray = scf.IfOp(
                        in_elem, [i32, f32, f32, f32, f32, f32, f32, i1], has_else=True
                    )
                    with ir.InsertionPoint(if_ray.then_block):
                        e_idx = arith.index_cast(idx_ty, arith.addi(elem_offset, loc_e))
                        e2 = arith.muli(e_idx, arith.constant(idx_ty, 2))
                        px = memref_d.load(t2e_ir, [e2])
                        py = memref_d.load(t2e_ir, [arith.addi(e2, arith.constant(idx_ty, 1))])
                        pix_idx_val = arith.addi(
                            arith.muli(
                                arith.addi(
                                    arith.muli(arith.index_cast(idx_ty, img_id), c_h_idx),
                                    arith.index_cast(idx_ty, py),
                                ),
                                c_w_idx,
                            ),
                            arith.index_cast(idx_ty, px),
                        )
                        pix_i32 = arith.index_cast(i32, pix_idx_val)
                        p3 = arith.muli(pix_idx_val, arith.constant(idx_ty, 3))
                        rv_raw = memref_d.load(rv_ir, [pix_idx_val])
                        r_ok_v = arith.cmpi(
                            arith.CmpIPredicate.ne, rv_raw, arith.constant(rv_raw.type, 0)
                        )
                        scf.yield_(
                            [
                                pix_i32,
                                memref_d.load(ro_ir, [p3]),
                                memref_d.load(ro_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]),
                                memref_d.load(ro_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]),
                                memref_d.load(rd_ir, [p3]),
                                memref_d.load(rd_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]),
                                memref_d.load(rd_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]),
                                r_ok_v,
                            ]
                        )
                    with ir.InsertionPoint(if_ray.else_block):
                        scf.yield_([c0_i32, c0_f32, c0_f32, c0_f32, c0_f32, c0_f32, c1_f32, c0_i1])
                    pix_i32, ro0, ro1, ro2, rd0, rd1, rd2, r_ok = list(if_ray.results)
                    alive0 = arith.andi(in_elem, r_ok)

                    # State: [T, last_local, cnt, alive, *acc(cdim), *(n_acc0..2 if return_normals)]
                    st_tys = [f32, i32, i32, i1, *([f32] * (cdim + n_nor_rows))]
                    st_init = [c1_f32, cm1_i32, c0_i32, alive0, *([c0_f32] * (cdim + n_nor_rows))]

                    if_has_g = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.slt, start, end), st_tys, has_else=True
                    )
                    with ir.InsertionPoint(if_has_g.then_block):
                        b_tys = [i32, i1, *st_tys]
                        b_loop = scf.WhileOp(b_tys, [start, c1_i1, *st_init])
                        b_before = b_loop.before.blocks.append(*b_tys)
                        b_after = b_loop.after.blocks.append(*b_tys)
                        with ir.InsertionPoint(b_before):
                            scf.ConditionOp(
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.slt, b_before.arguments[0], end),
                                    b_before.arguments[1],
                                ),
                                list(b_before.arguments),
                            )
                        with ir.InsertionPoint(b_after):
                            b_start = b_after.arguments[0]
                            st_cur = list(b_after.arguments[2:])
                            batch_len = arith.minsi(c_batch_i32, arith.subi(end, b_start))

                            def _st_s(row: int, val: ir.Value) -> None:
                                off = (
                                    tid
                                    if row == 0
                                    else arith.addi(arith.constant(idx_ty, row * fwd_batch), tid)
                                )
                                memref_d.store(val, s_attr_ir, [off])

                            if_pf = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.slt, tid_i32, batch_len)
                            )
                            with ir.InsertionPoint(if_pf.then_block):
                                flat_g = memref_d.load(
                                    fid_ir,
                                    [arith.index_cast(idx_ty, arith.addi(b_start, tid_i32))],
                                )
                                memref_d.store(flat_g, s_fgid_ir, [tid])
                                if_pg = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.sge, flat_g, c0_i32)
                                )
                                with ir.InsertionPoint(if_pg.then_block):
                                    bg_i32 = arith.addi(
                                        b_off_i32,
                                        arith.remui(flat_g, arith.constant(i32, N_safe)),
                                    )
                                    bg_idx = arith.index_cast(idx_ty, bg_i32)
                                    i64 = ir.IntegerType.get_signless(64)
                                    g4_i64 = arith.shli(
                                        arith.extsi(i64, bg_i32), arith.constant(i64, 2)
                                    )
                                    qw, qx, qy, qz = _ptx_ld_global_v4_f32(q_ir, g4_i64)
                                    _, _, _, _, _, r00, r01, r02, r10, r11, r12, r20, r21, r22 = (
                                        _mlir_quat_to_rot(qw, qx, qy, qz)
                                    )

                                    g3 = arith.muli(bg_idx, arith.constant(idx_ty, 3))
                                    s0 = memref_d.load(s_ir, [g3])
                                    s1 = memref_d.load(
                                        s_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                    )
                                    s2 = memref_d.load(
                                        s_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                    )
                                    is0 = _ptx_rcp_approx(_mlir_fmax_f32(s0, c_s_eps))
                                    is1 = _ptx_rcp_approx(_mlir_fmax_f32(s1, c_s_eps))
                                    is2 = _ptx_rcp_approx(_mlir_fmax_f32(s2, c_s_eps))

                                    _st_s(0, arith.mulf(r00, is0))
                                    _st_s(1, arith.mulf(r10, is0))
                                    _st_s(2, arith.mulf(r20, is0))
                                    _st_s(3, arith.mulf(r01, is1))
                                    _st_s(4, arith.mulf(r11, is1))
                                    _st_s(5, arith.mulf(r21, is1))
                                    _st_s(6, arith.mulf(r02, is2))
                                    _st_s(7, arith.mulf(r12, is2))
                                    _st_s(8, arith.mulf(r22, is2))
                                    _st_s(9, memref_d.load(m_ir, [g3]))
                                    _st_s(
                                        10,
                                        memref_d.load(
                                            m_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                        ),
                                    )
                                    _st_s(
                                        11,
                                        memref_d.load(
                                            m_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                        ),
                                    )
                                    fg_idx = arith.index_cast(idx_ty, flat_g)
                                    _st_s(12, memref_d.load(opa_ir, [fg_idx]))
                                    if use_hit_distance:
                                        _st_s(row_s, s0)
                                        _st_s(row_s + 1, s1)
                                        _st_s(row_s + 2, s2)
                                    if return_normals:
                                        _st_s(row_rn, r02)
                                        _st_s(row_rn + 1, r12)
                                        _st_s(row_rn + 2, r22)
                                    if cache_col and n_col_stored > 0:
                                        cb = (
                                            fg_idx
                                            if cdim == 1
                                            else arith.muli(fg_idx, arith.constant(idx_ty, cdim))
                                        )
                                        for c in range(n_col_stored):
                                            c_off = (
                                                cb
                                                if c == 0
                                                else arith.addi(cb, arith.constant(idx_ty, c))
                                            )
                                            _st_s(row_col + c, memref_d.load(col_ir, [c_off]))
                                    scf.yield_([])
                                scf.yield_([])
                            gpu_d.barrier()

                            # Inner warp-accelerated k loop
                            batch_off = arith.subi(b_start, start)
                            k_tys = [i32, *st_tys]
                            k_loop = scf.WhileOp(k_tys, [c0_i32, *st_cur])
                            k_before = k_loop.before.blocks.append(*k_tys)
                            k_after = k_loop.after.blocks.append(*k_tys)
                            with ir.InsertionPoint(k_before):
                                k_v = k_before.arguments[0]
                                any_w = _ptx_vote_any(k_before.arguments[4])
                                scf.ConditionOp(
                                    arith.andi(
                                        arith.cmpi(arith.CmpIPredicate.slt, k_v, batch_len),
                                        any_w,
                                    ),
                                    list(k_before.arguments),
                                )
                            with ir.InsertionPoint(k_after):
                                k_v = k_after.arguments[0]
                                T_v = k_after.arguments[1]
                                last_v = k_after.arguments[2]
                                cnt_v = k_after.arguments[3]
                                alive_v = k_after.arguments[4]
                                acc_v = list(k_after.arguments[5 : 5 + cdim])
                                n_acc_v = list(k_after.arguments[5 + cdim :])
                                k_idx = arith.index_cast(idx_ty, k_v)

                                def _ld_s(row: int) -> ir.Value:
                                    off = (
                                        k_idx
                                        if row == 0
                                        else arith.addi(
                                            arith.constant(idx_ty, row * fwd_batch), k_idx
                                        )
                                    )
                                    return memref_d.load(s_attr_ir, [off])

                                if_al = scf.IfOp(alive_v, st_tys, has_else=True)
                                with ir.InsertionPoint(if_al.then_block):
                                    flat_gk = memref_d.load(s_fgid_ir, [k_idx])
                                    if_okg = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.sge, flat_gk, c0_i32),
                                        st_tys,
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_okg.then_block):
                                        d0 = arith.subf(ro0, _ld_s(9))
                                        d1 = arith.subf(ro1, _ld_s(10))
                                        d2 = arith.subf(ro2, _ld_s(11))
                                        rs00, rs01, rs02 = _ld_s(0), _ld_s(1), _ld_s(2)
                                        rs10, rs11, rs12 = _ld_s(3), _ld_s(4), _ld_s(5)
                                        rs20, rs21, rs22 = _ld_s(6), _ld_s(7), _ld_s(8)
                                        gro0 = math_d.fma(
                                            rs00, d0, math_d.fma(rs01, d1, arith.mulf(rs02, d2))
                                        )
                                        gro1 = math_d.fma(
                                            rs10, d0, math_d.fma(rs11, d1, arith.mulf(rs12, d2))
                                        )
                                        gro2 = math_d.fma(
                                            rs20, d0, math_d.fma(rs21, d1, arith.mulf(rs22, d2))
                                        )
                                        grdr0 = math_d.fma(
                                            rs00, rd0, math_d.fma(rs01, rd1, arith.mulf(rs02, rd2))
                                        )
                                        grdr1 = math_d.fma(
                                            rs10, rd0, math_d.fma(rs11, rd1, arith.mulf(rs12, rd2))
                                        )
                                        grdr2 = math_d.fma(
                                            rs20, rd0, math_d.fma(rs21, rd1, arith.mulf(rs22, rd2))
                                        )
                                        grd_n2 = math_d.fma(
                                            grdr0,
                                            grdr0,
                                            math_d.fma(grdr1, grdr1, arith.mulf(grdr2, grdr2)),
                                        )
                                        grd_inv = _ptx_rsqrt_approx(
                                            _mlir_fmax_f32(grd_n2, c_grd_eps)
                                        )
                                        grd0 = arith.mulf(grdr0, grd_inv)
                                        grd1 = arith.mulf(grdr1, grd_inv)
                                        grd2 = arith.mulf(grdr2, grd_inv)
                                        t_hit = arith.negf(
                                            math_d.fma(
                                                grd0,
                                                gro0,
                                                math_d.fma(grd1, gro1, arith.mulf(grd2, gro2)),
                                            )
                                        )
                                        if_th = scf.IfOp(
                                            arith.cmpf(arith.CmpFPredicate.OGE, t_hit, c0_f32),
                                            st_tys,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_th.then_block):
                                            cx = arith.subf(
                                                arith.mulf(grd1, gro2), arith.mulf(grd2, gro1)
                                            )
                                            cy = arith.subf(
                                                arith.mulf(grd2, gro0), arith.mulf(grd0, gro2)
                                            )
                                            cz = arith.subf(
                                                arith.mulf(grd0, gro1), arith.mulf(grd1, gro0)
                                            )
                                            dist2 = math_d.fma(
                                                cx, cx, math_d.fma(cy, cy, arith.mulf(cz, cz))
                                            )
                                            vis = _ptx_ex2_approx(
                                                arith.mulf(c_neg_half_log2e, dist2)
                                            )
                                            alpha = _mlir_fmin_f32(
                                                c_max_alpha, arith.mulf(_ld_s(12), vis)
                                            )
                                            if_a = scf.IfOp(
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OGE, alpha, c_alpha_thr
                                                ),
                                                st_tys,
                                                has_else=True,
                                            )
                                            with ir.InsertionPoint(if_a.then_block):
                                                next_T = arith.mulf(T_v, arith.subf(c1_f32, alpha))
                                                if_stop = scf.IfOp(
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.OLE, next_T, c_trans_thr
                                                    ),
                                                    st_tys,
                                                    has_else=True,
                                                )
                                                with ir.InsertionPoint(if_stop.then_block):
                                                    scf.yield_(
                                                        [
                                                            T_v,
                                                            last_v,
                                                            cnt_v,
                                                            c0_i1,
                                                            *acc_v,
                                                            *n_acc_v,
                                                        ]
                                                    )
                                                with ir.InsertionPoint(if_stop.else_block):
                                                    fac = arith.mulf(alpha, T_v)
                                                    acc_new: list[ir.Value] = []
                                                    if not cache_col and n_col_stored > 0:
                                                        fg_k_idx = arith.index_cast(idx_ty, flat_gk)
                                                        col_base_k = arith.muli(
                                                            fg_k_idx, arith.constant(idx_ty, cdim)
                                                        )
                                                    else:
                                                        col_base_k = None
                                                    for c in range(cdim):
                                                        if use_hit_distance and c == cdim - 1:
                                                            hv0 = arith.mulf(
                                                                arith.mulf(_ld_s(row_s), grd0),
                                                                t_hit,
                                                            )
                                                            hv1 = arith.mulf(
                                                                arith.mulf(_ld_s(row_s + 1), grd1),
                                                                t_hit,
                                                            )
                                                            hv2 = arith.mulf(
                                                                arith.mulf(_ld_s(row_s + 2), grd2),
                                                                t_hit,
                                                            )
                                                            hd = math_d.sqrt(
                                                                math_d.fma(
                                                                    hv0,
                                                                    hv0,
                                                                    math_d.fma(
                                                                        hv1,
                                                                        hv1,
                                                                        arith.mulf(hv2, hv2),
                                                                    ),
                                                                )
                                                            )
                                                            acc_new.append(
                                                                math_d.fma(fac, hd, acc_v[c])
                                                            )
                                                        else:
                                                            if cache_col:
                                                                col_c = _ld_s(row_col + c)
                                                            else:
                                                                assert col_base_k is not None
                                                                c_off = (
                                                                    col_base_k
                                                                    if c == 0
                                                                    else arith.addi(
                                                                        col_base_k,
                                                                        arith.constant(idx_ty, c),
                                                                    )
                                                                )
                                                                col_c = memref_d.load(
                                                                    col_ir, [c_off]
                                                                )
                                                            acc_new.append(
                                                                math_d.fma(fac, col_c, acc_v[c])
                                                            )
                                                    n_acc_new: list[ir.Value] = []
                                                    if return_normals:
                                                        rn0 = _ld_s(row_rn)
                                                        rn1 = _ld_s(row_rn + 1)
                                                        rn2 = _ld_s(row_rn + 2)
                                                        ndot = math_d.fma(
                                                            rn0,
                                                            rd0,
                                                            math_d.fma(
                                                                rn1, rd1, arith.mulf(rn2, rd2)
                                                            ),
                                                        )
                                                        sgn = arith.select(
                                                            arith.cmpf(
                                                                arith.CmpFPredicate.OGT,
                                                                ndot,
                                                                c0_f32,
                                                            ),
                                                            cm1_f32,
                                                            c1_f32,
                                                        )
                                                        sfac = arith.mulf(fac, sgn)
                                                        n_acc_new = [
                                                            math_d.fma(sfac, rn0, n_acc_v[0]),
                                                            math_d.fma(sfac, rn1, n_acc_v[1]),
                                                            math_d.fma(sfac, rn2, n_acc_v[2]),
                                                        ]
                                                    scf.yield_(
                                                        [
                                                            next_T,
                                                            arith.addi(batch_off, k_v),
                                                            arith.addi(cnt_v, c1_i32),
                                                            c1_i1,
                                                            *acc_new,
                                                            *n_acc_new,
                                                        ]
                                                    )
                                                scf.yield_(list(if_stop.results))
                                            with ir.InsertionPoint(if_a.else_block):
                                                scf.yield_(
                                                    [T_v, last_v, cnt_v, c1_i1, *acc_v, *n_acc_v]
                                                )
                                            scf.yield_(list(if_a.results))
                                        with ir.InsertionPoint(if_th.else_block):
                                            scf.yield_(
                                                [T_v, last_v, cnt_v, c1_i1, *acc_v, *n_acc_v]
                                            )
                                        scf.yield_(list(if_th.results))
                                    with ir.InsertionPoint(if_okg.else_block):
                                        scf.yield_([T_v, last_v, cnt_v, c0_i1, *acc_v, *n_acc_v])
                                    scf.yield_(list(if_okg.results))
                                with ir.InsertionPoint(if_al.else_block):
                                    scf.yield_([T_v, last_v, cnt_v, c0_i1, *acc_v, *n_acc_v])
                                scf.yield_([arith.addi(k_v, c1_i32), *list(if_al.results)])

                            st_next = list(k_loop.results[1:])
                            block_active = _ptx_bar_red_or_cta(st_next[3])
                            scf.yield_([arith.addi(b_start, c_batch_i32), block_active, *st_next])
                        scf.yield_(list(b_loop.results[2:]))
                    with ir.InsertionPoint(if_has_g.else_block):
                        scf.yield_(st_init)

                    st_fin = list(if_has_g.results)
                    T_fin = st_fin[0]
                    last_fin = st_fin[1]
                    cnt_fin = st_fin[2]
                    acc_fin = st_fin[4 : 4 + cdim]
                    n_acc_fin = st_fin[4 + cdim :]

                    if_wr = scf.IfOp(in_elem)
                    with ir.InsertionPoint(if_wr.then_block):
                        p_idx = arith.index_cast(idx_ty, pix_i32)
                        rgb_base = (
                            p_idx if cdim == 1 else arith.muli(p_idx, arith.constant(idx_ty, cdim))
                        )
                        if has_bg:
                            bg_base = (
                                arith.index_cast(idx_ty, img_id)
                                if cdim == 1
                                else arith.muli(
                                    arith.index_cast(idx_ty, img_id), arith.constant(idx_ty, cdim)
                                )
                            )
                        else:
                            bg_base = None
                        for c in range(cdim):
                            val = acc_fin[c]
                            if has_bg:
                                assert bg_base is not None
                                b_off = (
                                    bg_base
                                    if c == 0
                                    else arith.addi(bg_base, arith.constant(idx_ty, c))
                                )
                                val = math_d.fma(T_fin, memref_d.load(bg_ir, [b_off]), val)
                            o_off = (
                                rgb_base
                                if c == 0
                                else arith.addi(rgb_base, arith.constant(idx_ty, c))
                            )
                            memref_d.store(val, out_rgb_ir, [o_off])
                        memref_d.store(arith.subf(c1_f32, T_fin), out_alpha_ir, [p_idx])
                        memref_d.store(T_fin, out_ft_ir, [p_idx])
                        memref_d.store(last_fin, out_ll_ir, [p_idx])
                        memref_d.store(cnt_fin, out_cnt_ir, [p_idx])
                        if return_normals:
                            p3 = arith.muli(p_idx, arith.constant(idx_ty, 3))
                            memref_d.store(n_acc_fin[0], out_nor_ir, [p3])
                            memref_d.store(
                                n_acc_fin[1],
                                out_nor_ir,
                                [arith.addi(p3, arith.constant(idx_ty, 1))],
                            )
                            memref_d.store(
                                n_acc_fin[2],
                                out_nor_ir,
                                [arith.addi(p3, arith.constant(idx_ty, 2))],
                            )
                        scf.yield_([])

                    gpu_d.barrier()
                    scf.yield_([arith.addi(stripe, c256_i32)])
                scf.yield_([])

        _run_fwd(*ro_refs, *out_refs, s_fgid_ref, s_attr_ref, tile_global_arg)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_pix * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix * 3 if return_normals else 1,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.int32),
            jax.ShapeDtypeStruct((n_pix,), jnp.int32),
        ),
        grid=(total_tiles,),
        input_output_aliases={n_ro + i: i for i in range(n_out)},
        scratch_types=(
            plgpu.SMEM((fwd_batch,), jnp.int32),
            plgpu.SMEM((n_attr * fwd_batch,), jnp.float32),
        ),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(
        m_1d,
        q_1d,
        s_1d,
        col_1d,
        opa_1d,
        ro_1d,
        rd_1d,
        rv_1d,
        tpack_1d,
        t2e_1d,
        off_1d,
        fid_1d,
        bg_1d,
        msk_1d,
        pc_1d,
        *init_bufs,
    )
