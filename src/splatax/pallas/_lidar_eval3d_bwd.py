# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU spinning-LiDAR Eval3D backward kernel."""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import mosaic_gpu as plgpu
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
    MIN_ONE_MINUS_ALPHA,
)
from ._lidar_eval3d_fwd import _NEG_HALF_LOG2E
from ._lidar_isect import (
    _mlir_fmax_f32 as _mlir_fmax_f32,
    _mlir_fmin_f32 as _mlir_fmin_f32,
)
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _emit_atomic_add_elem,
    _extract_splat,
    _ptx_ex2_approx,
    _ptx_ld_global_v4_f32,
    _ptx_rcp_approx,
    _ptx_rsqrt_approx,
    _ptx_vote_any,
    _shfl_bfly,
    mgpu_call,
    mgpu_program_id,
    mgpu_zero_buffers,
)
from ._mlir_math import (
    _mlir_gq_from_vr,
    _mlir_quat_to_rot,
    _mlir_warp_max_i32,
    _mlir_warp_sum_f32,
)


def _mlir_bfly_reduce_11_and_atomic(
    grads: Sequence[ir.Value],
    lane: ir.Value,
    bg_idx: ir.Value,
    flat_g: ir.Value,
    g_m_ir: ir.Value,
    g_q_ir: ir.Value,
    g_s_ir: ir.Value,
    g_opa_ir: ir.Value,
) -> None:
    """Butterfly-packed warp sum of 11 geometric grads (16 shuffles) + parallel relaxed atomics."""
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0_i32 = arith.constant(i32, 0)
    c1_i32 = arith.constant(i32, 1)
    c3_i32 = arith.constant(i32, 3)
    c4_i32 = arith.constant(i32, 4)
    c7_i32 = arith.constant(i32, 7)
    c10_i32 = arith.constant(i32, 10)
    c0_f32 = arith.constant(f32, 0.0)

    level: list[ir.Value] = list(grads) + [c0_f32] * 5
    for step in range(4):
        bit = 4 - step
        delta = 1 << bit
        half = len(level) // 2
        upper = arith.cmpi(
            arith.CmpIPredicate.ne,
            arith.andi(arith.shrui(lane, arith.constant(i32, bit)), c1_i32),
            c0_i32,
        )
        merged: list[ir.Value] = []
        for j in range(half):
            a_v, b_v = level[j], level[j + half]
            keep = arith.select(upper, b_v, a_v)
            send = arith.select(upper, a_v, b_v)
            merged.append(arith.addf(keep, _shfl_bfly(send, delta)))
        level = merged
    val = arith.addf(level[0], _shfl_bfly(level[0], 1))

    is_even = arith.cmpi(arith.CmpIPredicate.eq, arith.andi(lane, c1_i32), c0_i32)
    f_i32 = arith.shrui(lane, c1_i32)
    do_emit = arith.andi(
        arith.andi(is_even, arith.cmpi(arith.CmpIPredicate.sle, f_i32, c10_i32)),
        arith.cmpf(arith.CmpFPredicate.ONE, val, c0_f32),
    )
    if_em = scf.IfOp(do_emit)
    with ir.InsertionPoint(if_em.then_block):
        if_m = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, f_i32, c3_i32), has_else=True)
        with ir.InsertionPoint(if_m.then_block):
            _emit_atomic_add_elem(g_m_ir, arith.addi(arith.muli(bg_idx, c3_i32), f_i32), val, True)
            scf.yield_([])
        with ir.InsertionPoint(if_m.else_block):
            if_q = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, f_i32, c7_i32), has_else=True)
            with ir.InsertionPoint(if_q.then_block):
                _emit_atomic_add_elem(
                    g_q_ir,
                    arith.addi(arith.muli(bg_idx, c4_i32), arith.subi(f_i32, c3_i32)),
                    val,
                    True,
                )
                scf.yield_([])
            with ir.InsertionPoint(if_q.else_block):
                if_s = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, f_i32, c10_i32), has_else=True)
                with ir.InsertionPoint(if_s.then_block):
                    _emit_atomic_add_elem(
                        g_s_ir,
                        arith.addi(arith.muli(bg_idx, c3_i32), arith.subi(f_i32, c7_i32)),
                        val,
                        True,
                    )
                    scf.yield_([])
                with ir.InsertionPoint(if_s.else_block):
                    _emit_atomic_add_elem(g_opa_ir, flat_g, val, True)
                    scf.yield_([])
                scf.yield_([])
            scf.yield_([])
        scf.yield_([])


def _eval3d_lidar_bwd_pallas(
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
    ft_1d: Array,
    ll_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    v_rnor_1d: Array,
    *,
    B: int,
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
    compute_ray_grad: bool,
    has_rgb_grad: bool,
    has_alpha_grad: bool,
    has_normal_grad: bool,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """256-thread Pallas Mosaic GPU Eval3D LiDAR analytical backward kernel for cdim <= 64."""
    bn = max(B * N_safe, 1)
    in_c = max(n_imgs * N_safe, 1)
    n_pix = max(n_imgs * height * width, 1)
    total_tiles = n_imgs * n_tiles_per_img
    bwd_batch = 64
    cache_col = cdim <= 16 and has_rgb_grad
    reg_vr = cdim <= 16 and has_rgb_grad
    eff_hit_dist = use_hit_distance and has_rgb_grad
    eff_normal_grad = return_normals and has_normal_grad
    n_col_stored = (cdim - 1 if use_hit_distance else cdim) if has_rgb_grad else 0
    # SoA SMEM rows: [0..8]=R, [9..11]=is, [12..14]=s, [15..17]=m, [18..22]=(w,x,y,z,q_inv), [23]=op, [24..]=col?
    row_col = 24
    n_bwd_attr = row_col + (n_col_stored if cache_col else 0)

    out_sizes = (
        bn * 3,
        bn * 4,
        bn * 3,
        in_c * cdim,
        in_c,
        n_imgs * cdim if has_bg else 1,
        n_pix * 3 if compute_ray_grad else 1,
        n_pix * 3 if compute_ray_grad else 1,
    )
    zero_bufs = mgpu_zero_buffers(out_sizes)
    if not (has_rgb_grad or has_alpha_grad or eff_normal_grad):
        return zero_bufs

    n_ro = 19
    n_out = 8

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_out : n_ro + 2 * n_out]
        s_fgid_ref, s_wmax_ref, s_attr_ref = k_args[n_ro + 2 * n_out :]
        tile_global_arg = mgpu_program_id(0)

        @plgpu.inline_mgpu(
            arg_types=(
                *((_REF_RO,) * n_ro),
                *((_REF_RW,) * n_out),
                _REF_RW,
                _REF_RW,
                _REF_RW,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run_bwd(ctx, *ir_args):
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
                ft_ir,
                ll_ir,
                vrgb_ir,
                va_ir,
                vnor_ir,
            ) = ir_args[:n_ro]
            g_m_ir, g_q_ir, g_s_ir, g_col_ir, g_opa_ir, g_bg_ir, g_ro_ir, g_rd_ir = ir_args[
                n_ro : n_ro + n_out
            ]
            s_fgid_ir = ir_args[n_ro + n_out]
            s_wmax_ir = ir_args[n_ro + n_out + 1]
            s_attr_ir = ir_args[n_ro + n_out + 2]
            tile_global = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            lane = arith.andi(tid_i32, arith.constant(i32, 31))
            warp = arith.shrui(tid_i32, arith.constant(i32, 5))
            warp_idx = arith.index_cast(idx_ty, warp)

            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            c256_i32 = arith.constant(i32, 256)
            c_batch_i32 = arith.constant(i32, bwd_batch)
            c_nisects = arith.constant(i32, n_isects)
            c_cdim_i32 = arith.constant(i32, cdim)
            c_w_idx = arith.constant(idx_ty, width)
            c_h_idx = arith.constant(idx_ty, height)
            is_l0 = arith.cmpi(arith.CmpIPredicate.eq, lane, c0_i32)

            c0_f32 = arith.constant(f32, 0.0)
            c1_f32 = arith.constant(f32, 1.0)
            cm05_f32 = arith.constant(f32, -0.5)
            cm1_f32 = arith.constant(f32, -1.0)
            c2_f32 = arith.constant(f32, 2.0)
            c_neg_half_log2e = arith.constant(f32, float(_NEG_HALF_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_min_oma = arith.constant(f32, float(MIN_ONE_MINUS_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_s_eps = arith.constant(f32, 1e-8)
            c_hd_eps = arith.constant(f32, 1e-12)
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
                start = memref_d.load(off_ir, [tile_idx])
                bg_base_i32 = img_id if cdim == 1 else arith.muli(img_id, c_cdim_i32)
                bg_base_idx = arith.index_cast(idx_ty, bg_base_i32)

                # Outer stripe loop over elements in this tile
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

                    # Load pixel index, T_final, ray geometry, last_loc, v_a, v_normals
                    # [pix_i32, T_final, active_pix, last_loc, ro0..2, rd0..2, v_a, vn0..2]
                    pix_res_tys = [
                        i32,
                        f32,
                        i1,
                        i32,
                        f32,
                        f32,
                        f32,
                        f32,
                        f32,
                        f32,
                        f32,
                        f32,
                        f32,
                        f32,
                    ]
                    if_pix = scf.IfOp(in_elem, pix_res_tys, has_else=True)
                    with ir.InsertionPoint(if_pix.then_block):
                        e_idx = arith.index_cast(idx_ty, arith.addi(elem_offset, loc_e))
                        e2 = arith.muli(e_idx, arith.constant(idx_ty, 2))
                        px = memref_d.load(t2e_ir, [e2])
                        py = memref_d.load(t2e_ir, [arith.addi(e2, arith.constant(idx_ty, 1))])
                        pix_idx_v = arith.addi(
                            arith.muli(
                                arith.addi(
                                    arith.muli(arith.index_cast(idx_ty, img_id), c_h_idx),
                                    arith.index_cast(idx_ty, py),
                                ),
                                c_w_idx,
                            ),
                            arith.index_cast(idx_ty, px),
                        )
                        pix_i32_v = arith.index_cast(i32, pix_idx_v)
                        tf_v = memref_d.load(ft_ir, [pix_idx_v])
                        rv_raw = memref_d.load(rv_ir, [pix_idx_v])
                        rv_ok = arith.cmpi(
                            arith.CmpIPredicate.ne, rv_raw, arith.constant(rv_raw.type, 0)
                        )
                        act_v = arith.andi(rv_ok, tile_enabled)
                        if_act = scf.IfOp(
                            act_v,
                            [i32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32],
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_act.then_block):
                            p3 = arith.muli(pix_idx_v, arith.constant(idx_ty, 3))
                            ll_v = memref_d.load(ll_ir, [pix_idx_v])
                            va_v = memref_d.load(va_ir, [pix_idx_v]) if has_alpha_grad else c0_f32
                            if eff_normal_grad:
                                vn0_v = memref_d.load(vnor_ir, [p3])
                                vn1_v = memref_d.load(
                                    vnor_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]
                                )
                                vn2_v = memref_d.load(
                                    vnor_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]
                                )
                            else:
                                vn0_v = vn1_v = vn2_v = c0_f32
                            scf.yield_(
                                [
                                    ll_v,
                                    memref_d.load(ro_ir, [p3]),
                                    memref_d.load(
                                        ro_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]
                                    ),
                                    memref_d.load(
                                        ro_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]
                                    ),
                                    memref_d.load(rd_ir, [p3]),
                                    memref_d.load(
                                        rd_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]
                                    ),
                                    memref_d.load(
                                        rd_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]
                                    ),
                                    va_v,
                                    vn0_v,
                                    vn1_v,
                                    vn2_v,
                                ]
                            )
                        with ir.InsertionPoint(if_act.else_block):
                            scf.yield_(
                                [
                                    cm1_i32,
                                    c0_f32,
                                    c0_f32,
                                    c0_f32,
                                    c0_f32,
                                    c0_f32,
                                    c1_f32,
                                    c0_f32,
                                    c0_f32,
                                    c0_f32,
                                    c0_f32,
                                ]
                            )
                        scf.yield_([pix_i32_v, tf_v, act_v, *list(if_act.results)])
                    with ir.InsertionPoint(if_pix.else_block):
                        scf.yield_(
                            [
                                c0_i32,
                                c1_f32,
                                c0_i1,
                                cm1_i32,
                                c0_f32,
                                c0_f32,
                                c0_f32,
                                c0_f32,
                                c0_f32,
                                c1_f32,
                                c0_f32,
                                c0_f32,
                                c0_f32,
                                c0_f32,
                            ]
                        )
                    (
                        pix_i32,
                        T_final,
                        active_pix,
                        last_loc,
                        ro0,
                        ro1,
                        ro2,
                        rd0,
                        rd1,
                        rd2,
                        v_a,
                        vn0,
                        vn1,
                        vn2,
                    ) = list(if_pix.results)
                    pix_idx_val = arith.index_cast(idx_ty, pix_i32)
                    vrgb_base = (
                        pix_idx_val
                        if cdim == 1
                        else arith.muli(pix_idx_val, arith.constant(idx_ty, cdim))
                    )

                    # Load v_rgb (keep in registers if cdim <= 16) and compute bg_dot & g_bg atomics
                    bg_dot = c0_f32
                    vr_regs: list[ir.Value] = []
                    if has_rgb_grad and (reg_vr or has_bg):
                        for c in range(cdim):
                            if_vc = scf.IfOp(in_elem, [f32], has_else=True)
                            with ir.InsertionPoint(if_vc.then_block):
                                off_c = (
                                    vrgb_base
                                    if c == 0
                                    else arith.addi(vrgb_base, arith.constant(idx_ty, c))
                                )
                                scf.yield_([memref_d.load(vrgb_ir, [off_c])])
                            with ir.InsertionPoint(if_vc.else_block):
                                scf.yield_([c0_f32])
                            v_c = if_vc.results[0]
                            if reg_vr:
                                vr_regs.append(v_c)
                            if has_bg:
                                b_off = (
                                    bg_base_idx
                                    if c == 0
                                    else arith.addi(bg_base_idx, arith.constant(idx_ty, c))
                                )
                                bg_c = memref_d.load(bg_ir, [b_off])
                                bg_dot = math_d.fma(bg_c, v_c, bg_dot)
                                bg_sum = _mlir_warp_sum_f32(arith.mulf(T_final, v_c))
                                if_bg_em = scf.IfOp(
                                    arith.andi(
                                        is_l0, arith.cmpf(arith.CmpFPredicate.ONE, bg_sum, c0_f32)
                                    )
                                )
                                with ir.InsertionPoint(if_bg_em.then_block):
                                    dst_bg = (
                                        bg_base_i32
                                        if c == 0
                                        else arith.addi(bg_base_i32, arith.constant(i32, c))
                                    )
                                    _emit_atomic_add_elem(g_bg_ir, dst_bg, bg_sum, True)
                                    scf.yield_([])

                    # CTA-wide max last_loc (8 warps for 256 threads)
                    w_max = _mlir_warp_max_i32(arith.select(active_pix, last_loc, cm1_i32))
                    if_l0_mx = scf.IfOp(is_l0)
                    with ir.InsertionPoint(if_l0_mx.then_block):
                        memref_d.store(w_max, s_wmax_ir, [warp_idx])
                        scf.yield_([])
                    gpu_d.barrier()
                    tile_max = memref_d.load(s_wmax_ir, [arith.constant(idx_ty, 0)])
                    for w_i in range(1, 8):
                        tile_max = arith.maxsi(
                            tile_max, memref_d.load(s_wmax_ir, [arith.constant(idx_ty, w_i)])
                        )

                    # Loop-carried state across chunks and k:
                    # [T, *buf(cdim if has_rgb_grad else 0), *(buf_n0..2 if eff_normal_grad), *(gro0..2, grd0..2 if compute_ray_grad)]
                    n_buf = cdim if has_rgb_grad else 0
                    n_bn = 3 if eff_normal_grad else 0
                    n_rg = 6 if compute_ray_grad else 0
                    st_f_cnt = 1 + n_buf + n_bn + n_rg
                    st_tys = [f32] * st_f_cnt
                    st_init = [T_final, *([c0_f32] * (st_f_cnt - 1))]
                    va_minus_bg = arith.subf(v_a, bg_dot)

                    chunk_end0 = arith.addi(tile_max, c1_i32)
                    c_tys = [i32, *st_tys]
                    c_loop = scf.WhileOp(c_tys, [chunk_end0, *st_init])
                    c_before = c_loop.before.blocks.append(*c_tys)
                    c_after = c_loop.after.blocks.append(*c_tys)
                    with ir.InsertionPoint(c_before):
                        scf.ConditionOp(
                            arith.cmpi(arith.CmpIPredicate.sgt, c_before.arguments[0], c0_i32),
                            list(c_before.arguments),
                        )
                    with ir.InsertionPoint(c_after):
                        chunk_end = c_after.arguments[0]
                        st_c = list(c_after.arguments[1:])
                        chunk_start = arith.maxsi(c0_i32, arith.subi(chunk_end, c_batch_i32))
                        chunk_len = arith.subi(chunk_end, chunk_start)

                        def _st_b(row: int, val: ir.Value) -> None:
                            off = (
                                tid
                                if row == 0
                                else arith.addi(arith.constant(idx_ty, row * bwd_batch), tid)
                            )
                            memref_d.store(val, s_attr_ir, [off])

                        if_pf = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, chunk_len))
                        with ir.InsertionPoint(if_pf.then_block):
                            g_pos = arith.addi(arith.addi(start, chunk_start), tid_i32)
                            if_gp = scf.IfOp(
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.sge, g_pos, c0_i32),
                                    arith.cmpi(arith.CmpIPredicate.slt, g_pos, c_nisects),
                                ),
                                [i32],
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_gp.then_block):
                                scf.yield_(
                                    [memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])]
                                )
                            with ir.InsertionPoint(if_gp.else_block):
                                scf.yield_([cm1_i32])
                            flat_g = if_gp.results[0]
                            memref_d.store(flat_g, s_fgid_ir, [tid])
                            if_pg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, flat_g, c0_i32))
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
                                q_inv, w, x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22 = (
                                    _mlir_quat_to_rot(qw, qx, qy, qz)
                                )
                                _st_b(0, r00)
                                _st_b(1, r01)
                                _st_b(2, r02)
                                _st_b(3, r10)
                                _st_b(4, r11)
                                _st_b(5, r12)
                                _st_b(6, r20)
                                _st_b(7, r21)
                                _st_b(8, r22)

                                g3 = arith.muli(bg_idx, arith.constant(idx_ty, 3))
                                s0 = memref_d.load(s_ir, [g3])
                                s1 = memref_d.load(
                                    s_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                )
                                s2 = memref_d.load(
                                    s_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                )
                                _st_b(9, _ptx_rcp_approx(_mlir_fmax_f32(s0, c_s_eps)))
                                _st_b(10, _ptx_rcp_approx(_mlir_fmax_f32(s1, c_s_eps)))
                                _st_b(11, _ptx_rcp_approx(_mlir_fmax_f32(s2, c_s_eps)))
                                _st_b(12, s0)
                                _st_b(13, s1)
                                _st_b(14, s2)
                                _st_b(15, memref_d.load(m_ir, [g3]))
                                _st_b(
                                    16,
                                    memref_d.load(
                                        m_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                    ),
                                )
                                _st_b(
                                    17,
                                    memref_d.load(
                                        m_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                    ),
                                )
                                _st_b(18, w)
                                _st_b(19, x)
                                _st_b(20, y)
                                _st_b(21, z)
                                _st_b(22, q_inv)
                                fg_idx = arith.index_cast(idx_ty, flat_g)
                                _st_b(23, memref_d.load(opa_ir, [fg_idx]))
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
                                        _st_b(row_col + c, memref_d.load(col_ir, [c_off]))
                                scf.yield_([])
                            scf.yield_([])
                        gpu_d.barrier()

                        # Warp-uniform reverse loop over k
                        k0 = arith.select(
                            arith.cmpi(arith.CmpIPredicate.sle, chunk_start, w_max),
                            arith.minsi(
                                arith.subi(chunk_len, c1_i32), arith.subi(w_max, chunk_start)
                            ),
                            cm1_i32,
                        )
                        k_tys = [i32, *st_tys]
                        k_loop = scf.WhileOp(k_tys, [k0, *st_c])
                        k_before = k_loop.before.blocks.append(*k_tys)
                        k_after = k_loop.after.blocks.append(*k_tys)
                        with ir.InsertionPoint(k_before):
                            scf.ConditionOp(
                                arith.cmpi(arith.CmpIPredicate.sge, k_before.arguments[0], c0_i32),
                                list(k_before.arguments),
                            )
                        with ir.InsertionPoint(k_after):
                            k_v = k_after.arguments[0]
                            st_k = list(k_after.arguments[1:])
                            T_v = st_k[0]
                            buf_v = st_k[1 : 1 + n_buf]
                            bn_v = st_k[1 + n_buf : 1 + n_buf + n_bn]
                            rg_v = st_k[1 + n_buf + n_bn :]

                            k_idx = arith.index_cast(idx_ty, k_v)
                            flat_gk = memref_d.load(s_fgid_ir, [k_idx])
                            loc_idx = arith.addi(chunk_start, k_v)

                            def _ld_b(row: int) -> ir.Value:
                                off = (
                                    k_idx
                                    if row == 0
                                    else arith.addi(arith.constant(idx_ty, row * bwd_batch), k_idx)
                                )
                                return memref_d.load(s_attr_ir, [off])

                            if_fgk = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.sge, flat_gk, c0_i32),
                                st_tys,
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_fgk.then_block):
                                r00, r01, r02 = _ld_b(0), _ld_b(1), _ld_b(2)
                                r10, r11, r12 = _ld_b(3), _ld_b(4), _ld_b(5)
                                r20, r21, r22 = _ld_b(6), _ld_b(7), _ld_b(8)
                                is0, is1, is2 = _ld_b(9), _ld_b(10), _ld_b(11)
                                m0, m1, m2 = _ld_b(15), _ld_b(16), _ld_b(17)
                                op_k = _ld_b(23)

                                # Evaluate hit for active pixels with loc_idx <= last_loc
                                # [hit, alpha, raw_alpha, vis, t_hit, d0..2, gro0..2, grdr0..2, grd_inv, grd0..2, cx, cy, cz]
                                eval_tys = [i1, *([f32] * 20)]
                                can_eval = arith.andi(
                                    active_pix,
                                    arith.cmpi(arith.CmpIPredicate.sle, loc_idx, last_loc),
                                )
                                if_ev = scf.IfOp(can_eval, eval_tys, has_else=True)
                                with ir.InsertionPoint(if_ev.then_block):
                                    d0 = arith.subf(ro0, m0)
                                    d1 = arith.subf(ro1, m1)
                                    d2 = arith.subf(ro2, m2)
                                    gro0 = arith.mulf(
                                        math_d.fma(
                                            r00, d0, math_d.fma(r10, d1, arith.mulf(r20, d2))
                                        ),
                                        is0,
                                    )
                                    gro1 = arith.mulf(
                                        math_d.fma(
                                            r01, d0, math_d.fma(r11, d1, arith.mulf(r21, d2))
                                        ),
                                        is1,
                                    )
                                    gro2 = arith.mulf(
                                        math_d.fma(
                                            r02, d0, math_d.fma(r12, d1, arith.mulf(r22, d2))
                                        ),
                                        is2,
                                    )
                                    grdr0 = arith.mulf(
                                        math_d.fma(
                                            r00, rd0, math_d.fma(r10, rd1, arith.mulf(r20, rd2))
                                        ),
                                        is0,
                                    )
                                    grdr1 = arith.mulf(
                                        math_d.fma(
                                            r01, rd0, math_d.fma(r11, rd1, arith.mulf(r21, rd2))
                                        ),
                                        is1,
                                    )
                                    grdr2 = arith.mulf(
                                        math_d.fma(
                                            r02, rd0, math_d.fma(r12, rd1, arith.mulf(r22, rd2))
                                        ),
                                        is2,
                                    )
                                    grd_n2 = math_d.fma(
                                        grdr0,
                                        grdr0,
                                        math_d.fma(grdr1, grdr1, arith.mulf(grdr2, grdr2)),
                                    )
                                    grd_inv = _ptx_rsqrt_approx(_mlir_fmax_f32(grd_n2, c_grd_eps))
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
                                        eval_tys,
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
                                        vis = _ptx_ex2_approx(arith.mulf(c_neg_half_log2e, dist2))
                                        raw_alpha = arith.mulf(op_k, vis)
                                        alpha = _mlir_fmin_f32(c_max_alpha, raw_alpha)
                                        hit_v = arith.cmpf(
                                            arith.CmpFPredicate.OGE, alpha, c_alpha_thr
                                        )
                                        scf.yield_(
                                            [
                                                hit_v,
                                                alpha,
                                                raw_alpha,
                                                vis,
                                                t_hit,
                                                d0,
                                                d1,
                                                d2,
                                                gro0,
                                                gro1,
                                                gro2,
                                                grdr0,
                                                grdr1,
                                                grdr2,
                                                grd_inv,
                                                grd0,
                                                grd1,
                                                grd2,
                                                cx,
                                                cy,
                                                cz,
                                            ]
                                        )
                                    with ir.InsertionPoint(if_th.else_block):
                                        scf.yield_([c0_i1, *([c0_f32] * 20)])
                                    scf.yield_(list(if_th.results))
                                with ir.InsertionPoint(if_ev.else_block):
                                    scf.yield_([c0_i1, *([c0_f32] * 20)])

                                (
                                    hit,
                                    alpha,
                                    raw_alpha,
                                    vis,
                                    t_hit,
                                    d0,
                                    d1,
                                    d2,
                                    gro0,
                                    gro1,
                                    gro2,
                                    grdr0,
                                    grdr1,
                                    grdr2,
                                    grd_inv,
                                    grd0,
                                    grd1,
                                    grd2,
                                    cx,
                                    cy,
                                    cz,
                                ) = list(if_ev.results)

                                if_any_hit = scf.IfOp(_ptx_vote_any(hit), st_tys, has_else=True)
                                with ir.InsertionPoint(if_any_hit.then_block):
                                    bg_idx_k = arith.addi(
                                        b_off_i32,
                                        arith.remui(flat_gk, arith.constant(i32, N_safe)),
                                    )
                                    s0, s1, s2 = _ld_b(12), _ld_b(13), _ld_b(14)
                                    w, x, y, z, q_inv = (
                                        _ld_b(18),
                                        _ld_b(19),
                                        _ld_b(20),
                                        _ld_b(21),
                                        _ld_b(22),
                                    )

                                    # Step 1: update T, compute ra, T_b, fac, initial va_term
                                    ra = _ptx_rcp_approx(
                                        _mlir_fmax_f32(c_min_oma, arith.subf(c1_f32, alpha))
                                    )
                                    T_b = arith.select(hit, arith.mulf(T_v, ra), T_v)
                                    fac = arith.select(hit, arith.mulf(alpha, T_b), c0_f32)
                                    va_term = arith.select(
                                        hit,
                                        arith.mulf(arith.mulf(T_final, ra), va_minus_bg),
                                        c0_f32,
                                    )

                                    # Step 2: per-channel va_term, buf update, and immediate warp-reduced g_col atomic
                                    buf_new: list[ir.Value] = []
                                    hv0 = hv1 = hv2 = hd = vr_last = c0_f32
                                    if has_rgb_grad:
                                        fg_k_idx = arith.index_cast(idx_ty, flat_gk)
                                        col_base_g = (
                                            fg_k_idx
                                            if cdim == 1
                                            else arith.muli(fg_k_idx, arith.constant(idx_ty, cdim))
                                        )
                                        col_base_i32 = (
                                            flat_gk
                                            if cdim == 1
                                            else arith.muli(flat_gk, c_cdim_i32)
                                        )
                                        for c in range(cdim):
                                            if reg_vr:
                                                vr_c = vr_regs[c]
                                            else:
                                                if_vrc = scf.IfOp(hit, [f32], has_else=True)
                                                with ir.InsertionPoint(if_vrc.then_block):
                                                    off_c = (
                                                        vrgb_base
                                                        if c == 0
                                                        else arith.addi(
                                                            vrgb_base, arith.constant(idx_ty, c)
                                                        )
                                                    )
                                                    scf.yield_([memref_d.load(vrgb_ir, [off_c])])
                                                with ir.InsertionPoint(if_vrc.else_block):
                                                    scf.yield_([c0_f32])
                                                vr_c = if_vrc.results[0]

                                            if use_hit_distance and c == cdim - 1:
                                                vr_last = vr_c
                                                hv0 = arith.mulf(arith.mulf(s0, grd0), t_hit)
                                                hv1 = arith.mulf(arith.mulf(s1, grd1), t_hit)
                                                hv2 = arith.mulf(arith.mulf(s2, grd2), t_hit)
                                                hd = math_d.sqrt(
                                                    math_d.fma(
                                                        hv0,
                                                        hv0,
                                                        math_d.fma(hv1, hv1, arith.mulf(hv2, hv2)),
                                                    )
                                                )
                                                term_c = arith.mulf(
                                                    arith.subf(
                                                        arith.mulf(hd, T_b),
                                                        arith.mulf(buf_v[c], ra),
                                                    ),
                                                    vr_c,
                                                )
                                                va_term = arith.select(
                                                    hit, arith.addf(va_term, term_c), va_term
                                                )
                                                buf_new.append(math_d.fma(hd, fac, buf_v[c]))
                                            else:
                                                if cache_col:
                                                    col_c = _ld_b(row_col + c)
                                                else:
                                                    c_off = (
                                                        col_base_g
                                                        if c == 0
                                                        else arith.addi(
                                                            col_base_g, arith.constant(idx_ty, c)
                                                        )
                                                    )
                                                    col_c = memref_d.load(col_ir, [c_off])
                                                gc_c = arith.mulf(fac, vr_c)
                                                term_c = arith.mulf(
                                                    arith.subf(
                                                        arith.mulf(col_c, T_b),
                                                        arith.mulf(buf_v[c], ra),
                                                    ),
                                                    vr_c,
                                                )
                                                va_term = arith.select(
                                                    hit, arith.addf(va_term, term_c), va_term
                                                )
                                                buf_new.append(math_d.fma(col_c, fac, buf_v[c]))
                                                gc_sum = _mlir_warp_sum_f32(gc_c)
                                                if_gc = scf.IfOp(
                                                    arith.andi(
                                                        is_l0,
                                                        arith.cmpf(
                                                            arith.CmpFPredicate.ONE, gc_sum, c0_f32
                                                        ),
                                                    )
                                                )
                                                with ir.InsertionPoint(if_gc.then_block):
                                                    dst_c = (
                                                        col_base_i32
                                                        if c == 0
                                                        else arith.addi(
                                                            col_base_i32, arith.constant(i32, c)
                                                        )
                                                    )
                                                    _emit_atomic_add_elem(
                                                        g_col_ir, dst_c, gc_sum, True
                                                    )
                                                    scf.yield_([])

                                    # Step 3: per-hit geometric gradients + normal & ray state updates
                                    geom_tys = [f32] * (11 + n_bn + n_rg)
                                    if_h = scf.IfOp(hit, geom_tys, has_else=True)
                                    with ir.InsertionPoint(if_h.then_block):
                                        va_t = va_term
                                        sign_n = c1_f32
                                        bn_out: list[ir.Value] = []
                                        if eff_normal_grad:
                                            ndot = math_d.fma(
                                                r02, rd0, math_d.fma(r12, rd1, arith.mulf(r22, rd2))
                                            )
                                            sign_n = arith.select(
                                                arith.cmpf(arith.CmpFPredicate.OGT, ndot, c0_f32),
                                                cm1_f32,
                                                c1_f32,
                                            )
                                            nv0 = arith.mulf(sign_n, r02)
                                            nv1 = arith.mulf(sign_n, r12)
                                            nv2 = arith.mulf(sign_n, r22)
                                            va_t = math_d.fma(
                                                arith.subf(
                                                    arith.mulf(nv0, T_b), arith.mulf(bn_v[0], ra)
                                                ),
                                                vn0,
                                                va_t,
                                            )
                                            va_t = math_d.fma(
                                                arith.subf(
                                                    arith.mulf(nv1, T_b), arith.mulf(bn_v[1], ra)
                                                ),
                                                vn1,
                                                va_t,
                                            )
                                            va_t = math_d.fma(
                                                arith.subf(
                                                    arith.mulf(nv2, T_b), arith.mulf(bn_v[2], ra)
                                                ),
                                                vn2,
                                                va_t,
                                            )
                                            bn_out = [
                                                math_d.fma(nv0, fac, bn_v[0]),
                                                math_d.fma(nv1, fac, bn_v[1]),
                                                math_d.fma(nv2, fac, bn_v[2]),
                                            ]

                                        if_uncl = scf.IfOp(
                                            arith.cmpf(
                                                arith.CmpFPredicate.OLE, raw_alpha, c_max_alpha
                                            ),
                                            [f32] * 7,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_uncl.then_block):
                                            g_op_v = arith.mulf(vis, va_t)
                                            v_d2 = arith.mulf(arith.mulf(cm05_f32, raw_alpha), va_t)
                                            v2d2 = arith.mulf(c2_f32, v_d2)
                                            vcx = arith.mulf(v2d2, cx)
                                            vcy = arith.mulf(v2d2, cy)
                                            vcz = arith.mulf(v2d2, cz)
                                            scf.yield_(
                                                [
                                                    g_op_v,
                                                    arith.subf(
                                                        arith.mulf(gro1, vcz), arith.mulf(gro2, vcy)
                                                    ),
                                                    arith.subf(
                                                        arith.mulf(gro2, vcx), arith.mulf(gro0, vcz)
                                                    ),
                                                    arith.subf(
                                                        arith.mulf(gro0, vcy), arith.mulf(gro1, vcx)
                                                    ),
                                                    arith.subf(
                                                        arith.mulf(vcy, grd2), arith.mulf(vcz, grd1)
                                                    ),
                                                    arith.subf(
                                                        arith.mulf(vcz, grd0), arith.mulf(vcx, grd2)
                                                    ),
                                                    arith.subf(
                                                        arith.mulf(vcx, grd1), arith.mulf(vcy, grd0)
                                                    ),
                                                ]
                                            )
                                        with ir.InsertionPoint(if_uncl.else_block):
                                            scf.yield_([c0_f32] * 7)
                                        g_op, v_grd0, v_grd1, v_grd2, v_gro0, v_gro1, v_gro2 = list(
                                            if_uncl.results
                                        )

                                        gs0 = gs1 = gs2 = c0_f32
                                        if eff_hit_dist:
                                            if_hd = scf.IfOp(
                                                arith.cmpf(arith.CmpFPredicate.OGT, hd, c_hd_eps),
                                                [f32] * 9,
                                                has_else=True,
                                            )
                                            with ir.InsertionPoint(if_hd.then_block):
                                                inv_hd = arith.mulf(
                                                    arith.mulf(fac, vr_last), _ptx_rcp_approx(hd)
                                                )
                                                vhv0 = arith.mulf(hv0, inv_hd)
                                                vhv1 = arith.mulf(hv1, inv_hd)
                                                vhv2 = arith.mulf(hv2, inv_hd)
                                                gs0_h = arith.mulf(arith.mulf(vhv0, grd0), t_hit)
                                                gs1_h = arith.mulf(arith.mulf(vhv1, grd1), t_hit)
                                                gs2_h = arith.mulf(arith.mulf(vhv2, grd2), t_hit)
                                                v_thit = math_d.fma(
                                                    arith.mulf(vhv0, s0),
                                                    grd0,
                                                    math_d.fma(
                                                        arith.mulf(vhv1, s1),
                                                        grd1,
                                                        arith.mulf(arith.mulf(vhv2, s2), grd2),
                                                    ),
                                                )
                                                ngrd0 = arith.subf(
                                                    math_d.fma(arith.mulf(vhv0, s0), t_hit, v_grd0),
                                                    arith.mulf(v_thit, gro0),
                                                )
                                                ngrd1 = arith.subf(
                                                    math_d.fma(arith.mulf(vhv1, s1), t_hit, v_grd1),
                                                    arith.mulf(v_thit, gro1),
                                                )
                                                ngrd2 = arith.subf(
                                                    math_d.fma(arith.mulf(vhv2, s2), t_hit, v_grd2),
                                                    arith.mulf(v_thit, gro2),
                                                )
                                                ngro0 = arith.subf(v_gro0, arith.mulf(v_thit, grd0))
                                                ngro1 = arith.subf(v_gro1, arith.mulf(v_thit, grd1))
                                                ngro2 = arith.subf(v_gro2, arith.mulf(v_thit, grd2))
                                                scf.yield_(
                                                    [
                                                        gs0_h,
                                                        gs1_h,
                                                        gs2_h,
                                                        ngrd0,
                                                        ngrd1,
                                                        ngrd2,
                                                        ngro0,
                                                        ngro1,
                                                        ngro2,
                                                    ]
                                                )
                                            with ir.InsertionPoint(if_hd.else_block):
                                                scf.yield_(
                                                    [
                                                        c0_f32,
                                                        c0_f32,
                                                        c0_f32,
                                                        v_grd0,
                                                        v_grd1,
                                                        v_grd2,
                                                        v_gro0,
                                                        v_gro1,
                                                        v_gro2,
                                                    ]
                                                )
                                            (
                                                gs0,
                                                gs1,
                                                gs2,
                                                v_grd0,
                                                v_grd1,
                                                v_grd2,
                                                v_gro0,
                                                v_gro1,
                                                v_gro2,
                                            ) = list(if_hd.results)

                                        dot_vg = math_d.fma(
                                            v_grd0,
                                            grd0,
                                            math_d.fma(v_grd1, grd1, arith.mulf(v_grd2, grd2)),
                                        )
                                        neg_dvg = arith.negf(dot_vg)
                                        v_grdr0 = arith.mulf(
                                            math_d.fma(neg_dvg, grd0, v_grd0), grd_inv
                                        )
                                        v_grdr1 = arith.mulf(
                                            math_d.fma(neg_dvg, grd1, v_grd1), grd_inv
                                        )
                                        v_grdr2 = arith.mulf(
                                            math_d.fma(neg_dvg, grd2, v_grd2), grd_inv
                                        )

                                        gs0 = arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OGT, s0, c_s_eps),
                                            arith.subf(
                                                gs0,
                                                arith.mulf(
                                                    math_d.fma(
                                                        v_gro0, gro0, arith.mulf(v_grdr0, grdr0)
                                                    ),
                                                    is0,
                                                ),
                                            ),
                                            gs0,
                                        )
                                        gs1 = arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OGT, s1, c_s_eps),
                                            arith.subf(
                                                gs1,
                                                arith.mulf(
                                                    math_d.fma(
                                                        v_gro1, gro1, arith.mulf(v_grdr1, grdr1)
                                                    ),
                                                    is1,
                                                ),
                                            ),
                                            gs1,
                                        )
                                        gs2 = arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OGT, s2, c_s_eps),
                                            arith.subf(
                                                gs2,
                                                arith.mulf(
                                                    math_d.fma(
                                                        v_gro2, gro2, arith.mulf(v_grdr2, grdr2)
                                                    ),
                                                    is2,
                                                ),
                                            ),
                                            gs2,
                                        )

                                        vrtd0 = arith.mulf(v_gro0, is0)
                                        vrtd1 = arith.mulf(v_gro1, is1)
                                        vrtd2 = arith.mulf(v_gro2, is2)
                                        vrtr0 = arith.mulf(v_grdr0, is0)
                                        vrtr1 = arith.mulf(v_grdr1, is1)
                                        vrtr2 = arith.mulf(v_grdr2, is2)

                                        gm0 = arith.negf(
                                            math_d.fma(
                                                r00,
                                                vrtd0,
                                                math_d.fma(r01, vrtd1, arith.mulf(r02, vrtd2)),
                                            )
                                        )
                                        gm1 = arith.negf(
                                            math_d.fma(
                                                r10,
                                                vrtd0,
                                                math_d.fma(r11, vrtd1, arith.mulf(r12, vrtd2)),
                                            )
                                        )
                                        gm2 = arith.negf(
                                            math_d.fma(
                                                r20,
                                                vrtd0,
                                                math_d.fma(r21, vrtd1, arith.mulf(r22, vrtd2)),
                                            )
                                        )

                                        rg_out: list[ir.Value] = []
                                        if compute_ray_grad:
                                            rg_out = [
                                                arith.subf(rg_v[0], gm0),
                                                arith.subf(rg_v[1], gm1),
                                                arith.subf(rg_v[2], gm2),
                                                arith.addf(
                                                    rg_v[3],
                                                    math_d.fma(
                                                        r00,
                                                        vrtr0,
                                                        math_d.fma(
                                                            r01, vrtr1, arith.mulf(r02, vrtr2)
                                                        ),
                                                    ),
                                                ),
                                                arith.addf(
                                                    rg_v[4],
                                                    math_d.fma(
                                                        r10,
                                                        vrtr0,
                                                        math_d.fma(
                                                            r11, vrtr1, arith.mulf(r12, vrtr2)
                                                        ),
                                                    ),
                                                ),
                                                arith.addf(
                                                    rg_v[5],
                                                    math_d.fma(
                                                        r20,
                                                        vrtr0,
                                                        math_d.fma(
                                                            r21, vrtr1, arith.mulf(r22, vrtr2)
                                                        ),
                                                    ),
                                                ),
                                            ]

                                        vr00 = math_d.fma(d0, vrtd0, arith.mulf(rd0, vrtr0))
                                        vr01 = math_d.fma(d0, vrtd1, arith.mulf(rd0, vrtr1))
                                        vr02 = math_d.fma(d0, vrtd2, arith.mulf(rd0, vrtr2))
                                        vr10 = math_d.fma(d1, vrtd0, arith.mulf(rd1, vrtr0))
                                        vr11 = math_d.fma(d1, vrtd1, arith.mulf(rd1, vrtr1))
                                        vr12 = math_d.fma(d1, vrtd2, arith.mulf(rd1, vrtr2))
                                        vr20 = math_d.fma(d2, vrtd0, arith.mulf(rd2, vrtr0))
                                        vr21 = math_d.fma(d2, vrtd1, arith.mulf(rd2, vrtr1))
                                        vr22 = math_d.fma(d2, vrtd2, arith.mulf(rd2, vrtr2))
                                        if eff_normal_grad:
                                            sfac = arith.mulf(sign_n, fac)
                                            vr02 = math_d.fma(sfac, vn0, vr02)
                                            vr12 = math_d.fma(sfac, vn1, vr12)
                                            vr22 = math_d.fma(sfac, vn2, vr22)

                                        gq0, gq1, gq2, gq3 = _mlir_gq_from_vr(
                                            vr00,
                                            vr01,
                                            vr02,
                                            vr10,
                                            vr11,
                                            vr12,
                                            vr20,
                                            vr21,
                                            vr22,
                                            w,
                                            x,
                                            y,
                                            z,
                                            q_inv,
                                        )
                                        scf.yield_(
                                            [
                                                gm0,
                                                gm1,
                                                gm2,
                                                gq0,
                                                gq1,
                                                gq2,
                                                gq3,
                                                gs0,
                                                gs1,
                                                gs2,
                                                g_op,
                                                *bn_out,
                                                *rg_out,
                                            ]
                                        )
                                    with ir.InsertionPoint(if_h.else_block):
                                        scf.yield_([*([c0_f32] * 11), *bn_v, *rg_v])

                                    h_res = list(if_h.results)
                                    _mlir_bfly_reduce_11_and_atomic(
                                        h_res[:11],
                                        lane,
                                        bg_idx_k,
                                        flat_gk,
                                        g_m_ir,
                                        g_q_ir,
                                        g_s_ir,
                                        g_opa_ir,
                                    )
                                    bn_next = h_res[11 : 11 + n_bn]
                                    rg_next = h_res[11 + n_bn :]
                                    scf.yield_([T_b, *buf_new, *bn_next, *rg_next])
                                with ir.InsertionPoint(if_any_hit.else_block):
                                    scf.yield_(st_k)
                                scf.yield_(list(if_any_hit.results))
                            with ir.InsertionPoint(if_fgk.else_block):
                                scf.yield_(st_k)
                            scf.yield_([arith.subi(k_v, c1_i32), *list(if_fgk.results)])

                        gpu_d.barrier()
                        scf.yield_([chunk_start, *list(k_loop.results[1:])])

                    if compute_ray_grad:
                        rg_fin = list(c_loop.results[1 + 1 + n_buf + n_bn :])
                        if_st_rg = scf.IfOp(active_pix)
                        with ir.InsertionPoint(if_st_rg.then_block):
                            p3 = arith.muli(pix_idx_val, arith.constant(idx_ty, 3))
                            for j in range(3):
                                off_j = p3 if j == 0 else arith.addi(p3, arith.constant(idx_ty, j))
                                memref_d.store(rg_fin[j], g_ro_ir, [off_j])
                                memref_d.store(rg_fin[3 + j], g_rd_ir, [off_j])
                            scf.yield_([])

                    gpu_d.barrier()
                    scf.yield_([arith.addi(stripe, c256_i32)])
                scf.yield_([])

        _run_bwd(*ro_refs, *out_refs, s_fgid_ref, s_wmax_ref, s_attr_ref, tile_global_arg)

    return mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in out_sizes),
        grid=(total_tiles,),
        input_output_aliases={n_ro + i: i for i in range(n_out)},
        scratch_types=(
            plgpu.SMEM((bwd_batch,), jnp.int32),
            plgpu.SMEM((8,), jnp.int32),
            plgpu.SMEM((n_bwd_attr * bwd_batch,), jnp.float32),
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
        ft_1d,
        ll_1d,
        v_rgb_1d,
        v_alpha_1d,
        v_rnor_1d,
        *zero_bufs,
    )
