# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU spherical harmonics forward kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import (
    Array,
    lax,
)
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

from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _is_blackwell,
    _is_hopper_or_newer,
    _ptx_cp_async_4_u32,
    _ptx_cp_async_commit,
    _ptx_cp_async_wait_all,
    _ptx_ld_global_v2_i32,
    _ptx_ld_global_v4_f32,
    _ptx_ld_global_v8_f32,
    _ptx_ld_shared_f32,
    _ptx_mbar_wait_parity,
    _ptx_popc,
    _ptx_st_shared_f32,
    _ptx_st_shared_v4_f32,
    _ptx_tma_1d_load_2buf,
    _ptx_vote_ballot,
    _smem_addr_u32,
    _smem_base_u32,
    mgpu_arange,
    mgpu_call,
    mgpu_load,
    mgpu_program_id,
    mgpu_store,
    mgpu_zeros,
)
from ._sh_common import (
    _mlir_ptr_aligned_16,
    _mlir_view_sh_bases,
    _sh_bases_and_derivs,
)


def _sh_rgb3_masked_pallas(
    means: Array,
    camera: Array,
    coeffs: Array,
    radii: Array,
    n: int,
    clamp_rgb: bool,
    inline_vm: bool,
) -> Array:
    """Evaluate one masked degree-3 RGB row per lane in the dense SH kernel's FMA order."""
    block = 256

    def kernel(m_ref, oc_ref, c_ref, rad_ref, out_ref):
        @plgpu.inline_mgpu(arg_types=(_REF_RO, _REF_RO, _REF_RO, _REF_RO, _REF_WO), return_type=())
        def _run(ctx, mr, ocr, cr, rr, outr):
            del ctx
            idx = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            c0_i32 = arith.constant(i32, 0)
            c0_f32 = arith.constant(f32, 0.0)
            half = arith.constant(f32, 0.5)
            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            bid = gpu_d.block_id(gpu_d.Dimension.x)
            row = arith.addi(arith.muli(bid, arith.constant(idx, block)), tid)
            active = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, row, arith.constant(idx, n)))
            with ir.InsertionPoint(active.then_block):
                offset = arith.muli(row, arith.constant(idx, 2))
                rx, ry = _ptx_ld_global_v2_i32(rr, arith.index_cast(i64, offset))
                visible = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                    arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                )
                start = arith.muli(row, arith.constant(idx, 3))
                show = scf.IfOp(visible, [f32] * 3, has_else=True)
                with ir.InsertionPoint(show.then_block):
                    bases = _mlir_view_sh_bases(mr, start, ocr, c0_i32, inline_vm, 3, None)
                    base = arith.muli(row, arith.constant(idx, 16 * 3))
                    rgb = [c0_f32] * 3
                    for k, basis in enumerate(bases):
                        for ch in range(3):
                            pos = arith.addi(base, arith.constant(idx, 3 * k + ch))
                            rgb[ch] = math_d.fma(basis, memref_d.load(cr, [pos]), rgb[ch])
                    if clamp_rgb:
                        for ch, v in enumerate(rgb):
                            val = arith.addf(v, half)
                            rgb[ch] = arith.select(
                                arith.cmpf(arith.CmpFPredicate.OGT, val, c0_f32), val, c0_f32
                            )
                    scf.yield_(rgb)
                with ir.InsertionPoint(show.else_block):
                    scf.yield_([half if clamp_rgb else c0_f32] * 3)
                for ch, v in enumerate(show.results):
                    memref_d.store(v, outr, [arith.addi(start, arith.constant(idx, ch))])
                scf.yield_([])

        _run(m_ref, oc_ref, c_ref, rad_ref, out_ref)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n * 3,), jnp.float32),
        grid=(cdiv(n, block),),
        num_threads=block // 128,
        pdl_wait=True,
        pdl_launch=True,
    )(means, camera, coeffs, radii)


def _sh_dense_fwd_coalesced_pallas(
    means_1d: Array,
    ocam_1d: Array,
    c0_1d: Array,
    cN_1d: Array,
    mask_1d: Array,
    *,
    B: int,
    C: int,
    N: int,
    k_stride: int,
    deg: int,
    cdim: int,
    has_mask: bool,
    is_split: bool,
    clamp_rgb: bool,
    inline_vm: bool = False,
    active_deg_1d: Array | None = None,
    v_gate_1d: Array | None = None,
    visible_only: bool = False,
) -> Array:
    """Overlapped 32-row SMEM SH forward with 1D TMA bulk load (Hopper+) & active-row compaction."""
    m_count = B * C * N
    is_rad_mask = bool(has_mask and mask_1d.dtype == jnp.int32)
    # Large single-camera views often cull most rows. Load only the visible
    # coefficients there and keep coalesced staging for smaller or split inputs.
    if (
        N >= 1_000_000
        and B * C == 1
        and not is_split
        and deg == 3
        and k_stride == 16
        and cdim == 3
        and is_rad_mask
        and active_deg_1d is None
        and _is_blackwell()
    ):
        return _sh_rgb3_masked_pallas(means_1d, ocam_1d, c0_1d, mask_1d, N, clamp_rgb, inline_vm)
    has_v_gate = bool(v_gate_1d is not None and has_mask and is_split and B * C == 1)
    has_act_deg = active_deg_1d is not None and (not has_v_gate or int(active_deg_1d.size) >= 2)
    act_deg_arg = active_deg_1d if active_deg_1d is not None else jnp.zeros((1,), dtype=jnp.int32)
    v_gate_arg = v_gate_1d if v_gate_1d is not None else jnp.zeros((1,), dtype=jnp.float32)
    num_bases = (deg + 1) ** 2
    row_elems = ((k_stride - 1) if is_split else k_stride) * cdim
    active_elems = ((num_bases - 1) if is_split else num_bases) * cdim
    sm_stride = active_elems | 1
    # Odd s_bv row stride: rows map to distinct banks for the warp-0 stores and Phase-3 reads.
    bv_stride = num_bases | 1
    out_elems = m_count * cdim
    exact_row_match = row_elems == active_elems
    flat_smem = exact_row_match and (sm_stride == row_elems)
    # On Blackwell (sm_100+), 256-bit L2-cached ld.global.v8.f32 outperforms 1D TMA on 5.7 KB
    # SH3 tiles (~10% lower warm-L2 latency, matching cold-L2) by avoiding mbarrier overhead.
    use_bw_v8 = bool(_is_blackwell() and flat_smem and row_elems > 0 and (32 * row_elems) % 8 == 0)
    can_tma = bool(flat_smem and row_elems > 0 and _is_hopper_or_newer() and not use_bw_v8)
    # Single warpgroup (128t) raises Phase-3 active ratio to 96/128 = 75% and doubles TMA CTA concurrency.
    n_wg = 1 if can_tma else 2
    loader_threads = n_wg * 128 - 32
    tile_bytes = 32 * row_elems * 4

    def kernel(
        m_ref,
        oc_ref,
        c0_ref,
        cN_ref,
        msk_ref,
        adeg_ref,
        vg_ref,
        out_ref,
        s_rows,
        s_meta,
        s_bv,
        s_c,
        s_mbar,
    ):
        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 7,
                _REF_WO,
                *(_REF_RW,) * 5,
            ),
            return_type=(),
        )
        def _run_fwd(ctx, mr, ocr, c0r, cnr, mskr, adegr, vgr, outr, srows, smeta, sbv, sc, smbar):
            del ctx
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            bid = gpu_d.block_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            bid_i32 = arith.index_cast(i32, bid)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c3_i32 = arith.constant(i32, 3)
            c4_i32 = arith.constant(i32, 4)
            c32_i32 = arith.constant(i32, 32)
            c0_idx = arith.constant(idx_ty, 0)
            c1_idx = arith.constant(idx_ty, 1)
            c0_f32 = arith.constant(f32, 0.0)
            c05_f32 = arith.constant(f32, 0.5)
            c_mcnt = arith.constant(i32, m_count)
            c_N = arith.constant(i32, N)
            c_C = arith.constant(i32, C)
            c_cdim = arith.constant(i32, cdim)
            c_row_e = arith.constant(i32, row_elems)
            c_act_e = arith.constant(i32, active_elems)
            c_sms_i32 = arith.constant(i32, sm_stride)
            c_bvs_i32 = arith.constant(i32, bv_stride)
            b_sbv = _smem_base_u32(sbv)
            b_sc = _smem_base_u32(sc)
            b_mbar = _smem_base_u32(smbar)

            g_base = arith.muli(bid_i32, c32_i32)
            block_rows = arith.minsi(c32_i32, arith.subi(c_mcnt, g_base))
            n_out = arith.muli(block_rows, c_cdim)
            out_idx = arith.index_cast(idx_ty, arith.addi(arith.muli(g_base, c_cdim), tid_i32))
            in_out = arith.cmpi(arith.CmpIPredicate.slt, tid_i32, n_out)
            r_out = tid_i32 if cdim == 1 else arith.divui(tid_i32, c_cdim)
            d_out = c0_i32 if cdim == 1 else arith.subi(tid_i32, arith.muli(r_out, c_cdim))

            # Phase 1 (only when masked): Warp 0 loads masks, builds vis_mask & compacted s_rows.
            c0_vis_mask = c0_i32
            if has_mask:
                if_w0m = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32))
                with ir.InsertionPoint(if_w0m.then_block):
                    idx_r = arith.addi(g_base, tid_i32)
                    in_r = arith.cmpi(arith.CmpIPredicate.slt, idx_r, c_mcnt)
                    res_m_tys = [i1, i1] if has_v_gate else [i1]
                    v_thr_f32 = (
                        arith.bitcast(
                            f32,
                            memref_d.load(adegr, [arith.constant(idx_ty, 1 if has_act_deg else 0)]),
                        )
                        if has_v_gate
                        else c0_f32
                    )
                    if_m = scf.IfOp(in_r, res_m_tys, has_else=True)
                    with ir.InsertionPoint(if_m.then_block):
                        if is_rad_mask:
                            r2_i64 = arith.shli(arith.extsi(i64, idx_r), arith.constant(i64, 1))
                            rx_m, ry_m = _ptx_ld_global_v2_i32(mskr, r2_i64)
                            vis_m = arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sgt, rx_m, c0_i32),
                                arith.cmpi(arith.CmpIPredicate.sgt, ry_m, c0_i32),
                            )
                        else:
                            mv = memref_d.load(mskr, [arith.index_cast(idx_ty, idx_r)])
                            vis_m = arith.cmpi(arith.CmpIPredicate.ne, arith.extsi(i32, mv), c0_i32)
                        if has_v_gate:
                            if_vg = scf.IfOp(vis_m, [i1], has_else=True)
                            with ir.InsertionPoint(if_vg.then_block):
                                vg_v = memref_d.load(vgr, [arith.index_cast(idx_ty, idx_r)])
                                scf.yield_([arith.cmpf(arith.CmpFPredicate.OGT, vg_v, v_thr_f32)])
                            with ir.InsertionPoint(if_vg.else_block):
                                scf.yield_([arith.constant(i1, 0)])
                            scf.yield_([if_vg.results[0], vis_m])
                        else:
                            scf.yield_([vis_m])
                    with ir.InsertionPoint(if_m.else_block):
                        scf.yield_([arith.constant(i1, 0)] * len(res_m_tys))
                    act_r = if_m.results[0]
                    vmask = _ptx_vote_ballot(act_r)
                    orig_vmask = _ptx_vote_ballot(if_m.results[1]) if has_v_gate else vmask
                    below = arith.subi(arith.shli(c1_i32, tid_i32), c1_i32)
                    rank = _ptx_popc(arith.andi(vmask, below))
                    if_ar = scf.IfOp(act_r)
                    with ir.InsertionPoint(if_ar.then_block):
                        memref_d.store(tid_i32, srows, [arith.index_cast(idx_ty, rank)])
                        scf.yield_([])
                    if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                    with ir.InsertionPoint(if_t0.then_block):
                        memref_d.store(vmask, smeta, [c0_idx])
                        memref_d.store(_ptx_popc(vmask), smeta, [c1_idx])
                        if has_v_gate:
                            memref_d.store(orig_vmask, smeta, [arith.constant(idx_ty, 2)])
                        scf.yield_([])
                    scf.yield_([])
                gpu_d.barrier()
                vis_mask = memref_d.load(smeta, [c0_idx])
                n_act = memref_d.load(smeta, [c1_idx])
                c0_vis_mask = (
                    memref_d.load(smeta, [arith.constant(idx_ty, 2)]) if has_v_gate else vis_mask
                )
            else:
                # All rows in [0, block_rows) are active; skip Phase 1 & Barrier 1 completely!
                is_full_blk = arith.cmpi(arith.CmpIPredicate.eq, block_rows, c32_i32)
                vis_mask = arith.select(
                    is_full_blk,
                    arith.constant(i32, -1),
                    arith.subi(arith.shli(c1_i32, block_rows), c1_i32),
                )
                n_act = block_rows

            def _emit_bases_w0() -> None:
                if_in_act = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, n_act))
                with ir.InsertionPoint(if_in_act.then_block):
                    r_i32 = memref_d.load(srows, [tid]) if has_mask else tid_i32
                    idx_r = arith.addi(g_base, r_i32)
                    if B * C == 1:
                        bc_r = c0_i32
                        bn_r = idx_r
                    elif C == 1:
                        bc_r = arith.divui(idx_r, c_N)
                        bn_r = idx_r
                    else:
                        bc_r = arith.divui(idx_r, c_N)
                        b_r = arith.divui(bc_r, c_C)
                        n_r = arith.subi(idx_r, arith.muli(bc_r, c_N))
                        bn_r = arith.addi(arith.muli(b_r, c_N), n_r)
                    m_b = arith.index_cast(idx_ty, arith.muli(bn_r, c3_i32))
                    bvs = _mlir_view_sh_bases(
                        mr, m_b, ocr, bc_r, inline_vm, deg, adegr if has_act_deg else None
                    )
                    bv_u32 = _smem_addr_u32(b_sbv, arith.muli(r_i32, c_bvs_i32))
                    for kb in range(num_bases):
                        _ptx_st_shared_f32(bvs[kb], bv_u32, kb * 4)
                    scf.yield_([])

            # Phase 2 (OVERLAPPED!):
            #   - Hopper+ flat_smem dense block: 1D TMA bulk loads s_c while Warp 0 computes s_bv!
            #   - Otherwise: Warp 0 computes s_bv while remaining warps load cached v8/v4/compacted.
            any_v = arith.cmpi(arith.CmpIPredicate.ne, vis_mask, c0_i32)
            row_vis_out = (
                arith.cmpi(
                    arith.CmpIPredicate.ne,
                    arith.andi(arith.shrui(vis_mask, r_out), c1_i32),
                    c0_i32,
                )
                if has_mask
                else arith.constant(i1, 1)
            )
            row_c0_out = (
                arith.cmpi(
                    arith.CmpIPredicate.ne,
                    arith.andi(arith.shrui(c0_vis_mask, r_out), c1_i32),
                    c0_i32,
                )
                if has_v_gate
                else row_vis_out
            )
            # Load split sh0 only for active visible output lanes, overlapping Phase-2 shN loads.
            if is_split:
                if_c0p = scf.IfOp(arith.andi(in_out, row_c0_out), [f32], has_else=True)
                with ir.InsertionPoint(if_c0p.then_block):
                    scf.yield_([memref_d.load(c0r, [out_idx])])
                with ir.InsertionPoint(if_c0p.else_block):
                    scf.yield_([c0_f32])
                c0_pre: ir.Value | None = if_c0p.results[0]
            else:
                c0_pre = None
            if_any = scf.IfOp(any_v)
            with ir.InsertionPoint(if_any.then_block):
                c_src = cnr if is_split else c0r
                base_e_i64 = arith.muli(arith.extsi(i64, g_base), arith.constant(i64, row_elems))
                use_dense = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.eq, block_rows, c32_i32),
                    arith.cmpi(arith.CmpIPredicate.sge, n_act, arith.constant(i32, 24)),
                )
                if can_tma:
                    use_tma = arith.andi(use_dense, _mlir_ptr_aligned_16(c_src))
                    if_tma = scf.IfOp(use_tma, has_else=True)
                    with ir.InsertionPoint(if_tma.then_block):
                        _ptx_tma_1d_load_2buf(
                            tid_i32, b_mbar, b_sc, c_src, base_e_i64, tile_bytes, f32
                        )
                        if_w0t = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32))
                        with ir.InsertionPoint(if_w0t.then_block):
                            _emit_bases_w0()
                            scf.yield_([])
                        gpu_d.barrier()
                        _ptx_mbar_wait_parity(b_mbar, 0)
                        scf.yield_([])
                    with ir.InsertionPoint(if_tma.else_block):
                        if_w0s = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32), has_else=True
                        )
                        with ir.InsertionPoint(if_w0s.then_block):
                            _emit_bases_w0()
                            scf.yield_([])
                        with ir.InsertionPoint(if_w0s.else_block):
                            w_tid = arith.subi(tid_i32, c32_i32)
                            total_act = arith.muli(n_act, c_act_e)
                            base_e_idx = arith.index_cast(idx_ty, arith.muli(g_base, c_row_e))
                            w_ld = scf.WhileOp([i32], [w_tid])
                            wb = w_ld.before.blocks.append(i32)
                            wa = w_ld.after.blocks.append(i32)
                            with ir.InsertionPoint(wb):
                                scf.ConditionOp(
                                    arith.cmpi(arith.CmpIPredicate.slt, wb.arguments[0], total_act),
                                    [wb.arguments[0]],
                                )
                            with ir.InsertionPoint(wa):
                                k_v = wa.arguments[0]
                                ai = arith.divui(k_v, c_act_e)
                                col_k = arith.subi(k_v, arith.muli(ai, c_act_e))
                                r_k = (
                                    memref_d.load(srows, [arith.index_cast(idx_ty, ai)])
                                    if has_mask
                                    else ai
                                )
                                g_off = arith.addi(
                                    base_e_idx,
                                    arith.addi(
                                        arith.muli(
                                            arith.index_cast(idx_ty, r_k),
                                            arith.constant(idx_ty, row_elems),
                                        ),
                                        arith.index_cast(idx_ty, col_k),
                                    ),
                                )
                                s_off_i32 = arith.addi(arith.muli(r_k, c_sms_i32), col_k)
                                # Asynchronous 4-byte copy: the loop issues all of this thread's
                                # copies without waiting on each load.
                                _ptx_cp_async_4_u32(
                                    _smem_addr_u32(b_sc, s_off_i32),
                                    c_src,
                                    arith.index_cast(i64, g_off),
                                    c4_i32,
                                )
                                scf.yield_([arith.addi(k_v, arith.constant(i32, loader_threads))])
                            _ptx_cp_async_commit()
                            _ptx_cp_async_wait_all()
                            scf.yield_([])
                        gpu_d.barrier()
                        scf.yield_([])
                else:
                    if_w0b = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32), has_else=True
                    )
                    with ir.InsertionPoint(if_w0b.then_block):
                        _emit_bases_w0()
                        scf.yield_([])
                    with ir.InsertionPoint(if_w0b.else_block):
                        w_tid = arith.subi(tid_i32, c32_i32)
                        vec_align = 32 if (use_bw_v8 and flat_smem) else 16
                        use_vec = arith.andi(use_dense, _mlir_ptr_aligned_16(c_src, vec_align))
                        if_v4 = scf.IfOp(use_vec, has_else=True)
                        with ir.InsertionPoint(if_v4.then_block):
                            if use_bw_v8 and flat_smem:
                                n_vec = arith.constant(i32, 4 * row_elems)
                                w_v8 = scf.WhileOp([i32], [w_tid])
                                wb8 = w_v8.before.blocks.append(i32)
                                wa8 = w_v8.after.blocks.append(i32)
                                with ir.InsertionPoint(wb8):
                                    scf.ConditionOp(
                                        arith.cmpi(
                                            arith.CmpIPredicate.slt, wb8.arguments[0], n_vec
                                        ),
                                        [wb8.arguments[0]],
                                    )
                                with ir.InsertionPoint(wa8):
                                    vi = wa8.arguments[0]
                                    k0 = arith.shli(vi, arith.constant(i32, 3))
                                    vs = _ptx_ld_global_v8_f32(
                                        c_src, arith.addi(base_e_i64, arith.extsi(i64, k0))
                                    )
                                    sa = _smem_addr_u32(b_sc, k0)
                                    _ptx_st_shared_v4_f32(*vs[:4], sa, 0)
                                    _ptx_st_shared_v4_f32(*vs[4:], sa, 16)
                                    scf.yield_(
                                        [arith.addi(vi, arith.constant(i32, loader_threads))]
                                    )
                            else:
                                n_vec = arith.constant(i32, 8 * row_elems)
                                w_v4 = scf.WhileOp([i32], [w_tid])
                                wb4 = w_v4.before.blocks.append(i32)
                                wa4 = w_v4.after.blocks.append(i32)
                                with ir.InsertionPoint(wb4):
                                    scf.ConditionOp(
                                        arith.cmpi(
                                            arith.CmpIPredicate.slt, wb4.arguments[0], n_vec
                                        ),
                                        [wb4.arguments[0]],
                                    )
                                with ir.InsertionPoint(wa4):
                                    vi = wa4.arguments[0]
                                    k0 = arith.shli(vi, arith.constant(i32, 2))
                                    g_vec_off = arith.addi(base_e_i64, arith.extsi(i64, k0))
                                    # Normal L2-cached wide load (avoids evicting SH tables on 96MB L2).
                                    v0, v1, v2, v3 = _ptx_ld_global_v4_f32(c_src, g_vec_off)
                                    if flat_smem:
                                        _ptx_st_shared_v4_f32(
                                            v0, v1, v2, v3, _smem_addr_u32(b_sc, k0), 0
                                        )
                                    else:
                                        r_cur = arith.divui(k0, c_row_e)
                                        c_cur = arith.subi(k0, arith.muli(r_cur, c_row_e))
                                        s_off_i32 = arith.addi(arith.muli(r_cur, c_sms_i32), c_cur)
                                        c_pad_step = arith.constant(i32, sm_stride - row_elems + 1)
                                        for u_i, val_u in enumerate((v0, v1, v2, v3)):
                                            if u_i > 0:
                                                c_next = arith.addi(c_cur, c1_i32)
                                                wrap = arith.cmpi(
                                                    arith.CmpIPredicate.eq, c_next, c_row_e
                                                )
                                                c_cur = arith.select(wrap, c0_i32, c_next)
                                                s_off_i32 = arith.addi(
                                                    s_off_i32,
                                                    arith.select(wrap, c_pad_step, c1_i32),
                                                )
                                            if exact_row_match:
                                                _ptx_st_shared_f32(
                                                    val_u, _smem_addr_u32(b_sc, s_off_i32)
                                                )
                                            else:
                                                if_col = scf.IfOp(
                                                    arith.cmpi(
                                                        arith.CmpIPredicate.slt, c_cur, c_act_e
                                                    )
                                                )
                                                with ir.InsertionPoint(if_col.then_block):
                                                    _ptx_st_shared_f32(
                                                        val_u, _smem_addr_u32(b_sc, s_off_i32)
                                                    )
                                                    scf.yield_([])
                                    scf.yield_(
                                        [arith.addi(vi, arith.constant(i32, loader_threads))]
                                    )
                            scf.yield_([])
                        with ir.InsertionPoint(if_v4.else_block):
                            total_act = arith.muli(n_act, c_act_e)
                            base_e_idx = arith.index_cast(idx_ty, arith.muli(g_base, c_row_e))
                            w_ld = scf.WhileOp([i32], [w_tid])
                            wb = w_ld.before.blocks.append(i32)
                            wa = w_ld.after.blocks.append(i32)
                            with ir.InsertionPoint(wb):
                                scf.ConditionOp(
                                    arith.cmpi(arith.CmpIPredicate.slt, wb.arguments[0], total_act),
                                    [wb.arguments[0]],
                                )
                            with ir.InsertionPoint(wa):
                                k_v = wa.arguments[0]
                                ai = arith.divui(k_v, c_act_e)
                                col_k = arith.subi(k_v, arith.muli(ai, c_act_e))
                                r_k = (
                                    memref_d.load(srows, [arith.index_cast(idx_ty, ai)])
                                    if has_mask
                                    else ai
                                )
                                g_off = arith.addi(
                                    base_e_idx,
                                    arith.addi(
                                        arith.muli(
                                            arith.index_cast(idx_ty, r_k),
                                            arith.constant(idx_ty, row_elems),
                                        ),
                                        arith.index_cast(idx_ty, col_k),
                                    ),
                                )
                                s_off_i32 = arith.addi(arith.muli(r_k, c_sms_i32), col_k)
                                # Asynchronous 4-byte copy: the loop issues all of this thread's
                                # copies without waiting on each load.
                                _ptx_cp_async_4_u32(
                                    _smem_addr_u32(b_sc, s_off_i32),
                                    c_src,
                                    arith.index_cast(i64, g_off),
                                    c4_i32,
                                )
                                scf.yield_([arith.addi(k_v, arith.constant(i32, loader_threads))])
                            _ptx_cp_async_commit()
                            _ptx_cp_async_wait_all()
                            scf.yield_([])
                        scf.yield_([])
                    gpu_d.barrier()
                scf.yield_([])

            # Phase 3: block_rows * cdim <= 128 threads compute dot products & coalesced store.
            # Keep visible DC-only rows even when the optional SHN gate skips their bases.
            if_out = scf.IfOp(arith.andi(in_out, row_c0_out) if visible_only else in_out)
            with ir.InsertionPoint(if_out.then_block):
                r_o = r_out
                d_o = d_out
                row_vis = row_vis_out
                if_ao = scf.IfOp(row_vis, [f32], has_else=True)
                with ir.InsertionPoint(if_ao.then_block):
                    bv_u32 = _smem_addr_u32(b_sbv, arith.muli(r_o, c_bvs_i32))
                    sc_u32 = _smem_addr_u32(b_sc, arith.addi(arith.muli(r_o, c_sms_i32), d_o))
                    if is_split:
                        assert c0_pre is not None
                        acc = arith.mulf(_ptx_ld_shared_f32(bv_u32, 0), c0_pre)
                        for kb in range(1, num_bases):
                            b_v = _ptx_ld_shared_f32(bv_u32, kb * 4)
                            acc = math_d.fma(
                                b_v, _ptx_ld_shared_f32(sc_u32, (kb - 1) * cdim * 4), acc
                            )
                    else:
                        acc = c0_f32
                        for kb in range(num_bases):
                            acc = math_d.fma(
                                _ptx_ld_shared_f32(bv_u32, kb * 4),
                                _ptx_ld_shared_f32(sc_u32, kb * cdim * 4),
                                acc,
                            )
                    if clamp_rgb:
                        shifted = arith.addf(acc, c05_f32)
                        acc = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, shifted, c0_f32), shifted, c0_f32
                        )
                    scf.yield_([acc])
                with ir.InsertionPoint(if_ao.else_block):
                    if has_v_gate:
                        assert c0_pre is not None
                        d_acc = arith.mulf(arith.constant(f32, 0.28209479177387814), c0_pre)
                        if clamp_rgb:
                            d_sh = arith.addf(d_acc, c05_f32)
                            d_acc = arith.select(
                                arith.cmpf(arith.CmpFPredicate.OGT, d_sh, c0_f32), d_sh, c0_f32
                            )
                        scf.yield_(
                            [arith.select(row_c0_out, d_acc, c05_f32 if clamp_rgb else c0_f32)]
                        )
                    else:
                        scf.yield_([c05_f32 if clamp_rgb else c0_f32])
                memref_d.store(if_ao.results[0], outr, [out_idx])
                scf.yield_([])

        _run_fwd(
            m_ref,
            oc_ref,
            c0_ref,
            cN_ref,
            msk_ref,
            adeg_ref,
            vg_ref,
            out_ref,
            s_rows,
            s_meta,
            s_bv,
            s_c,
            s_mbar,
        )

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((out_elems,), jnp.float32),
        grid=(cdiv(m_count, 32),),
        scratch_types=(
            plgpu.SMEM((32 if has_mask else 1,), jnp.int32),
            plgpu.SMEM(((3 if has_v_gate else 2) if has_mask else 1,), jnp.int32),
            plgpu.SMEM((32 * bv_stride,), jnp.float32),
            plgpu.SMEM((32 * sm_stride,), jnp.float32),
            plgpu.SMEM((2,), jnp.int32),
        ),
        num_threads=n_wg,
        uninit_outputs=True,
        pdl_wait=True,
        pdl_launch=True,
    )(means_1d, ocam_1d, c0_1d, cN_1d, mask_1d, act_deg_arg, v_gate_arg)


def _sh_dirs_fwd_pallas(
    dirs_1d: Array,
    coeffs_1d: Array,
    mask_1d: Array,
    *,
    m_count: int,
    n_cams: int,
    n_gauss: int,
    k_stride: int,
    deg: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
) -> Array:
    num_bases = (deg + 1) ** 2
    block = 128
    n_blocks = cdiv(m_count, block)
    out_elems = m_count * cdim

    def kernel(d_ref, c_ref, msk_ref, out_ref):
        nb = mgpu_program_id(0)
        idx = nb * jnp.int32(block) + mgpu_arange(block, dtype=jnp.int32)
        in_b = idx < jnp.int32(m_count)
        if has_mask:
            vis = in_b & (mgpu_load(msk_ref, idx, mask=in_b, other=0, upcast_i8_to_i32=True) != 0)
        else:
            vis = in_b
        z0 = jnp.float32(0.0)
        if deg > 0:
            dx = mgpu_load(d_ref, idx * jnp.int32(3), mask=vis, other=z0)
            dy = mgpu_load(d_ref, idx * jnp.int32(3) + jnp.int32(1), mask=vis, other=z0)
            dz = mgpu_load(d_ref, idx * jnp.int32(3) + jnp.int32(2), mask=vis, other=z0)
            r2 = dx * dx + dy * dy + dz * dz
            inv_n = jnp.where(
                r2 > jnp.float32(1e-24),
                lax.rsqrt(jnp.maximum(r2, jnp.float32(1e-24))),
                z0,
            )
            x, y, z = dx * inv_n, dy * inv_n, dz * inv_n
        else:
            x = mgpu_zeros(block, jnp.float32)
            y = x
            z = x

        bases, _, _, _ = _sh_bases_and_derivs(x, y, z, deg)
        if coeff_mode == 0:
            g_id = idx
        elif coeff_mode == 1:
            bc = idx // jnp.int32(n_gauss)
            b_idx = bc // jnp.int32(n_cams)
            n = idx - bc * jnp.int32(n_gauss)
            g_id = b_idx * jnp.int32(n_gauss) + n
        else:
            g_id = idx % jnp.int32(n_gauss)

        accs = [mgpu_zeros(block, jnp.float32) for _ in range(cdim)]
        for k in range(num_bases):
            bk = bases[k]
            base_k = (g_id * jnp.int32(k_stride) + jnp.int32(k)) * jnp.int32(cdim)
            for ch in range(cdim):
                ck = mgpu_load(c_ref, base_k + jnp.int32(ch), mask=vis, other=z0)
                accs[ch] = accs[ch] + bk * ck

        out_base = idx * jnp.int32(cdim)
        for ch in range(cdim):
            mgpu_store(out_ref, out_base + jnp.int32(ch), jnp.where(vis, accs[ch], z0), mask=in_b)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((out_elems,), jnp.float32),
        grid=(n_blocks,),
    )(dirs_1d, coeffs_1d, mask_1d)
