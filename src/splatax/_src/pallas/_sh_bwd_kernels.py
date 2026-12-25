# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU spherical harmonics backward kernels."""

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

from ..constants import SH_C0
from ..numerics import _fixed_order_sum
from ._mgpu import mgpu_arange, mgpu_call, mgpu_program_id, mgpu_zero_buffers, mgpu_zeros
from ._mgpu_mem import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    mgpu_any_cta,
    mgpu_atomic_add,
    mgpu_load,
    mgpu_store,
)
from ._ptx import (
    _emit_atomic_add_elem,
    _ptx_ld_global_cs_f32,
    _ptx_ld_global_v2_i32,
    _ptx_ld_shared_f32,
    _ptx_rsqrt_approx,
    _ptx_st_global_cs_f32,
    _ptx_st_global_cs_v4_f32,
    _ptx_st_shared_f32,
    _ptx_vote_ballot,
    _shfl_bfly,
    _smem_addr_u32,
    _smem_base_u32,
)
from ._sh_common import (
    _mlir_load_ocam,
    _mlir_ptr_aligned_16,
    _mlir_sh_bases_eval,
    _mlir_sh_deriv_accum,
    _sh_bases_and_derivs,
)


def _sh_dense_bwd_coalesced_pallas(
    means_1d: Array,
    ocam_1d: Array,
    c0_1d: Array,
    cN_1d: Array,
    mask_1d: Array,
    fwd_out_1d: Array,
    v_out_1d: Array,
    *,
    B: int,
    C: int,
    N: int,
    m_elems: int,
    oc_elems: int,
    c0_elems: int,
    cN_elems: int,
    k_stride: int,
    deg: int,
    cdim: int,
    has_mask: bool,
    is_split: bool,
    clamp_rgb: bool,
    skip_cn: bool,
    compute_cam_grad: bool,
    inline_vm: bool = False,
) -> tuple[Array, Array, Array, Array]:
    """Coalesced 256-thread 32-row SMEM SH backward (eliminates strided g_shN stores)."""
    m_count = B * C * N
    is_rad_mask = bool(has_mask and mask_1d.dtype == jnp.int32)
    num_bases = (deg + 1) ** 2
    row_elems = ((k_stride - 1) if is_split else k_stride) * cdim
    active_elems = ((num_bases - 1) if is_split else num_bases) * cdim
    sm_stride = active_elems | 1
    need_goc = bool(compute_cam_grad)
    need_gcN = bool(is_split and (not skip_cn) and (k_stride > 1))
    need_bv = not (is_split and skip_cn)
    exact_row_match_py = row_elems == active_elems
    flat_smem_py = exact_row_match_py and (sm_stride == row_elems)

    n_blk = cdiv(m_count, 32)
    # With B == 1, each 32-row block writes its camera-origin gradient to a slot of its own and the
    # slots are added in a fixed order after the kernel (bitwise reproducible); otherwise goc is
    # accumulated with atomics.
    goc_elems = n_blk * 3 if B == 1 else oc_elems
    out_specs: list[tuple[str, int]] = [("gc0", c0_elems), ("gm", m_elems)]
    if need_goc:
        out_specs.append(("goc", goc_elems))
    if need_gcN:
        out_specs.append(("gcN", cN_elems))

    ro_args = (means_1d, ocam_1d, c0_1d, cN_1d, mask_1d, fwd_out_1d, v_out_1d)
    n_ro = len(ro_args)
    # For B == 1 every CTA unconditionally stores its own 3 goc slots, so only the multi-batch
    # atomic path needs a pre-zeroed aliased goc buffer.
    need_goc_zero = need_goc and (B != 1)
    if need_goc_zero:
        goc_zero = mgpu_zero_buffers([goc_elems])[0]
        goc_out_idx = next(i for i, (nm, _) in enumerate(out_specs) if nm == "goc")
        aliases: dict[int, int] | None = {n_ro: goc_out_idx}
        call_args = (*ro_args, goc_zero)
    else:
        aliases = None
        call_args = ro_args

    def kernel(*k_args):
        m_ref, oc_ref, c0_ref, cN_ref, msk_ref, fout_ref, vout_ref = k_args[:n_ro]
        out_start = n_ro + (1 if need_goc_zero else 0)
        out_refs = k_args[out_start : out_start + len(out_specs)]
        s_refs = k_args[out_start + len(out_specs) :]
        out_map = {name: ref for (name, _), ref in zip(out_specs, out_refs, strict=True)}
        gc0_ref = out_map["gc0"]
        gm_ref = out_map["gm"]
        goc_ref = out_map.get("goc")
        gcN_ref = out_map.get("gcN")

        # Pack only needed refs into inline_mgpu
        ref_list: list[object] = [
            m_ref,
            oc_ref,
            c0_ref,
            cN_ref,
            msk_ref,
            fout_ref,
            vout_ref,
            gc0_ref,
            gm_ref,
        ]
        ref_types: list[object] = [
            *(_REF_RO,) * 7,
            _REF_WO,
            _REF_WO,
        ]
        goc_slot = -1
        if goc_ref is not None:
            goc_slot = len(ref_list)
            ref_list.append(goc_ref)
            ref_types.append(_REF_RW if need_goc_zero else _REF_WO)
        gcN_slot = -1
        if gcN_ref is not None:
            gcN_slot = len(ref_list)
            ref_list.append(gcN_ref)
            ref_types.append(_REF_WO)
        sm_start = len(ref_list)
        ref_list.extend(s_refs)
        ref_types.extend(_REF_RW for _ in s_refs)

        @plgpu.inline_mgpu(arg_types=tuple(ref_types), return_type=())
        def _run_bwd(ctx, *ir_args):
            del ctx
            mr, ocr, c0r, cnr, mskr, foutr, voutr, gc0r, gmr = ir_args[:9]
            gocr = ir_args[goc_slot] if goc_slot >= 0 else None
            gcnr = ir_args[gcN_slot] if gcN_slot >= 0 else None
            shvo, sany, svo, sbv, sc = ir_args[sm_start : sm_start + 5]

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            bid = gpu_d.block_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            bid_i32 = arith.index_cast(i32, bid)
            c0_i1 = arith.constant(i1, 0)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c3_i32 = arith.constant(i32, 3)
            c32_i32 = arith.constant(i32, 32)
            c0_idx = arith.constant(idx_ty, 0)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c0_f32 = arith.constant(f32, 0.0)
            c_sh0 = arith.constant(f32, SH_C0)
            c_eps = arith.constant(f32, 1e-24)
            c_mcnt = arith.constant(i32, m_count)
            c_N = arith.constant(i32, N)
            c_cdim = arith.constant(i32, cdim)
            c_row_e = arith.constant(i32, row_elems)
            c_act_e = arith.constant(i32, active_elems)
            c_sms_i32 = arith.constant(i32, sm_stride)
            b_svo = _smem_base_u32(svo)
            b_sbv = _smem_base_u32(sbv)
            b_sc = _smem_base_u32(sc)
            exact_row_match = exact_row_match_py
            flat_smem_b = flat_smem_py

            g_base = arith.muli(bid_i32, c32_i32)
            block_rows = arith.minsi(c32_i32, arith.subi(c_mcnt, g_base))

            # Phase 1: Warp 0 loads v_out, writes gc0 (if split), computes unit dir & bases.
            # Yield [has_vo, bc_r, inv_n, x, y, z, *vo_reg] so Phase 3 reuses them without SMEM reload!
            p1_tys = [i1, i32, f32, f32, f32, f32, *([f32] * cdim)]
            if_w0 = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32), p1_tys, has_else=True
            )
            with ir.InsertionPoint(if_w0.then_block):
                idx_r = arith.addi(g_base, tid_i32)
                in_r = arith.cmpi(arith.CmpIPredicate.slt, idx_r, c_mcnt)
                vo_tys = [i1, *([f32] * cdim)]
                if_in = scf.IfOp(in_r, vo_tys, has_else=True)
                with ir.InsertionPoint(if_in.then_block):
                    if has_mask:
                        if is_rad_mask:
                            i64_m = ir.IntegerType.get_signless(64)
                            r2_b = arith.shli(arith.extsi(i64_m, idx_r), arith.constant(i64_m, 1))
                            rx_m, ry_m = _ptx_ld_global_v2_i32(mskr, r2_b)
                            act_m = arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sgt, rx_m, c0_i32),
                                arith.cmpi(arith.CmpIPredicate.sgt, ry_m, c0_i32),
                            )
                        else:
                            mv = memref_d.load(mskr, [arith.index_cast(idx_ty, idx_r)])
                            act_m = arith.cmpi(arith.CmpIPredicate.ne, arith.extsi(i32, mv), c0_i32)
                    else:
                        act_m = arith.constant(i1, 1)
                    if_am = scf.IfOp(act_m, vo_tys, has_else=True)
                    with ir.InsertionPoint(if_am.then_block):
                        v_base = arith.index_cast(idx_ty, arith.muli(idx_r, c_cdim))
                        vos: list[ir.Value] = []
                        nz = c0_i1
                        for d in range(cdim):
                            v_off = (
                                v_base if d == 0 else arith.addi(v_base, arith.constant(idx_ty, d))
                            )
                            vd = memref_d.load(voutr, [v_off])
                            if clamp_rgb:
                                fd = memref_d.load(foutr, [v_off])
                                vd = arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, fd, c0_f32), vd, c0_f32
                                )
                            vos.append(vd)
                            nz = arith.ori(nz, arith.cmpf(arith.CmpFPredicate.UNE, vd, c0_f32))
                        scf.yield_([nz, *vos])
                    with ir.InsertionPoint(if_am.else_block):
                        scf.yield_([c0_i1, *([c0_f32] * cdim)])
                    if is_split:
                        v_base = arith.index_cast(idx_ty, arith.muli(idx_r, c_cdim))
                        for d in range(cdim):
                            v_off = (
                                v_base if d == 0 else arith.addi(v_base, arith.constant(idx_ty, d))
                            )
                            memref_d.store(arith.mulf(if_am.results[1 + d], c_sh0), gc0r, [v_off])
                    scf.yield_(list(if_am.results))
                with ir.InsertionPoint(if_in.else_block):
                    scf.yield_([c0_i1, *([c0_f32] * cdim)])

                has_vo = if_in.results[0]
                vo_vals = list(if_in.results[1:])
                memref_d.store(arith.extui(i32, has_vo), shvo, [tid])

                if_hvo = scf.IfOp(has_vo, [i32, f32, f32, f32, f32], has_else=True)
                with ir.InsertionPoint(if_hvo.then_block):
                    if need_bv:
                        sv_u32 = _smem_addr_u32(b_svo, arith.muli(tid_i32, c_cdim))
                        for d in range(cdim):
                            _ptx_st_shared_f32(vo_vals[d], sv_u32, d * 4)
                    bc_r = c0_i32 if B == 1 else arith.divui(idx_r, c_N)
                    m_b = arith.index_cast(idx_ty, arith.muli(idx_r, c3_i32))
                    oc0, oc1, oc2 = _mlir_load_ocam(ocr, bc_r, inline_vm)
                    dx = arith.subf(memref_d.load(mr, [m_b]), oc0)
                    dy = arith.subf(memref_d.load(mr, [arith.addi(m_b, c1_idx)]), oc1)
                    dz = arith.subf(memref_d.load(mr, [arith.addi(m_b, c2_idx)]), oc2)
                    r2 = math_d.fma(dz, dz, math_d.fma(dy, dy, arith.mulf(dx, dx)))
                    ok_n = arith.cmpf(arith.CmpFPredicate.OGT, r2, c_eps)
                    inv_n = arith.select(
                        ok_n, _ptx_rsqrt_approx(arith.select(ok_n, r2, c_eps)), c0_f32
                    )
                    x = arith.mulf(dx, inv_n)
                    y = arith.mulf(dy, inv_n)
                    z = arith.mulf(dz, inv_n)
                    if need_bv:
                        bvs = _mlir_sh_bases_eval(x, y, z, deg)
                        bv_u32 = _smem_addr_u32(
                            b_sbv, arith.muli(tid_i32, arith.constant(i32, num_bases))
                        )
                        for kb in range(num_bases):
                            _ptx_st_shared_f32(bvs[kb], bv_u32, kb * 4)
                    scf.yield_([bc_r, inv_n, x, y, z])
                with ir.InsertionPoint(if_hvo.else_block):
                    scf.yield_([c0_i32, c0_f32, c0_f32, c0_f32, c0_f32])

                vis_mask_w0 = _ptx_vote_ballot(has_vo)
                if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_t0.then_block):
                    memref_d.store(vis_mask_w0, sany, [c0_idx])
                    scf.yield_([])
                scf.yield_([has_vo, *list(if_hvo.results), *vo_vals])
            with ir.InsertionPoint(if_w0.else_block):
                scf.yield_([c0_i1, c0_i32, c0_f32, c0_f32, c0_f32, c0_f32, *([c0_f32] * cdim)])
            gpu_d.barrier()

            # Phase 2: All 256 threads stream coalesced .cs loads of c_src into s_c and .cs stores
            # of gc_dst (keeps all 256 threads active and avoids evicting shN from L2).
            vis_mask = memref_d.load(sany, [c0_idx])
            any_v = arith.cmpi(arith.CmpIPredicate.ne, vis_mask, c0_i32)
            need_p2 = arith.constant(i1, 1) if need_bv else any_v
            c_src = cnr if is_split else c0r
            gc_dst = gcnr if is_split else gc0r

            if_p2 = scf.IfOp(need_p2)
            with ir.InsertionPoint(if_p2.then_block):
                total_e = arith.muli(block_rows, c_row_e)
                # 64-bit: rows x coefficients passes 2**31 at 44.7 million degree-3 Gaussians.
                base_e = arith.muli(
                    arith.index_cast(idx_ty, g_base), arith.constant(idx_ty, row_elems)
                )

                def _emit_p2_active() -> None:
                    w_st = scf.WhileOp([i32], [tid_i32])
                    wb = w_st.before.blocks.append(i32)
                    wa = w_st.after.blocks.append(i32)
                    with ir.InsertionPoint(wb):
                        k_v = wb.arguments[0]
                        scf.ConditionOp(arith.cmpi(arith.CmpIPredicate.slt, k_v, total_e), [k_v])
                    with ir.InsertionPoint(wa):
                        k_v = wa.arguments[0]
                        r_k = arith.divui(k_v, c_row_e)
                        col_k = arith.subi(k_v, arith.muli(r_k, c_row_e))
                        g_off = arith.addi(base_e, arith.index_cast(idx_ty, k_v))
                        row_act = arith.cmpi(
                            arith.CmpIPredicate.ne,
                            arith.andi(arith.shrui(vis_mask, r_k), c1_i32),
                            c0_i32,
                        )
                        act_elem = (
                            row_act
                            if exact_row_match
                            else arith.andi(
                                row_act, arith.cmpi(arith.CmpIPredicate.slt, col_k, c_act_e)
                            )
                        )
                        if need_bv:
                            assert gc_dst is not None
                            if_ae = scf.IfOp(act_elem, [f32], has_else=True)
                            with ir.InsertionPoint(if_ae.then_block):
                                val_c = _ptx_ld_global_cs_f32(c_src, g_off)
                                s_off_i32 = (
                                    k_v
                                    if flat_smem_b
                                    else arith.addi(arith.muli(r_k, c_sms_i32), col_k)
                                )
                                _ptx_st_shared_f32(val_c, _smem_addr_u32(b_sc, s_off_i32))
                                kb_raw = col_k if cdim == 1 else arith.divui(col_k, c_cdim)
                                d_k = (
                                    c0_i32
                                    if cdim == 1
                                    else arith.subi(col_k, arith.muli(kb_raw, c_cdim))
                                )
                                kb_i = arith.addi(kb_raw, c1_i32) if is_split else kb_raw
                                bv_i = arith.addi(
                                    arith.muli(r_k, arith.constant(i32, num_bases)), kb_i
                                )
                                vo_i = arith.addi(arith.muli(r_k, c_cdim), d_k)
                                scf.yield_(
                                    [
                                        arith.mulf(
                                            _ptx_ld_shared_f32(_smem_addr_u32(b_sbv, bv_i)),
                                            _ptx_ld_shared_f32(_smem_addr_u32(b_svo, vo_i)),
                                        )
                                    ]
                                )
                            with ir.InsertionPoint(if_ae.else_block):
                                scf.yield_([c0_f32])
                            _ptx_st_global_cs_f32(if_ae.results[0], gc_dst, g_off)
                        else:
                            if_ae = scf.IfOp(act_elem)
                            with ir.InsertionPoint(if_ae.then_block):
                                val_c = _ptx_ld_global_cs_f32(c_src, g_off)
                                s_off_i32 = (
                                    k_v
                                    if flat_smem_b
                                    else arith.addi(arith.muli(r_k, c_sms_i32), col_k)
                                )
                                _ptx_st_shared_f32(val_c, _smem_addr_u32(b_sc, s_off_i32))
                                scf.yield_([])
                        scf.yield_([arith.addi(k_v, arith.constant(i32, 256))])

                if need_bv:
                    assert gc_dst is not None
                    if_av2 = scf.IfOp(any_v, has_else=True)
                    with ir.InsertionPoint(if_av2.then_block):
                        _emit_p2_active()
                        scf.yield_([])
                    with ir.InsertionPoint(if_av2.else_block):
                        # Fast vectorized zero-fill when all 32 rows in the CTA are inactive.
                        i64 = ir.IntegerType.get_signless(64)
                        base_e_i64 = arith.index_cast(i64, base_e)
                        al_ok = arith.andi(
                            arith.cmpi(
                                arith.CmpIPredicate.eq,
                                arith.andi(base_e_i64, arith.constant(i64, 3)),
                                arith.constant(i64, 0),
                            ),
                            _mlir_ptr_aligned_16(gc_dst),
                        )
                        if_al = scf.IfOp(al_ok, has_else=True)
                        with ir.InsertionPoint(if_al.then_block):
                            tot4 = arith.shrui(total_e, arith.constant(i32, 2))
                            wz = scf.WhileOp([i32], [tid_i32])
                            wzb = wz.before.blocks.append(i32)
                            wza = wz.after.blocks.append(i32)
                            with ir.InsertionPoint(wzb):
                                kv = wzb.arguments[0]
                                scf.ConditionOp(arith.cmpi(arith.CmpIPredicate.slt, kv, tot4), [kv])
                            with ir.InsertionPoint(wza):
                                kv = wza.arguments[0]
                                off64 = arith.addi(
                                    base_e_i64,
                                    arith.shli(arith.extsi(i64, kv), arith.constant(i64, 2)),
                                )
                                _ptx_st_global_cs_v4_f32(
                                    c0_f32, c0_f32, c0_f32, c0_f32, gc_dst, off64
                                )
                                scf.yield_([arith.addi(kv, arith.constant(i32, 256))])
                            tail0 = arith.shli(tot4, arith.constant(i32, 2))
                            tk = arith.addi(tail0, tid_i32)
                            if_tk = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tk, total_e))
                            with ir.InsertionPoint(if_tk.then_block):
                                _ptx_st_global_cs_f32(
                                    c0_f32, gc_dst, arith.addi(base_e, arith.index_cast(idx_ty, tk))
                                )
                                scf.yield_([])
                            scf.yield_([])
                        with ir.InsertionPoint(if_al.else_block):
                            wzs = scf.WhileOp([i32], [tid_i32])
                            wzsb = wzs.before.blocks.append(i32)
                            wzsa = wzs.after.blocks.append(i32)
                            with ir.InsertionPoint(wzsb):
                                kv = wzsb.arguments[0]
                                scf.ConditionOp(
                                    arith.cmpi(arith.CmpIPredicate.slt, kv, total_e), [kv]
                                )
                            with ir.InsertionPoint(wzsa):
                                kv = wzsa.arguments[0]
                                _ptx_st_global_cs_f32(
                                    c0_f32, gc_dst, arith.addi(base_e, arith.index_cast(idx_ty, kv))
                                )
                                scf.yield_([arith.addi(kv, arith.constant(i32, 256))])
                            scf.yield_([])
                        scf.yield_([])
                else:
                    _emit_p2_active()
                scf.yield_([])
            # Sync only needed before warp 0 reads s_c when any row was active.
            if_sync = scf.IfOp(any_v)
            with ir.InsertionPoint(if_sync.then_block):
                gpu_d.barrier()
                scf.yield_([])

            # Phase 3: Warp 0 computes g_means (and g_o_cam) directly from s_c.
            if_p3 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32))
            with ir.InsertionPoint(if_p3.then_block):
                idx_r = arith.addi(g_base, tid_i32)
                in_r = arith.cmpi(arith.CmpIPredicate.slt, idx_r, c_mcnt)
                has_vo = if_w0.results[0]
                bc_r = if_w0.results[1]
                inv_n = if_w0.results[2]
                x, y, z = if_w0.results[3], if_w0.results[4], if_w0.results[5]
                vo_vals = list(if_w0.results[6 : 6 + cdim])

                if_gm = scf.IfOp(has_vo, [f32, f32, f32], has_else=True)
                with ir.InsertionPoint(if_gm.then_block):
                    sc_row_u32 = _smem_addr_u32(b_sc, arith.muli(tid_i32, c_sms_i32))
                    vc_sums: list[ir.Value] = [c0_f32]
                    for kb in range(1, num_bases):
                        base_k = (kb - 1) * cdim if is_split else kb * cdim
                        vc = c0_f32
                        for d in range(cdim):
                            vc = math_d.fma(
                                vo_vals[d], _ptx_ld_shared_f32(sc_row_u32, (base_k + d) * 4), vc
                            )
                        vc_sums.append(vc)
                    vgx, vgy, vgz = _mlir_sh_deriv_accum(x, y, z, vc_sums, deg)
                    dot = math_d.fma(vgz, z, math_d.fma(vgy, y, arith.mulf(vgx, x)))
                    gd0 = arith.mulf(math_d.fma(arith.negf(dot), x, vgx), inv_n)
                    gd1 = arith.mulf(math_d.fma(arith.negf(dot), y, vgy), inv_n)
                    gd2 = arith.mulf(math_d.fma(arith.negf(dot), z, vgz), inv_n)
                    scf.yield_([gd0, gd1, gd2])
                with ir.InsertionPoint(if_gm.else_block):
                    scf.yield_([c0_f32, c0_f32, c0_f32])

                gd0, gd1, gd2 = if_gm.results[0], if_gm.results[1], if_gm.results[2]
                if_wgm = scf.IfOp(in_r)
                with ir.InsertionPoint(if_wgm.then_block):
                    m_b = arith.index_cast(idx_ty, arith.muli(idx_r, c3_i32))
                    memref_d.store(gd0, gmr, [m_b])
                    memref_d.store(gd1, gmr, [arith.addi(m_b, c1_idx)])
                    memref_d.store(gd2, gmr, [arith.addi(m_b, c2_idx)])
                    scf.yield_([])

                if gocr is not None:
                    if B == 1:
                        # All 32 lanes belong to bc=0 -> 15 warp shuffles + this block's 3 slots.
                        go0 = arith.negf(gd0)
                        go1 = arith.negf(gd1)
                        go2 = arith.negf(gd2)
                        for delta in (16, 8, 4, 2, 1):
                            go0 = arith.addf(go0, _shfl_bfly(go0, delta))
                            go1 = arith.addf(go1, _shfl_bfly(go1, delta))
                            go2 = arith.addf(go2, _shfl_bfly(go2, delta))
                        if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                        with ir.InsertionPoint(if_l0.then_block):
                            slot0 = arith.muli(bid_i32, c3_i32)
                            for j, gv in enumerate((go0, go1, go2)):
                                slot_j = (
                                    slot0 if j == 0 else arith.addi(slot0, arith.constant(i32, j))
                                )
                                memref_d.store(gv, gocr, [arith.index_cast(idx_ty, slot_j)])
                            scf.yield_([])
                    else:
                        first_bc = arith.divui(g_base, c_N)
                        last_idx = arith.subi(
                            arith.addi(g_base, block_rows), arith.constant(i32, 1)
                        )
                        same_bc = arith.cmpi(
                            arith.CmpIPredicate.eq, first_bc, arith.divui(last_idx, c_N)
                        )
                        if_sbc = scf.IfOp(same_bc, has_else=True)
                        with ir.InsertionPoint(if_sbc.then_block):
                            go0, go1, go2 = arith.negf(gd0), arith.negf(gd1), arith.negf(gd2)
                            for delta in (16, 8, 4, 2, 1):
                                go0 = arith.addf(go0, _shfl_bfly(go0, delta))
                                go1 = arith.addf(go1, _shfl_bfly(go1, delta))
                                go2 = arith.addf(go2, _shfl_bfly(go2, delta))
                            if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                            with ir.InsertionPoint(if_l0.then_block):
                                ob = arith.muli(first_bc, c3_i32)
                                for j, gv in enumerate((go0, go1, go2)):
                                    if_nz = scf.IfOp(
                                        arith.cmpf(arith.CmpFPredicate.ONE, gv, c0_f32)
                                    )
                                    with ir.InsertionPoint(if_nz.then_block):
                                        off_o = (
                                            ob if j == 0 else arith.addi(ob, arith.constant(i32, j))
                                        )
                                        _emit_atomic_add_elem(gocr, off_o, gv, True)
                                        scf.yield_([])
                                scf.yield_([])
                            scf.yield_([])
                        with ir.InsertionPoint(if_sbc.else_block):
                            if_ha = scf.IfOp(has_vo)
                            with ir.InsertionPoint(if_ha.then_block):
                                ob = arith.muli(bc_r, c3_i32)
                                _emit_atomic_add_elem(gocr, ob, arith.negf(gd0), True)
                                _emit_atomic_add_elem(
                                    gocr,
                                    arith.addi(ob, arith.constant(i32, 1)),
                                    arith.negf(gd1),
                                    True,
                                )
                                _emit_atomic_add_elem(
                                    gocr,
                                    arith.addi(ob, arith.constant(i32, 2)),
                                    arith.negf(gd2),
                                    True,
                                )
                                scf.yield_([])
                            scf.yield_([])
                scf.yield_([])

        _run_bwd(*ref_list)

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for _, sz in out_specs),
        grid=(cdiv(m_count, 32),),
        input_output_aliases=aliases,
        scratch_types=(
            plgpu.SMEM((32,), jnp.int32),
            plgpu.SMEM((1,), jnp.int32),
            plgpu.SMEM((32 * cdim if need_bv else 1,), jnp.float32),
            plgpu.SMEM((32 * num_bases if need_bv else 1,), jnp.float32),
            plgpu.SMEM((32 * sm_stride,), jnp.float32),
        ),
        num_threads=2,
        uninit_outputs=True,
        pdl_wait=True,
        pdl_launch=True,
    )(*call_args)
    res_t = tuple(res) if isinstance(res, (tuple, list)) else (res,)
    out_map_r = {name: arr for (name, _), arr in zip(out_specs, res_t, strict=True)}
    z1 = jnp.zeros((1,), dtype=jnp.float32)
    goc_ret = out_map_r.get("goc")
    if goc_ret is None:
        goc_ret = jnp.zeros((oc_elems,), dtype=jnp.float32) if compute_cam_grad else z1
    elif B == 1:
        goc_ret = _fixed_order_sum(goc_ret.reshape(n_blk, 3), axis=0)
    return out_map_r["gm"], goc_ret, out_map_r["gc0"], out_map_r.get("gcN", z1)


def _sh_dense_bwd_pallas(
    means_1d: Array,
    ocam_1d: Array,
    c0_1d: Array,
    cN_1d: Array,
    mask_1d: Array,
    fwd_out_1d: Array,
    v_out_1d: Array,
    *,
    B: int,
    C: int,
    N: int,
    m_elems: int,
    oc_elems: int,
    c0_elems: int,
    cN_elems: int,
    k_stride: int,
    deg: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    direct_coeff_store: bool,
    single_cam: bool,
    is_split: bool,
    clamp_rgb: bool,
    skip_shN_grad: bool = False,
    compute_cam_grad: bool = True,
    inline_vm: bool = False,
) -> tuple[Array, Array, Array, Array]:
    skip_cn = bool(skip_shN_grad and is_split)
    if deg >= 1 and cdim <= 4 and k_stride <= 25 and direct_coeff_store and single_cam:
        return _sh_dense_bwd_coalesced_pallas(
            means_1d,
            ocam_1d,
            c0_1d,
            cN_1d,
            mask_1d,
            fwd_out_1d,
            v_out_1d,
            B=B,
            C=C,
            N=N,
            m_elems=m_elems,
            oc_elems=oc_elems,
            c0_elems=c0_elems,
            cN_elems=cN_elems,
            k_stride=k_stride,
            deg=deg,
            cdim=cdim,
            has_mask=has_mask,
            is_split=is_split,
            clamp_rgb=clamp_rgb,
            skip_cn=skip_cn,
            compute_cam_grad=compute_cam_grad,
            inline_vm=inline_vm,
        )
    num_bases = (deg + 1) ** 2
    block = 128
    bc_total = B * C
    n_blocks = cdiv(N, block)
    need_gm = deg > 0
    need_goc = bool(deg > 0 and compute_cam_grad)
    need_gcN = bool(is_split and (not skip_cn) and (k_stride > 1))

    out_specs: list[tuple[str, int]] = [("gc0", c0_elems)]
    if need_gm:
        out_specs.append(("gm", m_elems))
    if need_goc:
        # Each block writes its camera-origin gradient to a slot of its own; the slots are added
        # in a fixed order after the kernel (bitwise reproducible, unlike atomic adds).
        out_specs.append(("goc", bc_total * n_blocks * 3))
    if need_gcN:
        out_specs.append(("gcN", cN_elems))

    all_direct = direct_coeff_store and (not need_gm or single_cam) and (not need_goc)
    ro_args = (means_1d, ocam_1d, c0_1d, cN_1d, mask_1d, fwd_out_1d, v_out_1d)
    n_ro = len(ro_args)
    n_out = len(out_specs)
    zero_bufs = () if all_direct else mgpu_zero_buffers([sz for _, sz in out_specs])

    def kernel(*k_args):
        m_ref, oc_ref, c0_ref, cN_ref, msk_ref, fout_ref, vout_ref = k_args[:n_ro]
        out_refs = k_args[n_ro:] if all_direct else k_args[n_ro + n_out :]
        out_map = {name: ref for (name, _), ref in zip(out_specs, out_refs, strict=True)}
        gc0_ref = out_map["gc0"]
        gm_ref = out_map.get("gm")
        goc_ref = out_map.get("goc")
        gcN_ref = out_map.get("gcN")

        bc = mgpu_program_id(0)
        nb = mgpu_program_id(1)
        b_idx = bc // jnp.int32(C)
        n = nb * jnp.int32(block) + mgpu_arange(block, dtype=jnp.int32)
        in_b = n < jnp.int32(N)
        idx = bc * jnp.int32(N) + n
        bn = b_idx * jnp.int32(N) + n
        if coeff_mode == 0:
            g_id = idx
        elif coeff_mode == 1:
            g_id = bn
        else:
            g_id = n

        if has_mask:
            if mask_1d.dtype == jnp.int32:
                idx2 = idx * jnp.int32(2)
                vis = (
                    in_b
                    & (mgpu_load(msk_ref, idx2, mask=in_b, other=0) > jnp.int32(0))
                    & (mgpu_load(msk_ref, idx2 + jnp.int32(1), mask=in_b, other=0) > jnp.int32(0))
                )
            else:
                vis = in_b & (
                    mgpu_load(msk_ref, idx, mask=in_b, other=0, upcast_i8_to_i32=True) != 0
                )
        else:
            vis = in_b

        v_chs = []
        v_abs_sum = mgpu_zeros(block, jnp.float32)
        for ch in range(cdim):
            v_ch = mgpu_load(
                vout_ref,
                idx * jnp.int32(cdim) + jnp.int32(ch),
                mask=vis,
                other=0.0,
            )
            if clamp_rgb:
                f_ch = mgpu_load(
                    fout_ref,
                    idx * jnp.int32(cdim) + jnp.int32(ch),
                    mask=vis,
                    other=0.0,
                )
                v_ch = jnp.where(f_ch > jnp.float32(0.0), v_ch, jnp.float32(0.0))
            v_ch = jnp.where(vis, v_ch, jnp.float32(0.0))
            v_chs.append(v_ch)
            v_abs_sum = v_abs_sum + jnp.abs(v_ch)

        act = vis & (v_abs_sum > jnp.float32(0.0))
        any_act = mgpu_any_cta(act)
        store_mask = in_b if all_direct else act
        z0 = jnp.float32(0.0)

        def _do_zero_direct(_):
            zb = mgpu_zeros(block, jnp.float32)
            if is_split:
                for ch in range(cdim):
                    mgpu_store(gc0_ref, g_id * jnp.int32(cdim) + jnp.int32(ch), zb, mask=in_b)
                if gcN_ref is not None:
                    for k in range(1, k_stride):
                        base_k = (g_id * jnp.int32(k_stride - 1) + jnp.int32(k - 1)) * jnp.int32(
                            cdim
                        )
                        for ch in range(cdim):
                            mgpu_store(gcN_ref, base_k + jnp.int32(ch), zb, mask=in_b)
            else:
                for k in range(k_stride):
                    base_k = (g_id * jnp.int32(k_stride) + jnp.int32(k)) * jnp.int32(cdim)
                    for ch in range(cdim):
                        mgpu_store(gc0_ref, base_k + jnp.int32(ch), zb, mask=in_b)
            if gm_ref is not None:
                mgpu_store(gm_ref, bn * jnp.int32(3), zb, mask=in_b)
                mgpu_store(gm_ref, bn * jnp.int32(3) + jnp.int32(1), zb, mask=in_b)
                mgpu_store(gm_ref, bn * jnp.int32(3) + jnp.int32(2), zb, mask=in_b)
            return None

        def _do_bwd(_):
            if deg > 0:
                dx = (
                    mgpu_load(m_ref, bn * jnp.int32(3), mask=act, other=0.0)
                    - oc_ref[bc * jnp.int32(3)]
                )
                dy = (
                    mgpu_load(m_ref, bn * jnp.int32(3) + jnp.int32(1), mask=act, other=0.0)
                    - oc_ref[bc * jnp.int32(3) + jnp.int32(1)]
                )
                dz = (
                    mgpu_load(m_ref, bn * jnp.int32(3) + jnp.int32(2), mask=act, other=0.0)
                    - oc_ref[bc * jnp.int32(3) + jnp.int32(2)]
                )
                r2 = dx * dx + dy * dy + dz * dz
                inv_n = jnp.where(
                    r2 > jnp.float32(1e-24),
                    lax.rsqrt(jnp.maximum(r2, jnp.float32(1e-24))),
                    jnp.float32(0.0),
                )
                x, y, z = dx * inv_n, dy * inv_n, dz * inv_n
            else:
                inv_n = mgpu_zeros(block, jnp.float32)
                x = y = z = inv_n

            bases, dbx, dby, dbz = _sh_bases_and_derivs(x, y, z, deg)

            vgx = mgpu_zeros(block, jnp.float32)
            vgy = mgpu_zeros(block, jnp.float32)
            vgz = mgpu_zeros(block, jnp.float32)
            zb = mgpu_zeros(block, jnp.float32)

            if is_split:
                b0 = bases[0]
                for ch in range(cdim):
                    c0_idx = g_id * jnp.int32(cdim) + jnp.int32(ch)
                    g0_val = jnp.where(act, b0 * v_chs[ch], z0) if all_direct else (b0 * v_chs[ch])
                    if direct_coeff_store:
                        mgpu_store(gc0_ref, c0_idx, g0_val, mask=store_mask)
                    else:
                        mgpu_atomic_add(gc0_ref, c0_idx, g0_val, mask=act)
                for k in range(1, num_bases):
                    bk = bases[k]
                    bx_k = dbx[k]
                    by_k = dby[k]
                    bz_k = dbz[k]
                    base_k = (g_id * jnp.int32(k_stride - 1) + jnp.int32(k - 1)) * jnp.int32(cdim)
                    vc_sum = mgpu_zeros(block, jnp.float32)
                    for ch in range(cdim):
                        c_idx = base_k + jnp.int32(ch)
                        if gcN_ref is not None:
                            gk_val = (
                                jnp.where(act, bk * v_chs[ch], z0)
                                if all_direct
                                else (bk * v_chs[ch])
                            )
                            if direct_coeff_store:
                                mgpu_store(gcN_ref, c_idx, gk_val, mask=store_mask)
                            else:
                                mgpu_atomic_add(gcN_ref, c_idx, gk_val, mask=act)
                        if deg > 0:
                            ck = mgpu_load(cN_ref, c_idx, mask=act, other=0.0)
                            vc_sum = vc_sum + v_chs[ch] * ck
                    if deg > 0:
                        vgx = vgx + vc_sum * bx_k
                        vgy = vgy + vc_sum * by_k
                        vgz = vgz + vc_sum * bz_k
                if all_direct and gcN_ref is not None:
                    for k in range(num_bases, k_stride):
                        base_k = (g_id * jnp.int32(k_stride - 1) + jnp.int32(k - 1)) * jnp.int32(
                            cdim
                        )
                        for ch in range(cdim):
                            mgpu_store(gcN_ref, base_k + jnp.int32(ch), zb, mask=in_b)
            else:
                for k in range(num_bases):
                    bk = bases[k]
                    base_k = (g_id * jnp.int32(k_stride) + jnp.int32(k)) * jnp.int32(cdim)
                    vc_sum = mgpu_zeros(block, jnp.float32)
                    for ch in range(cdim):
                        c_idx = base_k + jnp.int32(ch)
                        gk_val = (
                            jnp.where(act, bk * v_chs[ch], z0) if all_direct else (bk * v_chs[ch])
                        )
                        if direct_coeff_store:
                            mgpu_store(gc0_ref, c_idx, gk_val, mask=store_mask)
                        else:
                            mgpu_atomic_add(gc0_ref, c_idx, gk_val, mask=act)
                        if deg > 0 and k > 0:
                            ck = mgpu_load(c0_ref, c_idx, mask=act, other=0.0)
                            vc_sum = vc_sum + v_chs[ch] * ck
                    if deg > 0 and k > 0:
                        vgx = vgx + vc_sum * dbx[k]
                        vgy = vgy + vc_sum * dby[k]
                        vgz = vgz + vc_sum * dbz[k]
                if all_direct:
                    for k in range(num_bases, k_stride):
                        base_k = (g_id * jnp.int32(k_stride) + jnp.int32(k)) * jnp.int32(cdim)
                        for ch in range(cdim):
                            mgpu_store(gc0_ref, base_k + jnp.int32(ch), zb, mask=in_b)

            if gm_ref is not None:
                dot = vgx * x + vgy * y + vgz * z
                gd0 = jnp.where(act, (vgx - dot * x) * inv_n, z0)
                gd1 = jnp.where(act, (vgy - dot * y) * inv_n, z0)
                gd2 = jnp.where(act, (vgz - dot * z) * inv_n, z0)
                if single_cam:
                    mgpu_store(gm_ref, bn * jnp.int32(3), gd0, mask=store_mask)
                    mgpu_store(gm_ref, bn * jnp.int32(3) + jnp.int32(1), gd1, mask=store_mask)
                    mgpu_store(gm_ref, bn * jnp.int32(3) + jnp.int32(2), gd2, mask=store_mask)
                else:
                    mgpu_atomic_add(gm_ref, bn * jnp.int32(3), gd0, mask=act)
                    mgpu_atomic_add(gm_ref, bn * jnp.int32(3) + jnp.int32(1), gd1, mask=act)
                    mgpu_atomic_add(gm_ref, bn * jnp.int32(3) + jnp.int32(2), gd2, mask=act)

                if goc_ref is not None:
                    goc0_s = jnp.float32(-1.0) * jnp.sum(gd0)
                    goc1_s = jnp.float32(-1.0) * jnp.sum(gd1)
                    goc2_s = jnp.float32(-1.0) * jnp.sum(gd2)
                    slot = (bc * jnp.int32(n_blocks) + nb) * jnp.int32(3)
                    mgpu_store(goc_ref, slot, goc0_s)
                    mgpu_store(goc_ref, slot + jnp.int32(1), goc1_s)
                    mgpu_store(goc_ref, slot + jnp.int32(2), goc2_s)
            return None

        lax.cond(any_act, _do_bwd, _do_zero_direct if all_direct else (lambda _: None), None)

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for _, sz in out_specs),
        grid=(bc_total, n_blocks),
        input_output_aliases=None if all_direct else {n_ro + i: i for i in range(n_out)},
        compiler_params=None,
    )(*ro_args, *zero_bufs)
    res_t = tuple(res) if isinstance(res, (tuple, list)) else (res,)
    out_map_r = {name: arr for (name, _), arr in zip(out_specs, res_t, strict=True)}
    z1 = jnp.zeros((1,), dtype=jnp.float32)
    gm_ret = out_map_r.get("gm")
    if gm_ret is None:
        gm_ret = jnp.zeros((m_elems,), dtype=jnp.float32)
    goc_ret = out_map_r.get("goc")
    if goc_ret is None:
        goc_ret = jnp.zeros((oc_elems,), dtype=jnp.float32) if compute_cam_grad else z1
    else:
        goc_ret = _fixed_order_sum(goc_ret.reshape(bc_total, n_blocks, 3), axis=1).reshape(-1)
        goc_ret = jnp.pad(goc_ret, (0, oc_elems - goc_ret.shape[0]))
    return gm_ret, goc_ret, out_map_r["gc0"], out_map_r.get("gcN", z1)


def _sh_dirs_bwd_pallas(
    dirs_1d: Array,
    coeffs_1d: Array,
    mask_1d: Array,
    v_out_1d: Array,
    *,
    m_count: int,
    c_total_elems: int,
    n_cams: int,
    n_gauss: int,
    k_stride: int,
    deg: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    direct_coeff_store: bool,
) -> tuple[Array, Array]:
    num_bases = (deg + 1) ** 2
    block = 128
    n_blocks = cdiv(m_count, block)
    d_elems = max(m_count * 3, 1)
    c_elems = max(c_total_elems, 1)

    if direct_coeff_store and k_stride == num_bases and c_elems == m_count * k_stride * cdim:
        zero_bufs: tuple[Array, ...] = ()
        aliases: dict[int, int] | None = None
    else:
        zero_bufs = mgpu_zero_buffers([c_elems])
        aliases = {4: 1}

    def kernel(*k_args):
        d_ref, c_ref, msk_ref, v_ref = k_args[:4]
        off = 4 + len(zero_bufs)
        gd_ref, gc_ref = k_args[off], k_args[off + 1]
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
            inv_n = x

        bases, dbx, dby, dbz = _sh_bases_and_derivs(x, y, z, deg)
        if coeff_mode == 0:
            g_id = idx
        elif coeff_mode == 1:
            bc = idx // jnp.int32(n_gauss)
            b_idx = bc // jnp.int32(n_cams)
            n = idx - bc * jnp.int32(n_gauss)
            g_id = b_idx * jnp.int32(n_gauss) + n
        else:
            g_id = idx % jnp.int32(n_gauss)

        v_base = idx * jnp.int32(cdim)
        v_chs = [
            jnp.where(vis, mgpu_load(v_ref, v_base + jnp.int32(ch), mask=vis, other=z0), z0)
            for ch in range(cdim)
        ]

        vgx = mgpu_zeros(block, jnp.float32)
        vgy = vgx
        vgz = vgx
        for k in range(num_bases):
            bk = bases[k]
            base_k = (g_id * jnp.int32(k_stride) + jnp.int32(k)) * jnp.int32(cdim)
            vc_sum = mgpu_zeros(block, jnp.float32)
            for ch in range(cdim):
                c_idx = base_k + jnp.int32(ch)
                gk_val = jnp.where(vis, bk * v_chs[ch], z0)
                if direct_coeff_store:
                    mgpu_store(gc_ref, c_idx, gk_val, mask=in_b)
                else:
                    mgpu_atomic_add(gc_ref, c_idx, gk_val, mask=vis)
                if deg > 0 and k > 0:
                    ck = mgpu_load(c_ref, c_idx, mask=vis, other=z0)
                    vc_sum = vc_sum + v_chs[ch] * ck
            if deg > 0 and k > 0:
                vgx = vgx + vc_sum * dbx[k]
                vgy = vgy + vc_sum * dby[k]
                vgz = vgz + vc_sum * dbz[k]

        if deg > 0:
            dot = vgx * x + vgy * y + vgz * z
            gd0 = jnp.where(vis, (vgx - dot * x) * inv_n, z0)
            gd1 = jnp.where(vis, (vgy - dot * y) * inv_n, z0)
            gd2 = jnp.where(vis, (vgz - dot * z) * inv_n, z0)
        else:
            gd0 = mgpu_zeros(block, jnp.float32)
            gd1 = gd0
            gd2 = gd0
        mgpu_store(gd_ref, idx * jnp.int32(3), gd0, mask=in_b)
        mgpu_store(gd_ref, idx * jnp.int32(3) + jnp.int32(1), gd1, mask=in_b)
        mgpu_store(gd_ref, idx * jnp.int32(3) + jnp.int32(2), gd2, mask=in_b)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((d_elems,), jnp.float32),
            jax.ShapeDtypeStruct((c_elems,), jnp.float32),
        ),
        grid=(n_blocks,),
        input_output_aliases=aliases,
    )(dirs_1d, coeffs_1d, mask_1d, v_out_1d, *zero_bufs)
