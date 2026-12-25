# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU trainer-tail SelectiveAdam and MCMC noise-injection kernels."""

from __future__ import annotations

from typing import Any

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

from ..constants import SH_C0
from ._adam_common import (
    _INV_SH_C0 as _INV_SH_C0,
    _SHN_CS_MAX_ROWS_BLACKWELL as _SHN_CS_MAX_ROWS_BLACKWELL,
    _mlir_adam_elem as _mlir_adam_elem,
)
from ._adam_tail_shn import _build_shn_phase3_emitters
from ._mcmc_noise import mcmc_inject_noise_pallas as mcmc_inject_noise_pallas
from ._mgpu import _is_blackwell, mgpu_call
from ._mgpu_mem import _REF_RO, _REF_RW
from ._ptx import (
    _mlir_sigmoid,
    _ptx_ld_global_l2_last_f32,
    _ptx_popc,
    _ptx_rcp_approx,
    _ptx_rsqrt_approx,
    _ptx_vote_ballot,
)
from ._sh_common import _mlir_sh_bases_eval, _mlir_sh_deriv_accum


def selective_adam_trainer_tail_pallas(
    params: tuple[Array, Array, Array, Array, Array, Array],
    grads: tuple[Array, Array, Array, Array, Array, Array],
    exp_avgs: tuple[Array, Array, Array, Array, Array, Array],
    exp_avg_sqs: tuple[Array, Array, Array, Array, Array, Array],
    *,
    scales_act: Array | None,
    opacities_act: Array | None,
    radii: Array,
    o_cam_plus: Array,
    raw_2d: Array,
    grad2d: Array,
    count: Array,
    radii_stat: Array,
    n_active: Array,
    lrs: Array,
    sh_degree: int,
    b1: float,
    b2: float,
    eps: float,
    scale_x: float,
    scale_y: float,
    inv_max_wh: float,
    apply_exp_sigmoid: bool = True,
    fuse_shN: bool = True,
    fuse_stats: bool = True,
    need_radii_stat: bool = False,
    is_bucketed: bool = False,
    g_means_extra: Array | None = None,
    sh_colors: Array | None = None,
    sh_grad_masked: bool = False,
    projection_updated: bool = False,
    dense_scales: bool = False,
    dense_opacities: bool = False,
    scale_reg: float = 0.0,
    opacity_reg: float = 0.0,
    active_sh_degree: Array | None = None,
    sr_seed: Array | None = None,
    shn_v_thr: Array | None = None,
    vis_words: Array | None = None,
) -> tuple[
    tuple[Array, Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array, Array],
    Array,
    Array,
    Array,
]:
    """Single-launch 256-thread Mosaic GPU trainer tail with fused SH bwd & compacted shN.

    With ``apply_exp_sigmoid``, use the supplied activations for the chain rule. When the
    projection fused their computation, ``None`` recomputes them from the pre-update values.
    For deferred SH, supply either the clamped ``sh_colors`` or ``sh_grad_masked=True``
    when the rasterizer already applied the clamp derivative to the RGB gradient.
    With ``projection_updated``, forward the updated quaternions, log-scales and
    moments unchanged; only opacity remains in the first pass.
    ``vis_words`` (one ``int32`` per 32 rows, bit ``j`` = ``radii[32 * w + j] > 0``) replaces
    the radii read when ``need_radii_stat`` is off.
    """
    n_rows = int(params[0].shape[0])
    if n_rows == 0:
        return params, exp_avgs, exp_avg_sqs, grad2d, count, radii_stat
    use_words = bool(
        vis_words is not None and not need_radii_stat and int(vis_words.size) == -(-n_rows // 32)
    )

    shapes = tuple(p.shape for p in params)
    d_shN = int(params[5].size) // max(n_rows, 1)
    has_shN = d_shN > 0
    m5_is_bf16 = has_shN and exp_avgs[5].dtype == jnp.bfloat16
    v5_is_bf16 = has_shN and exp_avg_sqs[5].dtype == jnp.bfloat16
    shn_row_v = bool(
        has_shN
        and m5_is_bf16
        and exp_avg_sqs[5].dtype == jnp.float32
        and int(exp_avg_sqs[5].size) == n_rows
        and d_shN > 1
    )
    shn_rms_row = bool(
        has_shN
        and int(exp_avgs[5].size) == 0
        and exp_avg_sqs[5].dtype == jnp.float32
        and int(exp_avg_sqs[5].size) == n_rows
        and d_shN > 1
    )
    shn_any_row_v = bool(shn_row_v or shn_rms_row)
    has_shn_v_thr = bool(shn_v_thr is not None and shn_any_row_v and fuse_shN and has_shN)
    if m5_is_bf16 != v5_is_bf16 and not shn_row_v:
        raise ValueError(
            "shN exp_avgs and exp_avg_sqs must share dtype (both float32 or both bfloat16), "
            "or use bfloat16/empty exp_avg with row-wise float32 exp_avg_sq"
        )
    if shn_any_row_v and not fuse_shN:
        raise ValueError("row-wise float32 exp_avg_sq for shN requires fuse_shN=True")
    shn_bf16 = bool(m5_is_bf16 and v5_is_bf16)
    shn_m_bf16 = bool(shn_bf16 or shn_row_v)
    num_shn_bands = d_shN // 3
    active_bands = min((sh_degree + 1) ** 2 - 1, num_shn_bands)
    active_elems = active_bands * 3
    bv_stride = active_bands | 1
    c_stride = active_elems | 1
    need_shn_recon = bool(fuse_shN and has_shN and active_bands > 0)
    has_dyn_sh = bool(active_sh_degree is not None and need_shn_recon)
    load_sh_colors = sh_colors is not None
    fuse_sh_bwd = load_sh_colors or sh_grad_masked
    need_dir_grad = bool(fuse_sh_bwd and need_shn_recon)
    has_means_extra = g_means_extra is not None
    load_scales = apply_exp_sigmoid and scales_act is not None and not projection_updated
    load_opacities = apply_exp_sigmoid and opacities_act is not None
    scale_reg_py = float(scale_reg)
    opacity_reg_py = float(opacity_reg)
    has_dense_reg = bool(
        dense_scales or dense_opacities or scale_reg_py > 0.0 or opacity_reg_py > 0.0
    )
    rows_per_cta = 32
    # On Blackwell's large L2, scalar streaming (evict-first) on 180B shN rows
    # thrashes shared cache-line sectors across neighboring visible rows at scale.
    use_shn_cs = (not _is_blackwell()) or n_rows <= _SHN_CS_MAX_ROWS_BLACKWELL
    cache_means = not use_shn_cs and d_shN == 45 and not (shn_bf16 or shn_any_row_v)

    # Phase 4 (fused SH bwd) updates the means of the CTA's rows on warp 0 alone. Warps 5..7
    # (96 threads) are idle in Pass 2, so they stage those 96 elements' gradient (+ extra
    # gradient), moments and parameter in SMEM: [g0 | gm_ex? | m | v | p], 96 floats each.
    mpre_n = rows_per_cta * 3
    mpre_fields = 5 if has_means_extra else 4

    b1_py = float(b1)
    b2_py = float(b2)
    om_b1_py = float(1.0 - b1)
    om_b2_py = float(1.0 - b2)
    eps_py = float(eps)

    def kernel(*refs):
        gs = [refs[4 * k + 1] for k in range(6)]
        sa_ref, oa_ref, rad_ref, ocp_ref, raw2d_ref = (
            refs[24],
            refs[25],
            refs[26],
            refs[27],
            refs[28],
        )
        n_act_ref, lrs_ref, gm_extra_ref, sh_col_ref = refs[32], refs[33], refs[34], refs[35]
        out_base = 36
        ops = [refs[out_base + 3 * k] for k in range(5)]
        oms = [refs[out_base + 3 * k + 1] for k in range(5)]
        ovs = [refs[out_base + 3 * k + 2] for k in range(5)]
        cur = out_base + 15
        if has_shN:
            if shn_rms_row:
                op_shn, om_shn, ov_shn = refs[cur], None, refs[cur + 1]
                cur += 2
            else:
                op_shn, om_shn, ov_shn = refs[cur], refs[cur + 1], refs[cur + 2]
                cur += 3
        else:
            op_shn = om_shn = ov_shn = None
        if fuse_stats:
            og2d_ref, ocnt_ref = refs[cur], refs[cur + 1]
            cur += 2
            orstat_ref = refs[cur] if need_radii_stat else None
            if need_radii_stat:
                cur += 1
        else:
            og2d_ref = ocnt_ref = orstat_ref = None
        s_rows_ref = None
        if not use_words:
            s_rows_ref = refs[cur]
            cur += 1
        need_s_meta = (not use_words) or need_shn_recon
        s_meta_ref = None
        if need_s_meta:
            s_meta_ref = refs[cur]
            cur += 1
        s_means_ref = s_vo_ref = s_bv_ref = s_dir_ref = s_c_ref = s_mpre_ref = s_vden_ref = None
        if need_shn_recon:
            s_vo_ref, s_bv_ref = refs[cur], refs[cur + 1]
            cur += 2
            if need_dir_grad:
                s_dir_ref, s_c_ref, s_mpre_ref = refs[cur], refs[cur + 1], refs[cur + 2]
                cur += 3
            else:
                s_means_ref = refs[cur]
                cur += 1
        if shn_any_row_v:
            s_vden_ref = refs[cur]
            cur += 1

        active_refs: list[Any] = []
        active_ref_types: list[Any] = []
        ridx: dict[str, int] = {}

        def _add_ref(name: str, ref: Any, *, writable: bool = False) -> None:
            ridx[name] = len(active_refs)
            active_refs.append(ref)
            active_ref_types.append(_REF_RW if writable else _REF_RO)

        for k in range(5):
            if projection_updated and k in (1, 2):
                continue
            _add_ref(f"g{k}", gs[k], writable=False)
            _add_ref(f"op{k}", ops[k], writable=True)
            _add_ref(f"om{k}", oms[k], writable=True)
            _add_ref(f"ov{k}", ovs[k], writable=True)
        _add_ref("rad", rad_ref, writable=False)
        _add_ref("lrs", lrs_ref, writable=False)
        if not use_words:
            _add_ref("s_rows", s_rows_ref, writable=True)
        if need_s_meta:
            _add_ref("s_meta", s_meta_ref, writable=True)
        if load_scales:
            _add_ref("sa", sa_ref, writable=False)
        if load_opacities:
            _add_ref("oa", oa_ref, writable=False)
        if fuse_stats:
            _add_ref("raw2d", raw2d_ref, writable=False)
            _add_ref("og2d", og2d_ref, writable=True)
            _add_ref("ocnt", ocnt_ref, writable=True)
            if need_radii_stat:
                _add_ref("orstat", orstat_ref, writable=True)
        if is_bucketed or has_dyn_sh or shn_bf16 or has_shn_v_thr:
            _add_ref("n_act", n_act_ref, writable=False)
        if has_means_extra:
            _add_ref("gm_ex", gm_extra_ref, writable=False)
        if load_sh_colors:
            _add_ref("sh_col", sh_col_ref, writable=False)
        if has_shN:
            _add_ref("op5", op_shn, writable=True)
            if not shn_rms_row:
                _add_ref("om5", om_shn, writable=True)
            _add_ref("ov5", ov_shn, writable=True)
            if not fuse_shN:
                _add_ref("g5", gs[5], writable=False)
            if need_shn_recon:
                _add_ref("ocp", ocp_ref, writable=False)
                _add_ref("s_vo", s_vo_ref, writable=True)
                _add_ref("s_bv", s_bv_ref, writable=True)
                if need_dir_grad:
                    _add_ref("s_dir", s_dir_ref, writable=True)
                    _add_ref("s_c", s_c_ref, writable=True)
                    _add_ref("s_mpre", s_mpre_ref, writable=True)
                else:
                    _add_ref("s_means", s_means_ref, writable=True)
            if shn_any_row_v:
                _add_ref("s_vden", s_vden_ref, writable=True)

        @plgpu.inline_mgpu(arg_types=tuple(active_ref_types), return_type=())
        def _tail_mgpu(ctx, *refs_ir):
            del ctx

            def ir_r(name: str) -> ir.Value:
                return refs_ir[ridx[name]]

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            pid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            c0_i1 = arith.constant(i1, 0)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c3_i32 = arith.constant(i32, 3)
            c32_i32 = arith.constant(i32, 32)
            c96_i32 = arith.constant(i32, 96)
            c128_i32 = arith.constant(i32, 128)
            c160_i32 = arith.constant(i32, 160)
            c224_i32 = arith.constant(i32, 224)
            c0_idx = arith.constant(idx_ty, 0)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c3_idx = arith.constant(idx_ty, 3)
            c4_idx = arith.constant(idx_ty, 4)
            c5_idx = arith.constant(idx_ty, 5)
            c0_f32 = arith.constant(f32, 0.0)
            c1_f32 = arith.constant(f32, 1.0)
            c_eps_n = arith.constant(f32, 1e-24)

            b1_c = arith.constant(f32, b1_py)
            omb1_c = arith.constant(f32, om_b1_py)
            b2_c = arith.constant(f32, b2_py)
            omb2_c = arith.constant(f32, om_b2_py)
            eps_c = arith.constant(f32, eps_py)
            k_sx = arith.constant(f32, float(scale_x))
            k_sy = arith.constant(f32, float(scale_y))
            k_inv_max_wh = arith.constant(f32, float(inv_max_wh))
            k_sh_c0 = arith.constant(f32, float(SH_C0))
            k_inv_sh_c0 = arith.constant(f32, float(_INV_SH_C0))

            g_base_i32 = arith.muli(pid_i32, c32_i32)
            g_base_idx = arith.index_cast(idx_ty, g_base_i32)
            c_n_rows_i32 = arith.constant(i32, n_rows)

            s_rows_r = None if use_words else ir_r("s_rows")
            s_meta_r = ir_r("s_meta") if need_s_meta else None
            lrs_r = ir_r("lrs")

            # Phase 0: build vis_mask, n_act_cta & act_mask.
            # When vis_words is provided, every thread loads the single CTA word directly
            # (uniform broadcast) and empty CTAs exit immediately with ZERO barriers and ZERO s_rows!
            if use_words:
                raw_word = memref_d.load(ir_r("rad"), [arith.index_cast(idx_ty, pid_i32)])
                n_lim = c_n_rows_i32
                if is_bucketed:
                    n_lim = arith.minsi(n_lim, memref_d.load(ir_r("n_act"), [c0_idx]))
                rem_c = arith.maxsi(arith.subi(n_lim, g_base_i32), c0_i32)
                full32 = arith.cmpi(arith.CmpIPredicate.sge, rem_c, c32_i32)
                sh_amt = arith.andi(rem_c, arith.constant(i32, 31))
                part_mask = arith.subi(arith.shli(c1_i32, sh_amt), c1_i32)
                act_mask_all = arith.select(full32, arith.constant(i32, -1), part_mask)
                vis_mask = arith.andi(raw_word, act_mask_all)
                n_act_cta = _ptx_popc(vis_mask)
                act_mask = act_mask_all if has_dense_reg else vis_mask
            else:
                assert s_rows_r is not None and s_meta_r is not None
                # Warp 0 checks radii, builds vis_mask & compacts active row indices.
                if_t32 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32))
                with ir.InsertionPoint(if_t32.then_block):
                    g_i32 = arith.addi(g_base_i32, tid_i32)
                    in_act = arith.cmpi(arith.CmpIPredicate.slt, g_i32, c_n_rows_i32)
                    if is_bucketed:
                        n_act_v = memref_d.load(ir_r("n_act"), [c0_idx])
                        in_act = arith.andi(
                            in_act, arith.cmpi(arith.CmpIPredicate.slt, g_i32, n_act_v)
                        )
                    if_in = scf.IfOp(in_act, [i1], has_else=True)
                    with ir.InsertionPoint(if_in.then_block):
                        g2_idx = arith.muli(arith.index_cast(idx_ty, g_i32), c2_idx)
                        rx = memref_d.load(ir_r("rad"), [g2_idx])
                        ry = memref_d.load(ir_r("rad"), [arith.addi(g2_idx, c1_idx)])
                        scf.yield_(
                            [
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                                    arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                                )
                            ]
                        )
                    with ir.InsertionPoint(if_in.else_block):
                        scf.yield_([c0_i1])
                    v_out = if_in.results[0]
                    vmask = _ptx_vote_ballot(v_out)
                    amask = _ptx_vote_ballot(in_act) if has_dense_reg else None
                    below = arith.subi(arith.shli(c1_i32, tid_i32), c1_i32)
                    rank = _ptx_popc(arith.andi(vmask, below))
                    if_vr = scf.IfOp(v_out)
                    with ir.InsertionPoint(if_vr.then_block):
                        memref_d.store(tid_i32, s_rows_r, [arith.index_cast(idx_ty, rank)])
                        scf.yield_([])
                    if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                    with ir.InsertionPoint(if_l0.then_block):
                        memref_d.store(vmask, s_meta_r, [c0_idx])
                        memref_d.store(_ptx_popc(vmask), s_meta_r, [c1_idx])
                        if amask is not None:
                            memref_d.store(amask, s_meta_r, [c3_idx])
                        scf.yield_([])
                    scf.yield_([])
                gpu_d.barrier()

                vis_mask = memref_d.load(s_meta_r, [c0_idx])
                n_act_cta = memref_d.load(s_meta_r, [c1_idx])
                act_mask = memref_d.load(s_meta_r, [c3_idx]) if has_dense_reg else vis_mask

            def _row_visible(row_i32: ir.Value) -> ir.Value:
                return arith.cmpi(
                    arith.CmpIPredicate.ne,
                    arith.andi(arith.shrui(vis_mask, row_i32), c1_i32),
                    c0_i32,
                )

            def _row_active(row_i32: ir.Value) -> ir.Value:
                return arith.cmpi(
                    arith.CmpIPredicate.ne,
                    arith.andi(arith.shrui(act_mask, row_i32), c1_i32),
                    c0_i32,
                )

            def _load_sh_grad(idx: ir.Value) -> ir.Value:
                grad = memref_d.load(ir_r("g4"), [idx])
                if load_sh_colors:
                    color = memref_d.load(ir_r("sh_col"), [idx])
                    grad = arith.select(
                        arith.cmpf(arith.CmpFPredicate.OGT, color, c0_f32), grad, c0_f32
                    )
                return grad

            def _emit_opacity() -> None:
                r_o = arith.subi(tid_i32, c224_i32)
                if_vo_p = scf.IfOp(
                    _row_active(r_o)
                    if (dense_opacities or opacity_reg_py > 0.0)
                    else _row_visible(r_o)
                )
                with ir.InsertionPoint(if_vo_p.then_block):
                    idx_o = arith.addi(g_base_idx, arith.index_cast(idx_ty, r_o))
                    gv_o = memref_d.load(ir_r("g3"), [idx_o])
                    if opacity_reg_py > 0.0:
                        n_eff_o = (
                            arith.sitofp(f32, memref_d.load(ir_r("n_act"), [c0_idx]))
                            if is_bucketed
                            else arith.constant(f32, float(n_rows))
                        )
                        denom_o = arith.maximumf(n_eff_o, c1_f32)
                        gv_o = arith.addf(
                            gv_o,
                            arith.mulf(
                                arith.constant(f32, opacity_reg_py),
                                _ptx_rcp_approx(denom_o),
                            ),
                        )
                    pv_o = memref_d.load(ir_r("op3"), [idx_o])
                    if apply_exp_sigmoid:
                        oa_v = (
                            memref_d.load(ir_r("oa"), [idx_o])
                            if load_opacities
                            else _mlir_sigmoid(pv_o)
                        )
                        gv_o = arith.mulf(gv_o, arith.mulf(oa_v, arith.subf(c1_f32, oa_v)))
                    _mlir_adam_elem(
                        ir_r("op3"),
                        ir_r("om3"),
                        ir_r("ov3"),
                        idx_o,
                        gv_o,
                        memref_d.load(lrs_r, [c3_idx]),
                        b1_c,
                        omb1_c,
                        b2_c,
                        omb2_c,
                        eps_c,
                        skip_zero_state=True,
                        pv_pre_val=pv_o,
                    )
                    scf.yield_([])

            def _emit_pass1(base_3_v: ir.Value, base_4_v: ir.Value) -> None:
                if projection_updated:
                    if_op = scf.IfOp(arith.cmpi(arith.CmpIPredicate.uge, tid_i32, c224_i32))
                    with ir.InsertionPoint(if_op.then_block):
                        _emit_opacity()
                        scf.yield_([])
                    return
                # Parallel Pass 1 (ALL 256 threads busy!):
                #   quats (0..127) + scales (128..223) + opacities (224..255)
                if_p1_q = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c128_i32), has_else=True
                )
                with ir.InsertionPoint(if_p1_q.then_block):
                    r_q = arith.shrui(tid_i32, arith.constant(i32, 2))
                    if_vq = scf.IfOp(_row_visible(r_q))
                    with ir.InsertionPoint(if_vq.then_block):
                        idx_q = arith.addi(base_4_v, tid)
                        _mlir_adam_elem(
                            ir_r("op2"),
                            ir_r("om2"),
                            ir_r("ov2"),
                            idx_q,
                            memref_d.load(ir_r("g2"), [idx_q]),
                            memref_d.load(lrs_r, [c2_idx]),
                            b1_c,
                            omb1_c,
                            b2_c,
                            omb2_c,
                            eps_c,
                            skip_zero_state=True,
                            hoist_p=True,
                        )
                        scf.yield_([])
                    scf.yield_([])
                with ir.InsertionPoint(if_p1_q.else_block):
                    if_p1_s = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c224_i32), has_else=True
                    )
                    with ir.InsertionPoint(if_p1_s.then_block):
                        loc_s = arith.subi(tid_i32, c128_i32)
                        r_s = arith.divui(loc_s, c3_i32)
                        if_vs_p = scf.IfOp(
                            _row_active(r_s)
                            if (dense_scales or scale_reg_py > 0.0)
                            else _row_visible(r_s)
                        )
                        with ir.InsertionPoint(if_vs_p.then_block):
                            idx_s = arith.addi(base_3_v, arith.index_cast(idx_ty, loc_s))
                            gv_s = memref_d.load(ir_r("g1"), [idx_s])
                            if scale_reg_py > 0.0:
                                n_eff_s = (
                                    arith.sitofp(f32, memref_d.load(ir_r("n_act"), [c0_idx]))
                                    if is_bucketed
                                    else arith.constant(f32, float(n_rows))
                                )
                                denom_s = arith.maximumf(
                                    arith.mulf(arith.constant(f32, 3.0), n_eff_s), c1_f32
                                )
                                gv_s = arith.addf(
                                    gv_s,
                                    arith.mulf(
                                        arith.constant(f32, scale_reg_py), _ptx_rcp_approx(denom_s)
                                    ),
                                )
                            pv_s = memref_d.load(ir_r("op1"), [idx_s])
                            if apply_exp_sigmoid:
                                sa_v = (
                                    memref_d.load(ir_r("sa"), [idx_s])
                                    if load_scales
                                    else math_d.exp(pv_s)
                                )
                                gv_s = arith.mulf(gv_s, sa_v)
                            _mlir_adam_elem(
                                ir_r("op1"),
                                ir_r("om1"),
                                ir_r("ov1"),
                                idx_s,
                                gv_s,
                                memref_d.load(lrs_r, [c1_idx]),
                                b1_c,
                                omb1_c,
                                b2_c,
                                omb2_c,
                                eps_c,
                                skip_zero_state=True,
                                pv_pre_val=pv_s,
                            )
                            scf.yield_([])
                        scf.yield_([])
                    with ir.InsertionPoint(if_p1_s.else_block):
                        _emit_opacity()
                        scf.yield_([])
                    scf.yield_([])

            if has_dense_reg:
                if_act_outer = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, act_mask, c0_i32))
                with ir.InsertionPoint(if_act_outer.then_block):
                    _emit_pass1(arith.muli(g_base_idx, c3_idx), arith.muli(g_base_idx, c4_idx))
                    scf.yield_([])

            if_any = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, vis_mask, c0_i32))
            with ir.InsertionPoint(if_any.then_block):
                base_3 = arith.muli(g_base_idx, c3_idx)
                if not has_dense_reg:
                    _emit_pass1(base_3, arith.muli(g_base_idx, c4_idx))

                # Parallel Pass 2 (NO barrier needed after Pass 1!):
                #   - tid 0..95:   sh0 Adam (+ clamp & store s_vo)
                #   - tid 96..127: DefaultStrategy stats (hidden in parallel!)
                #   - tid 128..159 (if need_dir_grad): Warp 4 computes s_bv, s_dir & hvo_mask in parallel!
                #   - tid 128..223 (if not need_dir_grad): means Adam (+ store s_means if need_shn_recon)
                if_p2_0 = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c96_i32), has_else=True
                )
                with ir.InsertionPoint(if_p2_0.then_block):
                    r_0 = arith.divui(tid_i32, c3_i32)
                    if_v0 = scf.IfOp(_row_visible(r_0))
                    with ir.InsertionPoint(if_v0.then_block):
                        idx_0 = arith.addi(base_3, tid)
                        gv_0 = _load_sh_grad(idx_0)
                        if fuse_sh_bwd:
                            if need_shn_recon:
                                memref_d.store(gv_0, ir_r("s_vo"), [tid])
                            gv_0 = arith.mulf(gv_0, k_sh_c0)
                        elif need_shn_recon:
                            memref_d.store(arith.mulf(gv_0, k_inv_sh_c0), ir_r("s_vo"), [tid])
                        _mlir_adam_elem(
                            ir_r("op4"),
                            ir_r("om4"),
                            ir_r("ov4"),
                            idx_0,
                            gv_0,
                            memref_d.load(lrs_r, [c4_idx]),
                            b1_c,
                            omb1_c,
                            b2_c,
                            omb2_c,
                            eps_c,
                            skip_zero_state=True,
                            hoist_p=True,
                        )
                        scf.yield_([])
                    scf.yield_([])
                with ir.InsertionPoint(if_p2_0.else_block):
                    if_p2_st = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c128_i32), has_else=True
                    )
                    with ir.InsertionPoint(if_p2_st.then_block):
                        if fuse_stats:
                            r_st = arith.subi(tid_i32, c96_i32)
                            if_vst = scf.IfOp(_row_visible(r_st))
                            with ir.InsertionPoint(if_vst.then_block):
                                g_idx = arith.addi(g_base_idx, arith.index_cast(idx_ty, r_st))
                                g2_idx = arith.muli(g_idx, c2_idx)
                                r2_r = ir_r("raw2d")
                                g2d_r = ir_r("og2d")
                                cnt_r = ir_r("ocnt")
                                gx = arith.mulf(memref_d.load(r2_r, [g2_idx]), k_sx)
                                gy = arith.mulf(
                                    memref_d.load(r2_r, [arith.addi(g2_idx, c1_idx)]), k_sy
                                )
                                gnorm = math_d.sqrt(math_d.fma(gy, gy, arith.mulf(gx, gx)))
                                memref_d.store(
                                    arith.addf(memref_d.load(g2d_r, [g_idx]), gnorm),
                                    g2d_r,
                                    [g_idx],
                                )
                                memref_d.store(
                                    arith.addf(memref_d.load(cnt_r, [g_idx]), c1_f32),
                                    cnt_r,
                                    [g_idx],
                                )
                                if need_radii_stat:
                                    rst_r = ir_r("orstat")
                                    rx = memref_d.load(ir_r("rad"), [g2_idx])
                                    ry = memref_d.load(ir_r("rad"), [arith.addi(g2_idx, c1_idx)])
                                    rmax_f = arith.mulf(
                                        arith.sitofp(f32, arith.maxsi(rx, ry)), k_inv_max_wh
                                    )
                                    memref_d.store(
                                        arith.maximumf(memref_d.load(rst_r, [g_idx]), rmax_f),
                                        rst_r,
                                        [g_idx],
                                    )
                                scf.yield_([])
                        scf.yield_([])
                    with ir.InsertionPoint(if_p2_st.else_block):
                        if need_dir_grad:
                            # Warp 4 (tid 128..159) evaluates SH bases & s_dir in parallel with sh0/stats!
                            # op0 (means) is read-only here because means Adam runs in Pass 4.
                            if_w4 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c160_i32),
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_w4.then_block):
                                lane_r = arith.subi(tid_i32, c128_i32)
                                lane_r_idx = arith.index_cast(idx_ty, lane_r)
                                if_v4 = scf.IfOp(_row_visible(lane_r), [i1], has_else=True)
                                with ir.InsertionPoint(if_v4.then_block):
                                    row3_g = arith.addi(base_3, arith.muli(lane_r_idx, c3_idx))
                                    nz_vo = c0_i1
                                    for d_i in range(3):
                                        off_d = (
                                            row3_g
                                            if d_i == 0
                                            else arith.addi(row3_g, arith.constant(idx_ty, d_i))
                                        )
                                        vo_d = _load_sh_grad(off_d)
                                        nz_vo = arith.ori(
                                            nz_vo, arith.cmpf(arith.CmpFPredicate.UNE, vo_d, c0_f32)
                                        )
                                    scf.yield_([nz_vo])
                                with ir.InsertionPoint(if_v4.else_block):
                                    scf.yield_([c0_i1])
                                has_vo_r = if_v4.results[0]
                                hvo_m = _ptx_vote_ballot(has_vo_r)
                                if_l0_4 = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.eq, lane_r, c0_i32)
                                )
                                with ir.InsertionPoint(if_l0_4.then_block):
                                    memref_d.store(hvo_m, s_meta_r, [c2_idx])
                                    scf.yield_([])
                                if_hvo4 = scf.IfOp(has_vo_r)
                                with ir.InsertionPoint(if_hvo4.then_block):
                                    ocp_r = ir_r("ocp")
                                    op0_r = ir_r("op0")
                                    row3_g = arith.addi(base_3, arith.muli(lane_r_idx, c3_idx))
                                    dx = arith.addf(
                                        memref_d.load(op0_r, [row3_g]),
                                        memref_d.load(ocp_r, [c0_idx]),
                                    )
                                    dy = arith.addf(
                                        memref_d.load(op0_r, [arith.addi(row3_g, c1_idx)]),
                                        memref_d.load(ocp_r, [c1_idx]),
                                    )
                                    dz = arith.addf(
                                        memref_d.load(op0_r, [arith.addi(row3_g, c2_idx)]),
                                        memref_d.load(ocp_r, [c2_idx]),
                                    )
                                    r2 = math_d.fma(dz, dz, math_d.fma(dy, dy, arith.mulf(dx, dx)))
                                    ok_n = arith.cmpf(arith.CmpFPredicate.OGT, r2, c_eps_n)
                                    inv_n = arith.select(
                                        ok_n,
                                        _ptx_rsqrt_approx(arith.select(ok_n, r2, c_eps_n)),
                                        c0_f32,
                                    )
                                    x = arith.mulf(dx, inv_n)
                                    y = arith.mulf(dy, inv_n)
                                    z = arith.mulf(dz, inv_n)
                                    bv = _mlir_sh_bases_eval(x, y, z, sh_degree)
                                    s_bv_r = ir_r("s_bv")
                                    bv_row_base = arith.muli(
                                        lane_r_idx, arith.constant(idx_ty, bv_stride)
                                    )
                                    for k_b in range(1, active_bands + 1):
                                        sm_off = (
                                            bv_row_base
                                            if k_b == 1
                                            else arith.addi(
                                                bv_row_base, arith.constant(idx_ty, k_b - 1)
                                            )
                                        )
                                        memref_d.store(bv[k_b], s_bv_r, [sm_off])
                                    s_dir_r = ir_r("s_dir")
                                    d_base = arith.muli(lane_r_idx, c4_idx)
                                    memref_d.store(x, s_dir_r, [d_base])
                                    memref_d.store(y, s_dir_r, [arith.addi(d_base, c1_idx)])
                                    memref_d.store(z, s_dir_r, [arith.addi(d_base, c2_idx)])
                                    memref_d.store(inv_n, s_dir_r, [arith.addi(d_base, c3_idx)])
                                    scf.yield_([])
                                scf.yield_([])
                            with ir.InsertionPoint(if_w4.else_block):
                                # Warps 5..7 (tid 160..255): stage the means gradient, moments and
                                # parameter of element (tid - 160) for Phase 4, which then reads them
                                # from SMEM instead of waiting on global memory on warp 0 alone. The
                                # barrier before Phase 3 orders these SMEM writes before Phase 4 reads.
                                loc_p = arith.subi(tid_i32, c160_i32)
                                if_vp = scf.IfOp(_row_visible(arith.divui(loc_p, c3_i32)))
                                with ir.InsertionPoint(if_vp.then_block):
                                    loc_p_idx = arith.index_cast(idx_ty, loc_p)
                                    idx_p = arith.addi(base_3, loc_p_idx)
                                    s_mp_r = ir_r("s_mpre")
                                    mp_srcs = [ir_r("g0")]
                                    if has_means_extra:
                                        mp_srcs.append(ir_r("gm_ex"))
                                    mp_srcs.extend((ir_r("om0"), ir_r("ov0")))
                                    mp_vals = [memref_d.load(r_src, [idx_p]) for r_src in mp_srcs]
                                    # Keep means hot for the next projection and SH pass, not the
                                    # much larger stream of coefficients and Adam moments.
                                    mp_vals.append(
                                        _ptx_ld_global_l2_last_f32(ir_r("op0"), idx_p)
                                        if cache_means
                                        else memref_d.load(ir_r("op0"), [idx_p])
                                    )
                                    for f_i, v_f in enumerate(mp_vals):
                                        mp_off = (
                                            loc_p_idx
                                            if f_i == 0
                                            else arith.addi(
                                                loc_p_idx, arith.constant(idx_ty, f_i * mpre_n)
                                            )
                                        )
                                        memref_d.store(v_f, s_mp_r, [mp_off])
                                    scf.yield_([])
                                scf.yield_([])
                        else:
                            if_p2_m = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c224_i32)
                            )
                            with ir.InsertionPoint(if_p2_m.then_block):
                                loc_m = arith.subi(tid_i32, c128_i32)
                                r_m = arith.divui(loc_m, c3_i32)
                                if_vm = scf.IfOp(_row_visible(r_m))
                                with ir.InsertionPoint(if_vm.then_block):
                                    loc_m_idx = arith.index_cast(idx_ty, loc_m)
                                    idx_m = arith.addi(base_3, loc_m_idx)
                                    gv_m = memref_d.load(ir_r("g0"), [idx_m])
                                    if has_means_extra:
                                        gv_m = arith.addf(
                                            gv_m, memref_d.load(ir_r("gm_ex"), [idx_m])
                                        )
                                    pv_m = _mlir_adam_elem(
                                        ir_r("op0"),
                                        ir_r("om0"),
                                        ir_r("ov0"),
                                        idx_m,
                                        gv_m,
                                        memref_d.load(lrs_r, [c0_idx]),
                                        b1_c,
                                        omb1_c,
                                        b2_c,
                                        omb2_c,
                                        eps_c,
                                        skip_zero_state=True,
                                        need_p_ret=need_shn_recon,
                                        hoist_p=True,
                                    )
                                    if need_shn_recon:
                                        assert pv_m is not None
                                        memref_d.store(pv_m, ir_r("s_means"), [loc_m_idx])
                                    scf.yield_([])
                                scf.yield_([])
                        scf.yield_([])
                    scf.yield_([])

                # Phase 3: Compacted 256-thread streaming shN update over ONLY n_act_cta visible rows!
                hvo_mask = c0_i32
                if has_shN:
                    if need_shn_recon:
                        gpu_d.barrier()
                        if not need_dir_grad:
                            s_mn_r = ir_r("s_means")
                            s_vo_r = ir_r("s_vo")
                            s_bv_r = ir_r("s_bv")
                            ocp_r = ir_r("ocp")
                            if_sh_w = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32)
                            )
                            with ir.InsertionPoint(if_sh_w.then_block):
                                if_vsh = scf.IfOp(_row_visible(tid_i32), [i1], has_else=True)
                                with ir.InsertionPoint(if_vsh.then_block):
                                    row3_idx = arith.muli(tid, c3_idx)
                                    vo0 = memref_d.load(s_vo_r, [row3_idx])
                                    vo1 = memref_d.load(s_vo_r, [arith.addi(row3_idx, c1_idx)])
                                    vo2 = memref_d.load(s_vo_r, [arith.addi(row3_idx, c2_idx)])
                                    scf.yield_(
                                        [
                                            arith.ori(
                                                arith.ori(
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.UNE, vo0, c0_f32
                                                    ),
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.UNE, vo1, c0_f32
                                                    ),
                                                ),
                                                arith.cmpf(arith.CmpFPredicate.UNE, vo2, c0_f32),
                                            )
                                        ]
                                    )
                                with ir.InsertionPoint(if_vsh.else_block):
                                    scf.yield_([c0_i1])
                                has_vo_r = if_vsh.results[0]
                                hvo_m = _ptx_vote_ballot(has_vo_r)
                                if_l0_sh = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32)
                                )
                                with ir.InsertionPoint(if_l0_sh.then_block):
                                    memref_d.store(hvo_m, s_meta_r, [c2_idx])
                                    scf.yield_([])
                                if_nz = scf.IfOp(has_vo_r)
                                with ir.InsertionPoint(if_nz.then_block):
                                    row3_idx = arith.muli(tid, c3_idx)
                                    dx = arith.addf(
                                        memref_d.load(s_mn_r, [row3_idx]),
                                        memref_d.load(ocp_r, [c0_idx]),
                                    )
                                    dy = arith.addf(
                                        memref_d.load(s_mn_r, [arith.addi(row3_idx, c1_idx)]),
                                        memref_d.load(ocp_r, [c1_idx]),
                                    )
                                    dz = arith.addf(
                                        memref_d.load(s_mn_r, [arith.addi(row3_idx, c2_idx)]),
                                        memref_d.load(ocp_r, [c2_idx]),
                                    )
                                    r2 = math_d.fma(dz, dz, math_d.fma(dy, dy, arith.mulf(dx, dx)))
                                    ok_n = arith.cmpf(arith.CmpFPredicate.OGT, r2, c_eps_n)
                                    inv_n = arith.select(
                                        ok_n,
                                        _ptx_rsqrt_approx(arith.select(ok_n, r2, c_eps_n)),
                                        c0_f32,
                                    )
                                    bv = _mlir_sh_bases_eval(
                                        arith.mulf(dx, inv_n),
                                        arith.mulf(dy, inv_n),
                                        arith.mulf(dz, inv_n),
                                        sh_degree,
                                    )
                                    bv_row_base = arith.muli(tid, arith.constant(idx_ty, bv_stride))
                                    for k_b in range(1, active_bands + 1):
                                        sm_off = (
                                            bv_row_base
                                            if k_b == 1
                                            else arith.addi(
                                                bv_row_base, arith.constant(idx_ty, k_b - 1)
                                            )
                                        )
                                        memref_d.store(bv[k_b], s_bv_r, [sm_off])
                                    scf.yield_([])
                                scf.yield_([])
                            gpu_d.barrier()
                        hvo_mask = memref_d.load(s_meta_r, [c2_idx])

                    lr_shn = memref_d.load(lrs_r, [c5_idx])
                    c_d_shn_i32 = arith.constant(i32, d_shN)
                    c_d_shn_idx = arith.constant(idx_ty, d_shN)
                    act_elems_cta = arith.muli(n_act_cta, c_d_shn_i32)
                    base_off = arith.muli(g_base_idx, c_d_shn_idx)
                    op5_r = ir_r("op5")
                    om5_r = None if shn_rms_row else ir_r("om5")
                    ov5_r = ir_r("ov5")
                    sr_seed_slot = 2 if has_dyn_sh else 1
                    shn_sr_seed = (
                        memref_d.load(ir_r("n_act"), [arith.constant(idx_ty, sr_seed_slot)])
                        if shn_bf16
                        else None
                    )
                    if has_dyn_sh:
                        adeg_raw = memref_d.load(ir_r("n_act"), [c1_idx])
                        adeg_p1 = arith.addi(arith.maxsi(adeg_raw, c0_i32), c1_i32)
                        abands_dyn = arith.minsi(
                            arith.subi(arith.muli(adeg_p1, adeg_p1), c1_i32),
                            arith.constant(i32, active_bands),
                        )
                        act_elems_lim = arith.muli(abands_dyn, c3_i32)
                    else:
                        abands_dyn = None
                        act_elems_lim = arith.constant(i32, active_elems)

                    if shn_any_row_v:
                        # Exploit rank-1 SH outer product g[b, c] = bv[b] * vo[c] on warp 0 to update
                        # one FP32 second moment per visible Gaussian and broadcast inv_den in SMEM.
                        s_vden_r = ir_r("s_vden")
                        inv_eps_c = _ptx_rcp_approx(eps_c)
                        v_thr_slot = 1 + int(has_dyn_sh) + int(shn_bf16)
                        if_rv_w = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32))
                        with ir.InsertionPoint(if_rv_w.then_block):
                            v_thr_rv = (
                                arith.bitcast(
                                    f32,
                                    memref_d.load(
                                        ir_r("n_act"), [arith.constant(idx_ty, v_thr_slot)]
                                    ),
                                )
                                if has_shn_v_thr
                                else c0_f32
                            )
                            if_rv_vis = (
                                scf.IfOp(_row_visible(tid_i32), [i1], has_else=True)
                                if has_shn_v_thr
                                else scf.IfOp(_row_visible(tid_i32))
                            )
                            with ir.InsertionPoint(if_rv_vis.then_block):
                                v_idx = arith.addi(g_base_idx, tid)
                                v_old_r = memref_d.load(ov5_r, [v_idx])
                                if need_shn_recon:
                                    s_vo_r2 = ir_r("s_vo")
                                    s_bv_r2 = ir_r("s_bv")
                                    has_vr = arith.cmpi(
                                        arith.CmpIPredicate.ne,
                                        arith.andi(arith.shrui(hvo_mask, tid_i32), c1_i32),
                                        c0_i32,
                                    )
                                    if_mg2 = scf.IfOp(has_vr, [f32], has_else=True)
                                    with ir.InsertionPoint(if_mg2.then_block):
                                        r3_i = arith.muli(tid, c3_idx)
                                        vo0_r = memref_d.load(s_vo_r2, [r3_i])
                                        vo1_r = memref_d.load(s_vo_r2, [arith.addi(r3_i, c1_idx)])
                                        vo2_r = memref_d.load(s_vo_r2, [arith.addi(r3_i, c2_idx)])
                                        vo_sq = math_d.fma(
                                            vo2_r,
                                            vo2_r,
                                            math_d.fma(vo1_r, vo1_r, arith.mulf(vo0_r, vo0_r)),
                                        )
                                        bv_base_r = arith.muli(
                                            tid, arith.constant(idx_ty, bv_stride)
                                        )
                                        bv_sq = c0_f32
                                        for kb_i in range(active_bands):
                                            bv_off_r = (
                                                bv_base_r
                                                if kb_i == 0
                                                else arith.addi(
                                                    bv_base_r, arith.constant(idx_ty, kb_i)
                                                )
                                            )
                                            bv_v = memref_d.load(s_bv_r2, [bv_off_r])
                                            if has_dyn_sh:
                                                assert abands_dyn is not None
                                                bv_v = arith.select(
                                                    arith.cmpi(
                                                        arith.CmpIPredicate.slt,
                                                        arith.constant(i32, kb_i),
                                                        abands_dyn,
                                                    ),
                                                    bv_v,
                                                    c0_f32,
                                                )
                                            bv_sq = (
                                                arith.mulf(bv_v, bv_v)
                                                if kb_i == 0
                                                else math_d.fma(bv_v, bv_v, bv_sq)
                                            )
                                        inv_act_e = (
                                            _ptx_rcp_approx(
                                                arith.sitofp(
                                                    f32, arith.maxsi(act_elems_lim, c1_i32)
                                                )
                                            )
                                            if has_dyn_sh
                                            else arith.constant(
                                                f32, 1.0 / float(max(active_elems, 1))
                                            )
                                        )
                                        scf.yield_(
                                            [arith.mulf(arith.mulf(bv_sq, vo_sq), inv_act_e)]
                                        )
                                    with ir.InsertionPoint(if_mg2.else_block):
                                        scf.yield_([c0_f32])
                                    mean_g2_r = if_mg2.results[0]
                                else:
                                    mean_g2_r = c0_f32
                                nz_vr = arith.ori(
                                    arith.cmpf(arith.CmpFPredicate.UNE, mean_g2_r, c0_f32),
                                    arith.cmpf(arith.CmpFPredicate.UNE, v_old_r, c0_f32),
                                )
                                if_nzv = scf.IfOp(nz_vr, [f32], has_else=True)
                                with ir.InsertionPoint(if_nzv.then_block):
                                    v_new_r = math_d.fma(
                                        omb2_c, mean_g2_r, arith.mulf(b2_c, v_old_r)
                                    )
                                    memref_d.store(v_new_r, ov5_r, [v_idx])
                                    scf.yield_(
                                        [_ptx_rcp_approx(arith.addf(math_d.sqrt(v_new_r), eps_c))]
                                    )
                                with ir.InsertionPoint(if_nzv.else_block):
                                    scf.yield_([inv_eps_c])
                                s_scale_r = (
                                    arith.negf(arith.mulf(lr_shn, if_nzv.results[0]))
                                    if shn_rms_row
                                    else if_nzv.results[0]
                                )
                                memref_d.store(s_scale_r, s_vden_r, [tid])
                                if has_shn_v_thr:
                                    scf.yield_(
                                        [arith.cmpf(arith.CmpFPredicate.OGT, v_old_r, v_thr_rv)]
                                    )
                                else:
                                    scf.yield_([])
                            if has_shn_v_thr:
                                with ir.InsertionPoint(if_rv_vis.else_block):
                                    scf.yield_([c0_i1])
                                g_mask_rv = _ptx_vote_ballot(if_rv_vis.results[0])
                                if_l0_rv = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32)
                                )
                                with ir.InsertionPoint(if_l0_rv.then_block):
                                    memref_d.store(
                                        arith.andi(hvo_mask, g_mask_rv), s_meta_r, [c2_idx]
                                    )
                                    scf.yield_([])
                            scf.yield_([])
                        if not (shn_rms_row and not need_shn_recon):
                            gpu_d.barrier()
                            if has_shn_v_thr and need_shn_recon:
                                hvo_mask = memref_d.load(s_meta_r, [c2_idx])

                    _emit_shn_generic_loop, _emit_shn_phase3_body = _build_shn_phase3_emitters(
                        act_elems_cta=act_elems_cta,
                        act_elems_lim=act_elems_lim,
                        active_elems=active_elems,
                        b1_c=b1_c,
                        b2_c=b2_c,
                        base_off=base_off,
                        bv_stride=bv_stride,
                        c0_f32=c0_f32,
                        c0_i32=c0_i32,
                        c1_i32=c1_i32,
                        c32_i32=c32_i32,
                        c3_i32=c3_i32,
                        c3_idx=c3_idx,
                        c_d_shn_i32=c_d_shn_i32,
                        c_d_shn_idx=c_d_shn_idx,
                        c_stride=c_stride,
                        d_shN=d_shN,
                        eps_c=eps_c,
                        f32=f32,
                        fuse_shN=fuse_shN,
                        has_dyn_sh=has_dyn_sh,
                        hvo_mask=hvo_mask,
                        i32=i32,
                        idx_ty=idx_ty,
                        ir_r=ir_r,
                        lr_shn=lr_shn,
                        n_act_cta=n_act_cta,
                        need_dir_grad=need_dir_grad,
                        need_shn_recon=need_shn_recon,
                        om5_r=om5_r,
                        omb1_c=omb1_c,
                        omb2_c=omb2_c,
                        op5_r=op5_r,
                        ov5_r=ov5_r,
                        s_rows_r=s_rows_r,
                        shn_any_row_v=shn_any_row_v,
                        shn_bf16=shn_bf16,
                        shn_m_bf16=shn_m_bf16,
                        shn_rms_row=shn_rms_row,
                        shn_row_v=shn_row_v,
                        shn_sr_seed=shn_sr_seed,
                        tid_i32=tid_i32,
                        use_shn_cs=use_shn_cs,
                        use_words=use_words,
                        vis_mask=vis_mask,
                    )

                    if shn_rms_row:
                        if need_shn_recon:
                            if_any_hvo = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.ne, hvo_mask, c0_i32)
                            )
                            with ir.InsertionPoint(if_any_hvo.then_block):
                                _emit_shn_phase3_body()
                                scf.yield_([])
                    elif has_dyn_sh:
                        # Zero-gradient bands may still carry moments. Defer the parameter
                        # read until the Adam update actually needs it.
                        enabled = scf.IfOp(
                            arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sgt, act_elems_lim, c0_i32),
                                arith.cmpi(arith.CmpIPredicate.ne, hvo_mask, c0_i32),
                            ),
                            has_else=True,
                        )
                        with ir.InsertionPoint(enabled.then_block):
                            _emit_shn_phase3_body()
                            scf.yield_([])
                        with ir.InsertionPoint(enabled.else_block):
                            _emit_shn_generic_loop(zero_sh=True)
                            scf.yield_([])
                    else:
                        _emit_shn_phase3_body()

                # Phase 4 (fused SH bwd only): Warp 0 computes view-dir grad & updates means!
                # Warps 1..7 have no remaining work and exit immediately (ZERO Barrier 4!).
                if need_dir_grad:
                    if_hvo_sync = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, hvo_mask, c0_i32))
                    with ir.InsertionPoint(if_hvo_sync.then_block):
                        gpu_d.barrier()
                        scf.yield_([])
                    if_p4 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32))
                    with ir.InsertionPoint(if_p4.then_block):
                        if_v4_m = scf.IfOp(_row_visible(tid_i32))
                        with ir.InsertionPoint(if_v4_m.then_block):
                            has_v_r = arith.cmpi(
                                arith.CmpIPredicate.ne,
                                arith.andi(arith.shrui(hvo_mask, tid_i32), c1_i32),
                                c0_i32,
                            )
                            if_dir = scf.IfOp(has_v_r, [f32, f32, f32], has_else=True)
                            with ir.InsertionPoint(if_dir.then_block):
                                s_dir_r = ir_r("s_dir")
                                d_base = arith.muli(tid, c4_idx)
                                inv_n = memref_d.load(s_dir_r, [arith.addi(d_base, c3_idx)])
                                if_inv = scf.IfOp(
                                    arith.cmpf(arith.CmpFPredicate.OGT, inv_n, c0_f32),
                                    [f32, f32, f32],
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_inv.then_block):
                                    x = memref_d.load(s_dir_r, [d_base])
                                    y = memref_d.load(s_dir_r, [arith.addi(d_base, c1_idx)])
                                    z = memref_d.load(s_dir_r, [arith.addi(d_base, c2_idx)])
                                    s_vo_r = ir_r("s_vo")
                                    vo_b = arith.muli(tid, c3_idx)
                                    vo0 = memref_d.load(s_vo_r, [vo_b])
                                    vo1 = memref_d.load(s_vo_r, [arith.addi(vo_b, c1_idx)])
                                    vo2 = memref_d.load(s_vo_r, [arith.addi(vo_b, c2_idx)])
                                    s_c_r = ir_r("s_c")
                                    sc_row = arith.muli(tid, arith.constant(idx_ty, c_stride))
                                    vc_sums: list[ir.Value] = [c0_f32]
                                    abands_dir = None
                                    if has_dyn_sh:
                                        adeg_d = memref_d.load(ir_r("n_act"), [c1_idx])
                                        adeg_dp1 = arith.addi(arith.maxsi(adeg_d, c0_i32), c1_i32)
                                        abands_dir = arith.minsi(
                                            arith.subi(arith.muli(adeg_dp1, adeg_dp1), c1_i32),
                                            arith.constant(i32, active_bands),
                                        )
                                    for kb in range(1, active_bands + 1):
                                        bk3 = (kb - 1) * 3
                                        off0 = (
                                            sc_row
                                            if bk3 == 0
                                            else arith.addi(sc_row, arith.constant(idx_ty, bk3))
                                        )
                                        off1 = arith.addi(sc_row, arith.constant(idx_ty, bk3 + 1))
                                        off2 = arith.addi(sc_row, arith.constant(idx_ty, bk3 + 2))
                                        if abands_dir is not None:
                                            if_kb = scf.IfOp(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.sle,
                                                    arith.constant(i32, kb),
                                                    abands_dir,
                                                ),
                                                [f32],
                                                has_else=True,
                                            )
                                            with ir.InsertionPoint(if_kb.then_block):
                                                scf.yield_(
                                                    [
                                                        math_d.fma(
                                                            vo2,
                                                            memref_d.load(s_c_r, [off2]),
                                                            math_d.fma(
                                                                vo1,
                                                                memref_d.load(s_c_r, [off1]),
                                                                arith.mulf(
                                                                    vo0,
                                                                    memref_d.load(s_c_r, [off0]),
                                                                ),
                                                            ),
                                                        )
                                                    ]
                                                )
                                            with ir.InsertionPoint(if_kb.else_block):
                                                scf.yield_([c0_f32])
                                            vc_k = if_kb.results[0]
                                        else:
                                            vc_k = math_d.fma(
                                                vo2,
                                                memref_d.load(s_c_r, [off2]),
                                                math_d.fma(
                                                    vo1,
                                                    memref_d.load(s_c_r, [off1]),
                                                    arith.mulf(vo0, memref_d.load(s_c_r, [off0])),
                                                ),
                                            )
                                        vc_sums.append(vc_k)
                                    vgx, vgy, vgz = _mlir_sh_deriv_accum(
                                        x, y, z, vc_sums, sh_degree
                                    )
                                    dot = math_d.fma(vgz, z, math_d.fma(vgy, y, arith.mulf(vgx, x)))
                                    gd0 = arith.mulf(math_d.fma(arith.negf(dot), x, vgx), inv_n)
                                    gd1 = arith.mulf(math_d.fma(arith.negf(dot), y, vgy), inv_n)
                                    gd2 = arith.mulf(math_d.fma(arith.negf(dot), z, vgz), inv_n)
                                    scf.yield_([gd0, gd1, gd2])
                                with ir.InsertionPoint(if_inv.else_block):
                                    scf.yield_([c0_f32, c0_f32, c0_f32])
                                scf.yield_(list(if_inv.results))
                            with ir.InsertionPoint(if_dir.else_block):
                                scf.yield_([c0_f32, c0_f32, c0_f32])
                            gds = list(if_dir.results)
                            lr_m = memref_d.load(lrs_r, [c0_idx])
                            row3_g = arith.addi(base_3, arith.muli(tid, c3_idx))
                            op0_r, om0_r, ov0_r = ir_r("op0"), ir_r("om0"), ir_r("ov0")
                            s_mp_r = ir_r("s_mpre")
                            e_base = arith.muli(tid, c3_idx)
                            f_m = 2 if has_means_extra else 1

                            def _mpre(f_i: int, e_idx: ir.Value) -> ir.Value:
                                off = (
                                    e_idx
                                    if f_i == 0
                                    else arith.addi(e_idx, arith.constant(idx_ty, f_i * mpre_n))
                                )
                                return memref_d.load(s_mp_r, [off])

                            for d_i in range(3):
                                idx_m = (
                                    row3_g
                                    if d_i == 0
                                    else arith.addi(row3_g, arith.constant(idx_ty, d_i))
                                )
                                e_idx = (
                                    e_base
                                    if d_i == 0
                                    else arith.addi(e_base, arith.constant(idx_ty, d_i))
                                )
                                # Same association order as before: (g0 + view-dir grad) + extra.
                                gv_m = arith.addf(_mpre(0, e_idx), gds[d_i])
                                if has_means_extra:
                                    gv_m = arith.addf(gv_m, _mpre(1, e_idx))
                                _mlir_adam_elem(
                                    op0_r,
                                    om0_r,
                                    ov0_r,
                                    idx_m,
                                    gv_m,
                                    lr_m,
                                    b1_c,
                                    omb1_c,
                                    b2_c,
                                    omb2_c,
                                    eps_c,
                                    skip_zero_state=True,
                                    mv_pre_val=_mpre(f_m, e_idx),
                                    vv_pre_val=_mpre(f_m + 1, e_idx),
                                    pv_pre_val=_mpre(f_m + 2, e_idx),
                                )
                            scf.yield_([])
                        scf.yield_([])
                scf.yield_([])

        _tail_mgpu(*active_refs)

    scratch_list: list[Any] = []
    if not use_words:
        scratch_list.append(plgpu.SMEM((rows_per_cta,), jnp.int32))
    if (not use_words) or need_shn_recon:
        scratch_list.append(plgpu.SMEM((4 if has_dense_reg else 3,), jnp.int32))
    if need_shn_recon:
        scratch_list.extend(
            (
                plgpu.SMEM((rows_per_cta * 3,), jnp.float32),
                plgpu.SMEM((rows_per_cta * bv_stride,), jnp.float32),
            )
        )
        if need_dir_grad:
            scratch_list.extend(
                (
                    plgpu.SMEM((rows_per_cta * 4,), jnp.float32),
                    plgpu.SMEM((rows_per_cta * c_stride,), jnp.float32),
                    plgpu.SMEM((mpre_fields * mpre_n,), jnp.float32),
                )
            )
        else:
            scratch_list.append(plgpu.SMEM((rows_per_cta * 3,), jnp.float32))
    if shn_any_row_v:
        scratch_list.append(plgpu.SMEM((rows_per_cta,), jnp.float32))

    out_specs_list = []
    aliases: dict[int, int] = {}
    out_idx = 0
    for k in range(5):
        n_el = int(params[k].size)
        out_specs_list.extend(jax.ShapeDtypeStruct((n_el,), jnp.float32) for _ in range(3))
        aliases[4 * k] = out_idx
        aliases[4 * k + 2] = out_idx + 1
        aliases[4 * k + 3] = out_idx + 2
        out_idx += 3
    if has_shN:
        n_el = int(params[5].size)
        if shn_rms_row:
            out_specs_list.extend(
                (
                    jax.ShapeDtypeStruct((n_el,), jnp.float32),
                    jax.ShapeDtypeStruct((n_rows,), jnp.float32),
                )
            )
            aliases[20] = out_idx
            aliases[23] = out_idx + 1
            out_idx += 2
        else:
            shn_m_dtype = jnp.bfloat16 if shn_m_bf16 else jnp.float32
            shn_v_dtype = jnp.bfloat16 if shn_bf16 else jnp.float32
            shn_v_size = n_rows if shn_row_v else n_el
            out_specs_list.extend(
                (
                    jax.ShapeDtypeStruct((n_el,), jnp.float32),
                    jax.ShapeDtypeStruct((n_el,), shn_m_dtype),
                    jax.ShapeDtypeStruct((shn_v_size,), shn_v_dtype),
                )
            )
            aliases[20] = out_idx
            aliases[22] = out_idx + 1
            aliases[23] = out_idx + 2
            out_idx += 3
    if fuse_stats:
        out_specs_list.append(jax.ShapeDtypeStruct((n_rows,), jnp.float32))
        aliases[29] = out_idx
        out_idx += 1
        out_specs_list.append(jax.ShapeDtypeStruct((n_rows,), jnp.float32))
        aliases[30] = out_idx
        out_idx += 1
        if need_radii_stat:
            out_specs_list.append(jax.ShapeDtypeStruct((n_rows,), jnp.float32))
            aliases[31] = out_idx
            out_idx += 1

    dummy1 = jnp.zeros((1,), dtype=jnp.float32)
    flat_args: list[Array] = []
    for k, (p, g, m, v) in enumerate(zip(params, grads, exp_avgs, exp_avg_sqs, strict=True)):
        if k == 5 and not has_shN:
            flat_args.extend((dummy1, dummy1, dummy1, dummy1))
        else:
            g_arg = (
                dummy1
                if (k == 5 and fuse_shN) or (projection_updated and k in (1, 2))
                else (g if g.dtype == jnp.float32 else g.astype(jnp.float32)).reshape(-1)
            )
            m_tgt = jnp.bfloat16 if (k == 5 and shn_m_bf16) else jnp.float32
            v_tgt = jnp.bfloat16 if (k == 5 and shn_bf16) else jnp.float32
            m_arg = (
                dummy1
                if (k == 5 and shn_rms_row)
                else (m if m.dtype == m_tgt else m.astype(m_tgt)).reshape(-1)
            )
            flat_args.extend(
                (
                    (p if p.dtype == jnp.float32 else p.astype(jnp.float32)).reshape(-1),
                    g_arg,
                    m_arg,
                    (v if v.dtype == v_tgt else v.astype(v_tgt)).reshape(-1),
                )
            )
    flat_args.append(scales_act.astype(jnp.float32).reshape(-1) if load_scales else dummy1)
    flat_args.append(opacities_act.astype(jnp.float32).reshape(-1) if load_opacities else dummy1)
    if use_words:
        assert vis_words is not None
        flat_args.append(vis_words.astype(jnp.int32).reshape(-1))
    else:
        flat_args.append(
            (radii if radii.dtype == jnp.int32 else radii.astype(jnp.int32)).reshape(-1)
        )
    flat_args.append(o_cam_plus.astype(jnp.float32).reshape(3))
    flat_args.append(
        (raw_2d if raw_2d.dtype == jnp.float32 else raw_2d.astype(jnp.float32)).reshape(-1)
        if fuse_stats
        else dummy1
    )
    flat_args.append(
        (grad2d if grad2d.dtype == jnp.float32 else grad2d.astype(jnp.float32)).reshape(-1)
        if fuse_stats
        else dummy1
    )
    flat_args.append(
        (count if count.dtype == jnp.float32 else count.astype(jnp.float32)).reshape(-1)
        if fuse_stats
        else dummy1
    )
    flat_args.append(
        (radii_stat if radii_stat.dtype == jnp.float32 else radii_stat.astype(jnp.float32)).reshape(
            -1
        )
        if (fuse_stats and need_radii_stat)
        else dummy1
    )
    meta_items = [jnp.asarray(n_active, dtype=jnp.int32).reshape(())]
    if has_dyn_sh:
        assert active_sh_degree is not None
        meta_items.append(jnp.asarray(active_sh_degree, dtype=jnp.int32).reshape(()))
    if shn_bf16:
        meta_items.append(
            jnp.asarray(sr_seed, dtype=jnp.int32).reshape(())
            if sr_seed is not None
            else jnp.asarray(0, dtype=jnp.int32)
        )
    if has_shn_v_thr:
        assert shn_v_thr is not None
        meta_items.append(
            jax.lax.bitcast_convert_type(
                jnp.asarray(shn_v_thr, dtype=jnp.float32).reshape(()), jnp.int32
            )
        )
    flat_args.append(jnp.stack(meta_items))
    flat_args.append(jnp.asarray(lrs, dtype=jnp.float32).reshape(6))
    flat_args.append(
        (
            g_means_extra
            if g_means_extra.dtype == jnp.float32
            else g_means_extra.astype(jnp.float32)
        ).reshape(-1)
        if g_means_extra is not None
        else dummy1
    )
    flat_args.append(
        (sh_colors if sh_colors.dtype == jnp.float32 else sh_colors.astype(jnp.float32)).reshape(-1)
        if sh_colors is not None
        else dummy1
    )

    outs = mgpu_call(
        kernel,
        out_shape=tuple(out_specs_list),
        grid=(cdiv(n_rows, rows_per_cta),),
        input_output_aliases=aliases,
        scratch_types=tuple(scratch_list),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(*flat_args)

    p_outs, m_outs, v_outs = [], [], []
    out_idx = 0
    for k in range(6):
        if k == 5 and not has_shN:
            p_outs.append(params[5])
            m_outs.append(exp_avgs[5])
            v_outs.append(exp_avg_sqs[5])
        elif k == 5 and shn_rms_row:
            p_outs.append(outs[out_idx].reshape(shapes[5]))
            m_outs.append(exp_avgs[5])
            v_outs.append(outs[out_idx + 1].reshape(exp_avg_sqs[5].shape))
            out_idx += 2
        else:
            p_outs.append(outs[out_idx].reshape(shapes[k]))
            m_outs.append(outs[out_idx + 1].reshape(shapes[k]))
            v_outs.append(outs[out_idx + 2].reshape(exp_avg_sqs[k].shape))
            out_idx += 3
    if fuse_stats:
        new_grad2d = outs[out_idx]
        new_count = outs[out_idx + 1]
        new_rstat = outs[out_idx + 2] if need_radii_stat else radii_stat
    else:
        new_grad2d = grad2d
        new_count = count
        new_rstat = radii_stat
    return (
        tuple(p_outs),  # type: ignore[return-value]
        tuple(m_outs),  # type: ignore[return-value]
        tuple(v_outs),  # type: ignore[return-value]
        new_grad2d,
        new_count,
        new_rstat,
    )
