# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL trainer-tail SelectiveAdam and MCMC noise-injection kernels."""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from cutlass.memory import SmemAllocator
from jax import Array

from .._constants import SH_C0
from ._adam_common import (
    _INV_SH_C0,
    _SHN_CS_MAX_ROWS_BLACKWELL,
    _adam_update_elem,
    _adam_update_elem_pmv,
    _adam_update_elem_pv,
    _compute_sh_bases_from_unit_dir,
    _finish_shn_wave,
    _is_blackwell,
    _load_f32_opt_cs,
    _sh_dir_grad_from_vb,
)
from ._common import (
    _fns_b32,
    _ld_global_v4_f32,
    _sigmoid,
)


@cute.kernel
def _selective_adam_trainer_tail_kernel(
    p_means: cute.Tensor,
    g_means: cute.Tensor,
    m_means: cute.Tensor,
    v_means: cute.Tensor,
    p_scales: cute.Tensor,
    g_scales: cute.Tensor,
    m_scales: cute.Tensor,
    v_scales: cute.Tensor,
    p_quats: cute.Tensor,
    g_quats: cute.Tensor,
    m_quats: cute.Tensor,
    v_quats: cute.Tensor,
    p_opa: cute.Tensor,
    g_opa: cute.Tensor,
    m_opa: cute.Tensor,
    v_opa: cute.Tensor,
    p_sh0: cute.Tensor,
    g_sh0: cute.Tensor,
    m_sh0: cute.Tensor,
    v_sh0: cute.Tensor,
    p_shN: cute.Tensor,
    g_shN: cute.Tensor,
    m_shN: cute.Tensor,
    v_shN: cute.Tensor,
    scales_act: cute.Tensor,
    opa_act: cute.Tensor,
    radii: cute.Tensor,
    o_cam_plus: cute.Tensor,
    raw_2d: cute.Tensor,
    grad2d: cute.Tensor,
    count: cute.Tensor,
    radii_stat: cute.Tensor,
    n_active: cute.Tensor,
    lrs: cute.Tensor,
    g_means_extra: cute.Tensor,
    sh_colors: cute.Tensor,
    n_rows: int,
    d_shN: cutlass.Constexpr,
    sh_degree: cutlass.Constexpr,
    active_bands: cutlass.Constexpr,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
    scale_x: float,
    scale_y: float,
    inv_max_wh: float,
    scale_reg: float,
    opacity_reg: float,
    apply_exp_sigmoid: cutlass.Constexpr,
    load_scales_act: cutlass.Constexpr,
    load_opa_act: cutlass.Constexpr,
    fuse_shN: cutlass.Constexpr,
    fuse_stats: cutlass.Constexpr,
    need_radii_stat: cutlass.Constexpr,
    is_bucketed: cutlass.Constexpr,
    has_means_extra: cutlass.Constexpr,
    fuse_sh_bwd: cutlass.Constexpr,
    load_sh_colors: cutlass.Constexpr,
    dense_scales: cutlass.Constexpr,
    dense_opacities: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
    has_scale_reg: cutlass.Constexpr,
    has_opacity_reg: cutlass.Constexpr,
    projection_updated: cutlass.Constexpr,
    use_shn_cs: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tid & 31
    g_base = bidx * 32

    active_elems: cutlass.Constexpr = active_bands * 3
    need_shn_recon: cutlass.Constexpr = fuse_shN and (d_shN > 0) and (active_bands > 0)
    # With fuse_sh_bwd, g_sh0 holds dL/dcolor and the whole SH backward happens here: the clamp
    # mask and the sh0 gradient, the shN gradient, and the gradient that reaches the means through
    # the view direction. The last one needs every coefficient of a row, which the shN pass loads
    # anyway, so the means are updated after it.
    need_dir_grad: cutlass.Constexpr = fuse_sh_bwd and need_shn_recon
    bv_stride: cutlass.Constexpr = active_bands | 1
    sm_stride: cutlass.Constexpr = active_elems | 1
    mpre_fields: cutlass.Constexpr = 5 if has_means_extra else 4
    f_mpre_m: cutlass.Constexpr = 2 if has_means_extra else 1

    smem = SmemAllocator()
    s_hvo_mask = smem.allocate_tensor(cutlass.Int32, cute.make_layout(1 if need_shn_recon else 1))
    s_means = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(96 if (need_shn_recon and not need_dir_grad) else 1)
    )
    s_vo = smem.allocate_tensor(cutlass.Float32, cute.make_layout(96 if need_shn_recon else 1))
    s_bv = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(32 * bv_stride if need_shn_recon else 1)
    )
    s_dir = smem.allocate_tensor(cutlass.Float32, cute.make_layout(128 if need_dir_grad else 1))
    s_c = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(32 * sm_stride if need_dir_grad else 1)
    )
    s_mpre = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(mpre_fields * 96 if need_dir_grad else 1)
    )

    # 1. Barrier-free per-warp visibility mask (1 int32 word or 2 cache lines of radii)
    g_l = g_base + lane
    in_act_l = g_l < n_rows
    if cutlass.const_expr(is_bucketed):
        in_act_l = in_act_l and (g_l < n_active[0])
    rx_l = cutlass.Int32(0)
    ry_l = cutlass.Int32(0)
    vis_l = False
    if in_act_l:
        if cutlass.const_expr(has_vis_words):
            w_vis = cutlass.Uint32(radii[bidx])
            vis_l = ((w_vis >> cutlass.Uint32(lane)) & cutlass.Uint32(1)) != cutlass.Uint32(0)
        else:
            rx_l = radii[g_l * 2]
            ry_l = radii[g_l * 2 + 1]
            vis_l = (rx_l > 0) and (ry_l > 0)
    vis_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(vis_l))
    eff_dense_scales: cutlass.Constexpr = (dense_scales or has_scale_reg) and (
        not projection_updated
    )
    eff_dense_opa: cutlass.Constexpr = dense_opacities or has_opacity_reg
    act_mask = (
        cutlass.Uint32(cute.arch.vote_ballot_sync(in_act_l))
        if cutlass.const_expr(eff_dense_scales or eff_dense_opa)
        else vis_mask
    )

    if vis_mask != cutlass.Uint32(0):
        n_act = cutlass.Int32(cute.arch.popc(vis_mask))

        # 2. Pass 1 (only when not projection_updated): quats (128) + scales (96) + opa (32).
        # No barrier is needed between Pass 1 and Pass 2.
        if cutlass.const_expr(not projection_updated):
            if tid < 128:
                r = tid >> 2
                if (vis_mask & (cutlass.Uint32(1) << cutlass.Uint32(r))) != cutlass.Uint32(0):
                    idx = g_base * 4 + tid
                    _adam_update_elem(
                        p_quats,
                        m_quats,
                        v_quats,
                        idx,
                        g_quats[idx],
                        lrs[2],
                        b1,
                        b2,
                        one_m_b1,
                        one_m_b2,
                        eps,
                    )
            elif tid < 224:
                t = tid - 128
                r = t // 3
                s_mask = act_mask if cutlass.const_expr(eff_dense_scales) else vis_mask
                if (s_mask & (cutlass.Uint32(1) << cutlass.Uint32(r))) != cutlass.Uint32(0):
                    idx = g_base * 3 + t
                    gv = g_scales[idx]
                    if cutlass.const_expr(has_scale_reg):
                        n_eff_s = (
                            cute.Float32(n_active[0])
                            if cutlass.const_expr(is_bucketed)
                            else cute.Float32(n_rows)
                        )
                        gv = gv + cute.Float32(scale_reg) * cute.arch.rcp_approx(
                            cute.max(cute.Float32(3.0) * n_eff_s, cute.Float32(1.0))
                        )
                    pv_s = p_scales[idx]
                    if cutlass.const_expr(apply_exp_sigmoid):
                        sa = (
                            scales_act[idx]
                            if cutlass.const_expr(load_scales_act)
                            else cute.exp(pv_s)
                        )
                        gv = gv * sa
                    _adam_update_elem_pv(
                        p_scales,
                        m_scales,
                        v_scales,
                        idx,
                        pv_s,
                        gv,
                        lrs[1],
                        b1,
                        b2,
                        one_m_b1,
                        one_m_b2,
                        eps,
                    )
            else:
                if in_act_l if cutlass.const_expr(eff_dense_opa) else vis_l:
                    gv = g_opa[g_l]
                    if cutlass.const_expr(has_opacity_reg):
                        n_eff_o = (
                            cute.Float32(n_active[0])
                            if cutlass.const_expr(is_bucketed)
                            else cute.Float32(n_rows)
                        )
                        gv = gv + cute.Float32(opacity_reg) * cute.arch.rcp_approx(
                            cute.max(n_eff_o, cute.Float32(1.0))
                        )
                    pv_o = p_opa[g_l]
                    if cutlass.const_expr(apply_exp_sigmoid):
                        oa = opa_act[g_l] if cutlass.const_expr(load_opa_act) else _sigmoid(pv_o)
                        gv = gv * oa * (cute.Float32(1.0) - oa)
                    _adam_update_elem_pv(
                        p_opa, m_opa, v_opa, g_l, pv_o, gv, lrs[3], b1, b2, one_m_b1, one_m_b2, eps
                    )

        # 3. Pass 2 (all 8 warps busy in parallel, zero prior barrier):
        #   - tid 0..95:   sh0 Adam (+ clamp & store s_vo)
        #   - tid 96..127: opa Adam (if projection_updated) + DefaultStrategy stats
        #   - tid 128..159 (need_dir_grad): Warp 4 computes s_bv, s_dir & hvo_mask
        #   - tid 160..255 (need_dir_grad): Warps 5..7 stage means state into s_mpre
        #   - tid 128..223 (not need_dir_grad): means Adam (+ store s_means if need_shn_recon)
        if tid < 96:
            r = tid // 3
            if (vis_mask & (cutlass.Uint32(1) << cutlass.Uint32(r))) != cutlass.Uint32(0):
                idx = g_base * 3 + tid
                gv = g_sh0[idx]
                if cutlass.const_expr(fuse_sh_bwd):
                    if cutlass.const_expr(load_sh_colors):
                        if sh_colors[idx] <= cute.Float32(0.0):
                            gv = cute.Float32(0.0)
                    if cutlass.const_expr(need_shn_recon):
                        s_vo[tid] = gv
                    gv = gv * cute.Float32(SH_C0)
                elif cutlass.const_expr(need_shn_recon):
                    s_vo[tid] = gv * cute.Float32(_INV_SH_C0)
                _adam_update_elem(
                    p_sh0, m_sh0, v_sh0, idx, gv, lrs[4], b1, b2, one_m_b1, one_m_b2, eps
                )
        elif tid < 128:
            if cutlass.const_expr(projection_updated):
                if in_act_l if cutlass.const_expr(eff_dense_opa) else vis_l:
                    gv = g_opa[g_l]
                    if cutlass.const_expr(has_opacity_reg):
                        n_eff_o = (
                            cute.Float32(n_active[0])
                            if cutlass.const_expr(is_bucketed)
                            else cute.Float32(n_rows)
                        )
                        gv = gv + cute.Float32(opacity_reg) * cute.arch.rcp_approx(
                            cute.max(n_eff_o, cute.Float32(1.0))
                        )
                    pv_o = p_opa[g_l]
                    if cutlass.const_expr(apply_exp_sigmoid):
                        oa = opa_act[g_l] if cutlass.const_expr(load_opa_act) else _sigmoid(pv_o)
                        gv = gv * oa * (cute.Float32(1.0) - oa)
                    _adam_update_elem_pv(
                        p_opa, m_opa, v_opa, g_l, pv_o, gv, lrs[3], b1, b2, one_m_b1, one_m_b2, eps
                    )
            if cutlass.const_expr(fuse_stats):
                if vis_l:
                    gx = raw_2d[g_l * 2] * scale_x
                    gy = raw_2d[g_l * 2 + 1] * scale_y
                    grad2d[g_l] = grad2d[g_l] + cute.sqrt(gx * gx + gy * gy)
                    count[g_l] = count[g_l] + cute.Float32(1.0)
                    if cutlass.const_expr(need_radii_stat):
                        rmax = cute.Float32(cute.max(rx_l, ry_l)) * inv_max_wh
                        radii_stat[g_l] = cute.max(radii_stat[g_l], rmax)
        elif cutlass.const_expr(need_dir_grad):
            if tid < 160:
                has_vo_r = False
                row3_g = g_l * 3
                if vis_l:
                    vo0 = g_sh0[row3_g]
                    vo1 = g_sh0[row3_g + 1]
                    vo2 = g_sh0[row3_g + 2]
                    if cutlass.const_expr(load_sh_colors):
                        if sh_colors[row3_g] <= cute.Float32(0.0):
                            vo0 = cute.Float32(0.0)
                        if sh_colors[row3_g + 1] <= cute.Float32(0.0):
                            vo1 = cute.Float32(0.0)
                        if sh_colors[row3_g + 2] <= cute.Float32(0.0):
                            vo2 = cute.Float32(0.0)
                    has_vo_r = (
                        vo0 != cute.Float32(0.0)
                        or vo1 != cute.Float32(0.0)
                        or vo2 != cute.Float32(0.0)
                    )
                hvo_m = cutlass.Uint32(cute.arch.vote_ballot_sync(has_vo_r))
                if lane == 0:
                    s_hvo_mask[0] = cutlass.Int32(hvo_m)
                if has_vo_r:
                    dx = p_means[row3_g] + o_cam_plus[0]
                    dy = p_means[row3_g + 1] + o_cam_plus[1]
                    dz = p_means[row3_g + 2] + o_cam_plus[2]
                    n2 = dx * dx + dy * dy + dz * dz
                    inv_n = cute.rsqrt(n2) if n2 > cute.Float32(1e-24) else cute.Float32(0.0)
                    ux = dx * inv_n
                    uy = dy * inv_n
                    uz = dz * inv_n
                    db = lane * 4
                    s_dir[db] = ux
                    s_dir[db + 1] = uy
                    s_dir[db + 2] = uz
                    s_dir[db + 3] = inv_n
                    num_bases: cutlass.Constexpr = (sh_degree + 1) * (sh_degree + 1)
                    bv = cute.make_rmem_tensor(num_bases, cutlass.Float32)
                    _compute_sh_bases_from_unit_dir(ux, uy, uz, bv, sh_degree)
                    bv_sm_base = lane * bv_stride
                    for k_b in cutlass.range_constexpr(1, active_bands + 1):
                        s_bv[bv_sm_base + (k_b - 1)] = bv[k_b]
            else:
                t = tid - 160
                r = t // 3
                if (vis_mask & (cutlass.Uint32(1) << cutlass.Uint32(r))) != cutlass.Uint32(0):
                    idx = g_base * 3 + t
                    s_mpre[t] = g_means[idx]
                    if cutlass.const_expr(has_means_extra):
                        s_mpre[96 + t] = g_means_extra[idx]
                    s_mpre[f_mpre_m * 96 + t] = m_means[idx]
                    s_mpre[(f_mpre_m + 1) * 96 + t] = v_means[idx]
                    s_mpre[(f_mpre_m + 2) * 96 + t] = p_means[idx]
        else:
            if tid < 224:
                t = tid - 128
                r = t // 3
                if (vis_mask & (cutlass.Uint32(1) << cutlass.Uint32(r))) != cutlass.Uint32(0):
                    idx = g_base * 3 + t
                    pv = p_means[idx]
                    if cutlass.const_expr(need_shn_recon):
                        s_means[t] = pv
                    gv = g_means[idx]
                    if cutlass.const_expr(has_means_extra):
                        gv = gv + g_means_extra[idx]
                    mv = b1 * m_means[idx] + one_m_b1 * gv
                    vv = b2 * v_means[idx] + one_m_b2 * gv * gv
                    p_means[idx] = pv - lrs[0] * mv * cute.arch.rcp_approx(cute.sqrt(vv) + eps)
                    m_means[idx] = mv
                    v_means[idx] = vv

        # 4. Pass 3: Compacted 256-thread shN update (3-wave pipelined on full 32x45 slabs)
        hvo_mask = cutlass.Uint32(0)
        if cutlass.const_expr(d_shN > 0):
            if cutlass.const_expr(need_shn_recon):
                cute.arch.sync_threads()
                if cutlass.const_expr(not need_dir_grad):
                    if tid < 32:
                        has_vo_r = False
                        if vis_l:
                            vo0 = s_vo[lane * 3]
                            vo1 = s_vo[lane * 3 + 1]
                            vo2 = s_vo[lane * 3 + 2]
                            has_vo_r = (
                                vo0 != cute.Float32(0.0)
                                or vo1 != cute.Float32(0.0)
                                or vo2 != cute.Float32(0.0)
                            )
                        hvo_m = cutlass.Uint32(cute.arch.vote_ballot_sync(has_vo_r))
                        if lane == 0:
                            s_hvo_mask[0] = cutlass.Int32(hvo_m)
                        if has_vo_r:
                            dx = s_means[lane * 3] + o_cam_plus[0]
                            dy = s_means[lane * 3 + 1] + o_cam_plus[1]
                            dz = s_means[lane * 3 + 2] + o_cam_plus[2]
                            n2 = dx * dx + dy * dy + dz * dz
                            inv_n = (
                                cute.rsqrt(n2) if n2 > cute.Float32(1e-24) else cute.Float32(0.0)
                            )
                            ux = dx * inv_n
                            uy = dy * inv_n
                            uz = dz * inv_n
                            num_bases: cutlass.Constexpr = (sh_degree + 1) * (sh_degree + 1)
                            bv = cute.make_rmem_tensor(num_bases, cutlass.Float32)
                            _compute_sh_bases_from_unit_dir(ux, uy, uz, bv, sh_degree)
                            bv_sm_base = lane * bv_stride
                            for k_b in cutlass.range_constexpr(1, active_bands + 1):
                                s_bv[bv_sm_base + (k_b - 1)] = bv[k_b]
                    cute.arch.sync_threads()
                hvo_mask = cutlass.Uint32(s_hvo_mask[0])

            lr_shn = lrs[5]
            base_off = g_base * d_shN
            if cutlass.const_expr(need_shn_recon and d_shN == 45 and active_elems == 45):
                if n_act == 32:
                    # Full contiguous 32x45 = 1440-float slab: 2 batches of 3 waves in flight.
                    k0 = tid
                    k1 = tid + 256
                    k2 = tid + 512
                    g0 = base_off + k0
                    g1 = base_off + k1
                    g2 = base_off + k2
                    pv0 = _load_f32_opt_cs(p_shN, g0, use_shn_cs)
                    mv0 = _load_f32_opt_cs(m_shN, g0, use_shn_cs)
                    vv0 = _load_f32_opt_cs(v_shN, g0, use_shn_cs)
                    pv1 = _load_f32_opt_cs(p_shN, g1, use_shn_cs)
                    mv1 = _load_f32_opt_cs(m_shN, g1, use_shn_cs)
                    vv1 = _load_f32_opt_cs(v_shN, g1, use_shn_cs)
                    pv2 = _load_f32_opt_cs(p_shN, g2, use_shn_cs)
                    mv2 = _load_f32_opt_cs(m_shN, g2, use_shn_cs)
                    vv2 = _load_f32_opt_cs(v_shN, g2, use_shn_cs)
                    _finish_shn_wave(
                        p_shN,
                        m_shN,
                        v_shN,
                        s_bv,
                        s_vo,
                        s_c,
                        k0,
                        g0,
                        pv0,
                        mv0,
                        vv0,
                        hvo_mask,
                        lr_shn,
                        b1,
                        b2,
                        one_m_b1,
                        one_m_b2,
                        eps,
                        bv_stride,
                        sm_stride,
                        need_dir_grad,
                        use_shn_cs,
                    )
                    _finish_shn_wave(
                        p_shN,
                        m_shN,
                        v_shN,
                        s_bv,
                        s_vo,
                        s_c,
                        k1,
                        g1,
                        pv1,
                        mv1,
                        vv1,
                        hvo_mask,
                        lr_shn,
                        b1,
                        b2,
                        one_m_b1,
                        one_m_b2,
                        eps,
                        bv_stride,
                        sm_stride,
                        need_dir_grad,
                        use_shn_cs,
                    )
                    _finish_shn_wave(
                        p_shN,
                        m_shN,
                        v_shN,
                        s_bv,
                        s_vo,
                        s_c,
                        k2,
                        g2,
                        pv2,
                        mv2,
                        vv2,
                        hvo_mask,
                        lr_shn,
                        b1,
                        b2,
                        one_m_b1,
                        one_m_b2,
                        eps,
                        bv_stride,
                        sm_stride,
                        need_dir_grad,
                        use_shn_cs,
                    )

                    k3 = tid + 768
                    k4 = tid + 1024
                    k5 = tid + 1280
                    g3 = base_off + k3
                    g4 = base_off + k4
                    g5 = base_off + k5
                    pv3 = _load_f32_opt_cs(p_shN, g3, use_shn_cs)
                    mv3 = _load_f32_opt_cs(m_shN, g3, use_shn_cs)
                    vv3 = _load_f32_opt_cs(v_shN, g3, use_shn_cs)
                    pv4 = _load_f32_opt_cs(p_shN, g4, use_shn_cs)
                    mv4 = _load_f32_opt_cs(m_shN, g4, use_shn_cs)
                    vv4 = _load_f32_opt_cs(v_shN, g4, use_shn_cs)
                    pv5 = cute.Float32(0.0)
                    mv5 = cute.Float32(0.0)
                    vv5 = cute.Float32(0.0)
                    if tid < 160:
                        pv5 = _load_f32_opt_cs(p_shN, g5, use_shn_cs)
                        mv5 = _load_f32_opt_cs(m_shN, g5, use_shn_cs)
                        vv5 = _load_f32_opt_cs(v_shN, g5, use_shn_cs)
                    _finish_shn_wave(
                        p_shN,
                        m_shN,
                        v_shN,
                        s_bv,
                        s_vo,
                        s_c,
                        k3,
                        g3,
                        pv3,
                        mv3,
                        vv3,
                        hvo_mask,
                        lr_shn,
                        b1,
                        b2,
                        one_m_b1,
                        one_m_b2,
                        eps,
                        bv_stride,
                        sm_stride,
                        need_dir_grad,
                        use_shn_cs,
                    )
                    _finish_shn_wave(
                        p_shN,
                        m_shN,
                        v_shN,
                        s_bv,
                        s_vo,
                        s_c,
                        k4,
                        g4,
                        pv4,
                        mv4,
                        vv4,
                        hvo_mask,
                        lr_shn,
                        b1,
                        b2,
                        one_m_b1,
                        one_m_b2,
                        eps,
                        bv_stride,
                        sm_stride,
                        need_dir_grad,
                        use_shn_cs,
                    )
                    if tid < 160:
                        _finish_shn_wave(
                            p_shN,
                            m_shN,
                            v_shN,
                            s_bv,
                            s_vo,
                            s_c,
                            k5,
                            g5,
                            pv5,
                            mv5,
                            vv5,
                            hvo_mask,
                            lr_shn,
                            b1,
                            b2,
                            one_m_b1,
                            one_m_b2,
                            eps,
                            bv_stride,
                            sm_stride,
                            need_dir_grad,
                            use_shn_cs,
                        )
                else:
                    act_elems_cta = n_act * 45
                    k = tid
                    while k < act_elems_cta:
                        ai = k // 45
                        col = k - ai * 45
                        r = _fns_b32(vis_mask, cutlass.Uint32(0), ai + 1)
                        idx = base_off + r * 45 + col
                        pv_c = _load_f32_opt_cs(p_shN, idx, use_shn_cs)
                        mv_c = _load_f32_opt_cs(m_shN, idx, use_shn_cs)
                        vv_c = _load_f32_opt_cs(v_shN, idx, use_shn_cs)
                        gv = cute.Float32(0.0)
                        if (hvo_mask & (cutlass.Uint32(1) << cutlass.Uint32(r))) != cutlass.Uint32(
                            0
                        ):
                            if cutlass.const_expr(need_dir_grad):
                                s_c[r * sm_stride + col] = pv_c
                            band = col // 3
                            ch = col - band * 3
                            gv = s_bv[r * bv_stride + band] * s_vo[r * 3 + ch]
                        _adam_update_elem_pmv(
                            p_shN,
                            m_shN,
                            v_shN,
                            idx,
                            pv_c,
                            mv_c,
                            vv_c,
                            gv,
                            lr_shn,
                            b1,
                            b2,
                            one_m_b1,
                            one_m_b2,
                            eps,
                            use_shn_cs,
                        )
                        k += 256
            else:
                act_elems_cta = n_act * d_shN
                k = tid
                while k < act_elems_cta:
                    ai = k // d_shN
                    col = k - ai * d_shN
                    r = _fns_b32(vis_mask, cutlass.Uint32(0), ai + 1)
                    idx = base_off + r * d_shN + col
                    pv_c = _load_f32_opt_cs(p_shN, idx, use_shn_cs)
                    mv_c = _load_f32_opt_cs(m_shN, idx, use_shn_cs)
                    vv_c = _load_f32_opt_cs(v_shN, idx, use_shn_cs)
                    gv = cute.Float32(0.0)
                    if cutlass.const_expr(need_shn_recon):
                        if (hvo_mask & (cutlass.Uint32(1) << cutlass.Uint32(r))) != cutlass.Uint32(
                            0
                        ) and col < active_elems:
                            if cutlass.const_expr(need_dir_grad):
                                s_c[r * sm_stride + col] = pv_c
                            band = col // 3
                            ch = col - band * 3
                            gv = s_bv[r * bv_stride + band] * s_vo[r * 3 + ch]
                    elif cutlass.const_expr(not fuse_shN):
                        gv = _load_f32_opt_cs(g_shN, idx, use_shn_cs)
                    _adam_update_elem_pmv(
                        p_shN,
                        m_shN,
                        v_shN,
                        idx,
                        pv_c,
                        mv_c,
                        vv_c,
                        gv,
                        lr_shn,
                        b1,
                        b2,
                        one_m_b1,
                        one_m_b2,
                        eps,
                        use_shn_cs,
                    )
                    k += 256

        # 5. Pass 4 (need_dir_grad only): Warp 0 computes view-dir grad & updates means from s_mpre!
        # Warps 1..7 exit immediately after the single sync (no trailing barrier).
        if cutlass.const_expr(need_dir_grad):
            if hvo_mask != cutlass.Uint32(0):
                cute.arch.sync_threads()
            if tid < 32:
                if vis_l:
                    gm_x = cute.Float32(0.0)
                    gm_y = cute.Float32(0.0)
                    gm_z = cute.Float32(0.0)
                    if (hvo_mask & (cutlass.Uint32(1) << cutlass.Uint32(tid))) != cutlass.Uint32(0):
                        db = tid * 4
                        inv_n = s_dir[db + 3]
                        if inv_n > cute.Float32(0.0):
                            x = s_dir[db]
                            y = s_dir[db + 1]
                            z = s_dir[db + 2]
                            n_bases: cutlass.Constexpr = active_bands + 1
                            vb = cute.make_rmem_tensor(n_bases, cutlass.Float32)
                            sc_b = tid * sm_stride
                            vo0 = s_vo[tid * 3]
                            vo1 = s_vo[tid * 3 + 1]
                            vo2 = s_vo[tid * 3 + 2]
                            for kb in cutlass.range_constexpr(1, n_bases):
                                c_off = sc_b + (kb - 1) * 3
                                vb[kb] = (
                                    vo0 * s_c[c_off] + vo1 * s_c[c_off + 1] + vo2 * s_c[c_off + 2]
                                )
                            g_dir = cute.make_rmem_tensor(3, cutlass.Float32)
                            _sh_dir_grad_from_vb(x, y, z, vb, g_dir, sh_degree)
                            dot_gd = g_dir[0] * x + g_dir[1] * y + g_dir[2] * z
                            gm_x = (g_dir[0] - dot_gd * x) * inv_n
                            gm_y = (g_dir[1] - dot_gd * y) * inv_n
                            gm_z = (g_dir[2] - dot_gd * z) * inv_n
                    lr_m = lrs[0]
                    e_base = tid * 3
                    row3_g = g_base * 3 + e_base
                    gm_vals = (gm_x, gm_y, gm_z)
                    for d_i in cutlass.range_constexpr(3):
                        e_i = e_base + d_i
                        gv_m = s_mpre[e_i] + gm_vals[d_i]
                        if cutlass.const_expr(has_means_extra):
                            gv_m = gv_m + s_mpre[96 + e_i]
                        _adam_update_elem_pmv(
                            p_means,
                            m_means,
                            v_means,
                            row3_g + d_i,
                            s_mpre[(f_mpre_m + 2) * 96 + e_i],
                            s_mpre[f_mpre_m * 96 + e_i],
                            s_mpre[(f_mpre_m + 1) * 96 + e_i],
                            gv_m,
                            lr_m,
                            b1,
                            b2,
                            one_m_b1,
                            one_m_b2,
                            eps,
                            False,
                        )
    elif cutlass.const_expr(eff_dense_scales or eff_dense_opa):
        if act_mask != cutlass.Uint32(0):
            if tid < 96:
                if cutlass.const_expr(eff_dense_scales):
                    r = tid // 3
                    if (act_mask & (cutlass.Uint32(1) << cutlass.Uint32(r))) != cutlass.Uint32(0):
                        idx = g_base * 3 + tid
                        gv = g_scales[idx]
                        if cutlass.const_expr(has_scale_reg):
                            n_eff_s = (
                                cute.Float32(n_active[0])
                                if cutlass.const_expr(is_bucketed)
                                else cute.Float32(n_rows)
                            )
                            gv = gv + cute.Float32(scale_reg) * cute.arch.rcp_approx(
                                cute.max(cute.Float32(3.0) * n_eff_s, cute.Float32(1.0))
                            )
                        pv_s = p_scales[idx]
                        if cutlass.const_expr(apply_exp_sigmoid):
                            sa = (
                                scales_act[idx]
                                if cutlass.const_expr(load_scales_act)
                                else cute.exp(pv_s)
                            )
                            gv = gv * sa
                        _adam_update_elem_pv(
                            p_scales,
                            m_scales,
                            v_scales,
                            idx,
                            pv_s,
                            gv,
                            lrs[1],
                            b1,
                            b2,
                            one_m_b1,
                            one_m_b2,
                            eps,
                        )
            elif tid < 128:
                if cutlass.const_expr(eff_dense_opa):
                    if in_act_l:
                        gv = g_opa[g_l]
                        if cutlass.const_expr(has_opacity_reg):
                            n_eff_o = (
                                cute.Float32(n_active[0])
                                if cutlass.const_expr(is_bucketed)
                                else cute.Float32(n_rows)
                            )
                            gv = gv + cute.Float32(opacity_reg) * cute.arch.rcp_approx(
                                cute.max(n_eff_o, cute.Float32(1.0))
                            )
                        pv_o = p_opa[g_l]
                        if cutlass.const_expr(apply_exp_sigmoid):
                            oa = (
                                opa_act[g_l] if cutlass.const_expr(load_opa_act) else _sigmoid(pv_o)
                            )
                            gv = gv * oa * (cute.Float32(1.0) - oa)
                        _adam_update_elem_pv(
                            p_opa,
                            m_opa,
                            v_opa,
                            g_l,
                            pv_o,
                            gv,
                            lrs[3],
                            b1,
                            b2,
                            one_m_b1,
                            one_m_b2,
                            eps,
                        )


@cute.jit
def launch_selective_adam_trainer_tail(
    stream: cuda.CUstream,
    p_means: cute.Tensor,
    g_means: cute.Tensor,
    m_means: cute.Tensor,
    v_means: cute.Tensor,
    p_scales: cute.Tensor,
    g_scales: cute.Tensor,
    m_scales: cute.Tensor,
    v_scales: cute.Tensor,
    p_quats: cute.Tensor,
    g_quats: cute.Tensor,
    m_quats: cute.Tensor,
    v_quats: cute.Tensor,
    p_opa: cute.Tensor,
    g_opa: cute.Tensor,
    m_opa: cute.Tensor,
    v_opa: cute.Tensor,
    p_sh0: cute.Tensor,
    g_sh0: cute.Tensor,
    m_sh0: cute.Tensor,
    v_sh0: cute.Tensor,
    p_shN: cute.Tensor,
    g_shN: cute.Tensor,
    m_shN: cute.Tensor,
    v_shN: cute.Tensor,
    scales_act: cute.Tensor,
    opa_act: cute.Tensor,
    radii: cute.Tensor,
    o_cam_plus: cute.Tensor,
    raw_2d: cute.Tensor,
    grad2d: cute.Tensor,
    count: cute.Tensor,
    radii_stat: cute.Tensor,
    n_active: cute.Tensor,
    lrs: cute.Tensor,
    g_means_extra: cute.Tensor,
    sh_colors: cute.Tensor,
    *,
    n_rows: int,
    d_shN: cutlass.Constexpr,
    sh_degree: cutlass.Constexpr,
    active_bands: cutlass.Constexpr,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
    scale_x: float,
    scale_y: float,
    inv_max_wh: float,
    scale_reg: float,
    opacity_reg: float,
    apply_exp_sigmoid: cutlass.Constexpr,
    load_scales_act: cutlass.Constexpr,
    load_opa_act: cutlass.Constexpr,
    fuse_shN: cutlass.Constexpr,
    fuse_stats: cutlass.Constexpr,
    need_radii_stat: cutlass.Constexpr,
    is_bucketed: cutlass.Constexpr,
    has_means_extra: cutlass.Constexpr,
    fuse_sh_bwd: cutlass.Constexpr,
    load_sh_colors: cutlass.Constexpr,
    dense_scales: cutlass.Constexpr,
    dense_opacities: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
    has_scale_reg: cutlass.Constexpr,
    has_opacity_reg: cutlass.Constexpr,
    projection_updated: cutlass.Constexpr,
    use_shn_cs: cutlass.Constexpr,
):
    if n_rows > 0:
        l_r3 = cute.make_layout(n_rows * 3)
        l_r3_s = cute.make_layout(1 if projection_updated else n_rows * 3)
        l_r4_q = cute.make_layout(1 if projection_updated else n_rows * 4)
        l_r1 = cute.make_layout(n_rows)
        l_r2 = cute.make_layout((n_rows + 31) // 32 if has_vis_words else n_rows * 2)
        l_rn = cute.make_layout(max(n_rows * d_shN, 1))
        l_sa = cute.make_layout(n_rows * 3 if load_scales_act else 1)
        l_oa = cute.make_layout(n_rows if load_opa_act else 1)
        l_r2d = cute.make_layout(n_rows * 2 if fuse_stats else 1)
        l_st = cute.make_layout(n_rows if fuse_stats else 1)
        l_rs = cute.make_layout(n_rows if (fuse_stats and need_radii_stat) else 1)
        l_gn = cute.make_layout(max(n_rows * d_shN, 1) if (d_shN > 0 and not fuse_shN) else 1)
        l_gm_ex = cute.make_layout(n_rows * 3 if has_means_extra else 1)
        l_col = cute.make_layout(n_rows * 3 if load_sh_colors else 1)
        _selective_adam_trainer_tail_kernel(
            cute.make_tensor(p_means.iterator, l_r3),
            cute.make_tensor(g_means.iterator, l_r3),
            cute.make_tensor(m_means.iterator, l_r3),
            cute.make_tensor(v_means.iterator, l_r3),
            cute.make_tensor(p_scales.iterator, l_r3_s),
            cute.make_tensor(g_scales.iterator, l_r3_s),
            cute.make_tensor(m_scales.iterator, l_r3_s),
            cute.make_tensor(v_scales.iterator, l_r3_s),
            cute.make_tensor(p_quats.iterator, l_r4_q),
            cute.make_tensor(g_quats.iterator, l_r4_q),
            cute.make_tensor(m_quats.iterator, l_r4_q),
            cute.make_tensor(v_quats.iterator, l_r4_q),
            cute.make_tensor(p_opa.iterator, l_r1),
            cute.make_tensor(g_opa.iterator, l_r1),
            cute.make_tensor(m_opa.iterator, l_r1),
            cute.make_tensor(v_opa.iterator, l_r1),
            cute.make_tensor(p_sh0.iterator, l_r3),
            cute.make_tensor(g_sh0.iterator, l_r3),
            cute.make_tensor(m_sh0.iterator, l_r3),
            cute.make_tensor(v_sh0.iterator, l_r3),
            cute.make_tensor(p_shN.iterator, l_rn),
            cute.make_tensor(g_shN.iterator, l_gn),
            cute.make_tensor(m_shN.iterator, l_rn),
            cute.make_tensor(v_shN.iterator, l_rn),
            cute.make_tensor(scales_act.iterator, l_sa),
            cute.make_tensor(opa_act.iterator, l_oa),
            cute.make_tensor(radii.iterator, l_r2),
            o_cam_plus,
            cute.make_tensor(raw_2d.iterator, l_r2d),
            cute.make_tensor(grad2d.iterator, l_st),
            cute.make_tensor(count.iterator, l_st),
            cute.make_tensor(radii_stat.iterator, l_rs),
            n_active,
            lrs,
            cute.make_tensor(g_means_extra.iterator, l_gm_ex),
            cute.make_tensor(sh_colors.iterator, l_col),
            n_rows,
            d_shN,
            sh_degree,
            active_bands,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
            scale_x,
            scale_y,
            inv_max_wh,
            scale_reg,
            opacity_reg,
            apply_exp_sigmoid,
            load_scales_act,
            load_opa_act,
            fuse_shN,
            fuse_stats,
            need_radii_stat,
            is_bucketed,
            has_means_extra,
            fuse_sh_bwd,
            load_sh_colors,
            dense_scales,
            dense_opacities,
            has_vis_words,
            has_scale_reg,
            has_opacity_reg,
            projection_updated,
            use_shn_cs,
        ).launch(grid=[(n_rows + 31) // 32, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_trainer_tail_call(
    shapes: tuple[tuple[int, ...], ...],
    n_rows: int,
    d_shN: int,
    sh_degree: int,
    active_bands: int,
    b1: float,
    b2: float,
    eps: float,
    scale_x: float,
    scale_y: float,
    inv_max_wh: float,
    scale_reg: float,
    opacity_reg: float,
    apply_exp_sigmoid: bool,
    load_scales_act: bool,
    load_opa_act: bool,
    fuse_shN: bool,
    fuse_stats: bool,
    need_radii_stat: bool,
    is_bucketed: bool,
    has_means_extra: bool,
    fuse_sh_bwd: bool,
    load_sh_colors: bool,
    dense_scales: bool = False,
    dense_opacities: bool = False,
    has_vis_words: bool = False,
    projection_updated: bool = False,
    use_shn_cs: bool = True,
):
    from cutlass.jax import cutlass_call

    has_shN = d_shN > 0
    out_specs_list = []
    aliases: dict[int, int] = {}
    out_idx = 0

    for k in range(5):
        if projection_updated and k in (1, 2):
            continue
        sh = shapes[k]
        out_specs_list.extend(jax.ShapeDtypeStruct(sh, jnp.float32) for _ in range(3))
        aliases[4 * k] = out_idx
        aliases[4 * k + 2] = out_idx + 1
        aliases[4 * k + 3] = out_idx + 2
        out_idx += 3

    if has_shN:
        sh = shapes[5]
        out_specs_list.extend(jax.ShapeDtypeStruct(sh, jnp.float32) for _ in range(3))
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

    return cutlass_call(
        launch_selective_adam_trainer_tail,
        compile_key=launch_selective_adam_trainer_tail,
        output_shape_dtype=tuple(out_specs_list),
        input_output_aliases=aliases,
        use_static_tensors=True,
        vmap_method="sequential",
        n_rows=n_rows,
        d_shN=d_shN,
        sh_degree=sh_degree,
        active_bands=active_bands,
        b1=b1,
        b2=b2,
        one_m_b1=float(1.0 - b1),
        one_m_b2=float(1.0 - b2),
        eps=eps,
        scale_x=scale_x,
        scale_y=scale_y,
        inv_max_wh=inv_max_wh,
        scale_reg=scale_reg,
        opacity_reg=opacity_reg,
        apply_exp_sigmoid=apply_exp_sigmoid,
        load_scales_act=load_scales_act,
        load_opa_act=load_opa_act,
        fuse_shN=fuse_shN,
        fuse_stats=fuse_stats,
        need_radii_stat=need_radii_stat,
        is_bucketed=is_bucketed,
        has_means_extra=has_means_extra,
        fuse_sh_bwd=fuse_sh_bwd,
        load_sh_colors=load_sh_colors,
        dense_scales=dense_scales,
        dense_opacities=dense_opacities,
        has_vis_words=has_vis_words,
        has_scale_reg=scale_reg > 0.0,
        has_opacity_reg=opacity_reg > 0.0,
        projection_updated=projection_updated,
        use_shn_cs=use_shn_cs,
    )


def selective_adam_trainer_tail_cute(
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
    dense_scales: bool = False,
    dense_opacities: bool = False,
    scale_reg: float = 0.0,
    opacity_reg: float = 0.0,
    vis_words: Array | None = None,
    projection_updated: bool = False,
) -> tuple[
    tuple[Array, Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array, Array],
    Array,
    Array,
    Array,
]:
    """Single-launch fused trainer tail: vis + stats + exp/sigmoid bwd + SH-N bwd + SelectiveAdam.

    With ``sh_colors`` (or ``sh_grad_masked=True`` when the rasterizer already masked the clamp
    derivative), the kernel does the whole SH backward pass: ``grads[4]`` is then ``dL/dcolors``
    instead of the ``sh0`` gradient, and ``grads[0]`` must not contain the part that reaches the
    means through the view direction. ``scales_act=None`` / ``opacities_act=None`` recomputes
    ``exp`` / ``sigmoid`` inline from the pre-update parameters. ``vis_words`` replaces the
    ``radii`` read when ``need_radii_stat`` is off. ``projection_updated=True`` forwards already-
    updated ``scales`` and ``quats`` untouched.
    """
    n_rows = int(params[0].shape[0])
    if n_rows == 0:
        return params, exp_avgs, exp_avg_sqs, grad2d, count, radii_stat
    shapes = tuple(tuple(int(x) for x in p.shape) for p in params)
    d_shN = int(params[5].size) // max(n_rows, 1)
    active_bands = min((sh_degree + 1) ** 2 - 1, d_shN // 3)
    has_means_extra = g_means_extra is not None
    load_sh_colors = sh_colors is not None
    fuse_sh_bwd = load_sh_colors or bool(sh_grad_masked)
    if fuse_sh_bwd and (has_means_extra or not (fuse_shN or d_shN == 0)):
        raise ValueError("sh_colors/sh_grad_masked needs fuse_shN=True and no g_means_extra")
    load_scales_act = bool(apply_exp_sigmoid and scales_act is not None and not projection_updated)
    load_opa_act = bool(apply_exp_sigmoid and opacities_act is not None)
    use_words = bool(
        vis_words is not None and not need_radii_stat and int(vis_words.size) == (n_rows + 31) // 32
    )
    use_shn_cs = (not _is_blackwell()) or n_rows <= _SHN_CS_MAX_ROWS_BLACKWELL
    call = _get_trainer_tail_call(
        shapes,
        n_rows,
        d_shN,
        int(sh_degree),
        int(active_bands),
        float(b1),
        float(b2),
        float(eps),
        float(scale_x),
        float(scale_y),
        float(inv_max_wh),
        float(scale_reg),
        float(opacity_reg),
        bool(apply_exp_sigmoid),
        load_scales_act,
        load_opa_act,
        bool(fuse_shN),
        bool(fuse_stats),
        bool(need_radii_stat),
        bool(is_bucketed),
        bool(has_means_extra),
        bool(fuse_sh_bwd),
        load_sh_colors,
        bool(dense_scales),
        bool(dense_opacities),
        use_words,
        bool(projection_updated),
        use_shn_cs,
    )

    dummy1 = jnp.zeros((1,), dtype=jnp.float32)
    args: list[Array] = []
    for k, (p, g, m, v) in enumerate(zip(params, grads, exp_avgs, exp_avg_sqs, strict=True)):
        if (k == 5 and d_shN == 0) or (projection_updated and k in (1, 2)):
            args.extend((dummy1, dummy1, dummy1, dummy1))
        else:
            g_arg = (
                dummy1
                if (k == 5 and fuse_shN)
                else (g if g.dtype == jnp.float32 else g.astype(jnp.float32))
            )
            args.extend(
                (
                    p if p.dtype == jnp.float32 else p.astype(jnp.float32),
                    g_arg,
                    m if m.dtype == jnp.float32 else m.astype(jnp.float32),
                    v if v.dtype == jnp.float32 else v.astype(jnp.float32),
                )
            )
    args.append(
        (scales_act if scales_act.dtype == jnp.float32 else scales_act.astype(jnp.float32))
        if (load_scales_act and scales_act is not None)
        else dummy1
    )
    args.append(
        (opacities_act if opacities_act.dtype == jnp.float32 else opacities_act.astype(jnp.float32))
        if (load_opa_act and opacities_act is not None)
        else dummy1
    )
    if use_words:
        assert vis_words is not None
        args.append(vis_words.astype(jnp.int32).reshape(-1))
    else:
        args.append(radii if radii.dtype == jnp.int32 else radii.astype(jnp.int32))
    args.append(o_cam_plus.astype(jnp.float32).reshape(3))
    args.append(
        (raw_2d if raw_2d.dtype == jnp.float32 else raw_2d.astype(jnp.float32))
        if fuse_stats
        else dummy1
    )
    args.append(
        (grad2d if grad2d.dtype == jnp.float32 else grad2d.astype(jnp.float32))
        if fuse_stats
        else dummy1
    )
    args.append(
        (count if count.dtype == jnp.float32 else count.astype(jnp.float32))
        if fuse_stats
        else dummy1
    )
    args.append(
        (radii_stat if radii_stat.dtype == jnp.float32 else radii_stat.astype(jnp.float32))
        if (fuse_stats and need_radii_stat)
        else dummy1
    )
    args.append(jnp.asarray(n_active, dtype=jnp.int32).reshape(1))
    args.append(jnp.asarray(lrs, dtype=jnp.float32).reshape(6))
    args.append(
        (
            g_means_extra
            if g_means_extra.dtype == jnp.float32
            else g_means_extra.astype(jnp.float32)
        ).reshape(-1)
        if g_means_extra is not None
        else dummy1
    )
    args.append(sh_colors.astype(jnp.float32).reshape(-1) if sh_colors is not None else dummy1)

    outs = call(*args)
    p_outs, m_outs, v_outs = [], [], []
    out_idx = 0
    for k in range(6):
        if (k == 5 and d_shN == 0) or (projection_updated and k in (1, 2)):
            p_outs.append(params[k])
            m_outs.append(exp_avgs[k])
            v_outs.append(exp_avg_sqs[k])
        else:
            p_outs.append(outs[out_idx].astype(params[k].dtype))
            m_outs.append(outs[out_idx + 1].astype(exp_avgs[k].dtype))
            v_outs.append(outs[out_idx + 2].astype(exp_avg_sqs[k].dtype))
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


@cute.kernel
def _mcmc_inject_noise_kernel(
    means: cute.Tensor,
    log_scales: cute.Tensor,
    quats: cute.Tensor,
    opacities_logit: cute.Tensor,
    seed_u32: cute.Tensor,
    noise_scale: cute.Tensor,
    n_active: cute.Tensor,
    n_rows: int,
    has_n_act: cutlass.Constexpr,
    t_val: float,
    k_val: float,
):
    """In-place MCMC SGLD Gaussian noise (Philox4x32-10 + Box-Muller + R diag(s^2) z)."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gid = bidx * 256 + tid
    ns_v = noise_scale[0]
    lim = cute.min(n_active[0], cutlass.Int32(n_rows)) if cutlass.const_expr(has_n_act) else n_rows
    if ns_v > cute.Float32(0.0) and gid < lim:
        ol = opacities_logit[gid]
        ol_c = cute.arch.fmin(cute.arch.fmax(-ol, cute.Float32(-80.0)), cute.Float32(80.0))
        opa = cute.arch.rcp_approx(
            cute.Float32(1.0) + cute.exp2(ol_c * cute.Float32(1.4426950408889634))
        )
        k_arg = cute.Float32(k_val) * (opa - cute.Float32(t_val))
        if k_arg < cute.Float32(80.0):
            k_cl = cute.arch.fmax(k_arg, cute.Float32(-80.0))
            w = ns_v * cute.arch.rcp_approx(
                cute.Float32(1.0) + cute.exp2(k_cl * cute.Float32(1.4426950408889634))
            )
            # Philox4x32-10
            c0 = cutlass.Uint32(gid)
            c1 = cutlass.Uint32(0)
            c2 = cutlass.Uint32(0)
            c3 = cutlass.Uint32(0)
            k0 = cutlass.Uint32(seed_u32[0])
            k1 = cutlass.Uint32(seed_u32[1])
            m0 = cutlass.Uint64(0xD2511F53)
            m1 = cutlass.Uint64(0xCD9E8D57)
            w0 = cutlass.Uint32(0x9E3779B9)
            w1 = cutlass.Uint32(0xBB67AE85)
            for rnd in cutlass.range_constexpr(10):
                p0 = cutlass.Uint64(c0) * m0
                p1 = cutlass.Uint64(c2) * m1
                lo0 = cutlass.Uint32(p0)
                hi0 = cutlass.Uint32(p0 >> cutlass.Uint64(32))
                lo1 = cutlass.Uint32(p1)
                hi1 = cutlass.Uint32(p1 >> cutlass.Uint64(32))
                c0 = (hi1 ^ c1) ^ k0
                c1 = lo1
                c2 = (hi0 ^ c3) ^ k1
                c3 = lo0
                if cutlass.const_expr(rnd < 9):
                    k0 = k0 + w0
                    k1 = k1 + w1

            inv_u32 = cute.Float32(2.3283064365386963e-10)
            c_half = cute.Float32(0.5)
            c_umin = cute.Float32(1e-12)
            c_neg2ln2 = cute.Float32(-1.3862943611198906)
            c_twopi = cute.Float32(6.283185307179586)
            u0 = cute.arch.fmax((cute.Float32(c0) + c_half) * inv_u32, c_umin)
            u1 = (cute.Float32(c1) + c_half) * inv_u32
            u2 = cute.arch.fmax((cute.Float32(c2) + c_half) * inv_u32, c_umin)
            u3 = (cute.Float32(c3) + c_half) * inv_u32
            r01 = cute.sqrt(cute.arch.fmax(c_neg2ln2 * cute.log2(u0), cute.Float32(0.0)))
            a01 = c_twopi * u1
            z0 = r01 * cute.cos(a01)
            z1 = r01 * cute.sin(a01)
            r23 = cute.sqrt(cute.arch.fmax(c_neg2ln2 * cute.log2(u2), cute.Float32(0.0)))
            z2 = r23 * cute.cos(c_twopi * u3)

            g3 = gid * 3
            c_slo = cute.Float32(-80.0)
            c_shi = cute.Float32(40.0)
            c_2l2e = cute.Float32(2.8853900817779268)
            ls0 = cute.arch.fmin(cute.arch.fmax(log_scales[g3], c_slo), c_shi)
            ls1 = cute.arch.fmin(cute.arch.fmax(log_scales[g3 + 1], c_slo), c_shi)
            ls2 = cute.arch.fmin(cute.arch.fmax(log_scales[g3 + 2], c_slo), c_shi)
            sz0 = cute.exp2(ls0 * c_2l2e) * w * z0
            sz1 = cute.exp2(ls1 * c_2l2e) * w * z1
            sz2 = cute.exp2(ls2 * c_2l2e) * w * z2

            qw, qx, qy, qz = _ld_global_v4_f32(quats.iterator + gid * 4)
            qn2 = qw * qw + qx * qx + qy * qy + qz * qz
            inv_q = cute.rsqrt(cute.arch.fmax(qn2, cute.Float32(1e-24)))
            qw = qw * inv_q
            qx = qx * inv_q
            qy = qy * inv_q
            qz = qz * inv_q
            c1f = cute.Float32(1.0)
            c2f = cute.Float32(2.0)
            xx = c2f * qx * qx
            yy = c2f * qy * qy
            zz = c2f * qz * qz
            xy = c2f * qx * qy
            xz = c2f * qx * qz
            yz = c2f * qy * qz
            wx = c2f * qw * qx
            wy = c2f * qw * qy
            wz = c2f * qw * qz
            d0 = (c1f - (yy + zz)) * sz0 + (xy - wz) * sz1 + (xz + wy) * sz2
            d1 = (xy + wz) * sz0 + (c1f - (xx + zz)) * sz1 + (yz - wx) * sz2
            d2 = (xz - wy) * sz0 + (yz + wx) * sz1 + (c1f - (xx + yy)) * sz2
            means[g3] = means[g3] + d0
            means[g3 + 1] = means[g3 + 1] + d1
            means[g3 + 2] = means[g3 + 2] + d2


@cute.jit
def launch_mcmc_inject_noise(
    stream: cuda.CUstream,
    means: cute.Tensor,
    log_scales: cute.Tensor,
    quats: cute.Tensor,
    opacities_logit: cute.Tensor,
    seed_u32: cute.Tensor,
    noise_scale: cute.Tensor,
    n_active: cute.Tensor,
    *,
    n_rows: int,
    has_n_act: cutlass.Constexpr,
    t_val: float,
    k_val: float,
):
    if n_rows > 0:
        _mcmc_inject_noise_kernel(
            means,
            log_scales,
            quats,
            opacities_logit,
            seed_u32,
            noise_scale,
            n_active,
            n_rows,
            has_n_act,
            t_val,
            k_val,
        ).launch(grid=[(n_rows + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=64)
def _get_mcmc_inject_noise_call(n_rows: int, has_n_act: bool, t_val: float, k_val: float):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_mcmc_inject_noise,
        compile_key=launch_mcmc_inject_noise,
        output_shape_dtype=jax.ShapeDtypeStruct((n_rows * 3,), jnp.float32),
        input_output_aliases={0: 0},
        use_static_tensors=True,
        vmap_method="sequential",
        n_rows=n_rows,
        has_n_act=has_n_act,
        t_val=float(t_val),
        k_val=float(k_val),
    )


def mcmc_inject_noise_cute(
    means: Array,
    log_scales: Array,
    quats: Array,
    opacities_logit: Array,
    seed_u32: Array,
    noise_scale: Array,
    n_active: Array | None = None,
    *,
    t: float = 0.005,
    k: float = 100.0,
) -> Array:
    """Fused in-place MCMC SGLD Gaussian perturbation using Philox4x32-10 + Box-Muller."""
    n_rows = int(means.shape[0])
    if n_rows == 0:
        return means
    has_n_act = n_active is not None
    n_act_1d = (
        jnp.asarray(n_active, dtype=jnp.int32).reshape(1)
        if n_active is not None
        else jnp.asarray([n_rows], dtype=jnp.int32)
    )
    call = _get_mcmc_inject_noise_call(n_rows, has_n_act, float(t), float(k))
    out = call(
        means.astype(jnp.float32).reshape(-1),
        log_scales.astype(jnp.float32).reshape(-1),
        quats.astype(jnp.float32).reshape(-1),
        opacities_logit.astype(jnp.float32).reshape(-1),
        jnp.asarray(seed_u32, dtype=jnp.uint32).reshape(2),
        jnp.asarray(noise_scale, dtype=jnp.float32).reshape(1),
        n_act_1d,
    )
    return out.reshape(means.shape)
