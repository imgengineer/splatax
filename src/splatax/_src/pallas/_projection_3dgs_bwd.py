# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU 3DGS backward projection and fused Adam kernels."""

from __future__ import annotations

import contextlib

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

from ..constants import MIN_COMPENSATION
from ..numerics import _fixed_order_sum
from ._mgpu import mgpu_call, mgpu_program_id, mgpu_zero_buffers
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, _extract_splat
from ._mlir_math import _mlir_quat_to_rot_unit as _mlir_quat_to_rot
from ._projection_common import _mlir_cov_from_rot_scale
from ._ptx import (
    _emit_atomic_add_elem,
    _mlir_sigmoid,
    _ptx_abs,
    _ptx_ld_global_v2_f32,
    _ptx_ld_global_v4_f32,
    _ptx_rcp_approx,
    _ptx_rcp_rn,
    _ptx_rsqrt_approx,
    _ptx_st_global_v4_f32,
    _shfl_bfly,
)


def _proj_3dgs_bwd_pallas(
    means_1d: Array,
    quats_1d: Array,
    scales_1d: Array,
    covars_1d: Array,
    vm_1d: Array,
    k_1d: Array,
    radii_1d: Array,
    conics_1d: Array,
    comps_1d: Array,
    v_m2d_1d: Array,
    v_dep_1d: Array,
    v_con_1d: Array,
    v_cmp_1d: Array,
    *,
    B: int,
    C: int,
    N: int,
    width: int,
    height: int,
    eps2d: float,
    use_covars: bool,
    calc_comp: bool,
    is_ortho: bool,
    compute_cam_grad: bool = True,
    packed_ids: tuple[Array, Array, Array] | None = None,
    nnz: int = 0,
    has_m2d_grad: bool = True,
    has_dep_grad: bool = True,
    has_con_grad: bool = True,
    has_cmp_grad: bool = True,
    visible_only: bool = False,
    fuse_activations: bool = False,
    adam: tuple[tuple[Array, Array, Array, Array], Array, Array, float, float, float] | None = None,
    opa_1d: Array | None = None,
    scale_reg: float = 0.0,
    vis_words_1d: Array | None = None,
):
    # ``vis_words_1d`` (the projection's visibility words: bit ``n % 32`` of word
    # ``bc * ceil(N / 32) + n // 32``) replaces the radii read; dense layout only.
    vis_words = vis_words_1d is not None
    bn_count = max(B * N, 1)
    bc_count = max(B * C, 1)
    is_packed = packed_ids is not None
    single_cam = (C == 1) and (not is_packed)
    use_smem_cam = compute_cam_grad and (not is_packed)
    block = 256
    nb_count = cdiv(N, block)  # blocks per camera of the non-packed grid

    out_specs: list[tuple[str, int]] = [("gm", bn_count * 3)]
    if use_covars:
        out_specs.append(("gcov", bn_count * 6))
    else:
        out_specs.append(("gq", bn_count * 4))
        out_specs.append(("gs", bn_count * 3))
    if compute_cam_grad:
        # Camera gradients are summed over all Gaussians. Each block (or packed entry) writes its
        # 12 terms to a slot of its own, and the slots are added in a fixed order after the
        # kernel, so the result does not depend on scheduling as atomic adds would.
        cam_slots = max(nnz, 1) if is_packed else bc_count * nb_count
        out_specs.append(("gvm", cam_slots * 12))

    d_i32 = jnp.zeros((1,), dtype=jnp.int32)
    b_ids_a, c_ids_a, g_ids_a = packed_ids if packed_ids is not None else (d_i32, d_i32, d_i32)
    fuse_adam = adam is not None
    fuse_comp_opa = bool(calc_comp and fuse_activations and has_cmp_grad)
    if fuse_comp_opa:
        assert opa_1d is not None and single_cam
        out_specs.append(("gop", bn_count))
    opa_inputs = (opa_1d,) if fuse_comp_opa else ()
    if adam is not None:
        assert B == 1 and single_cam and visible_only and fuse_activations
        assert not (compute_cam_grad or use_covars or is_ortho)
        moments, lrs, n_active, b1, b2, eps = adam
        out_specs.extend(
            (name, int(x.size)) for name, x in zip(("mq", "vq", "ms", "vs"), moments, strict=True)
        )
        # One thread owns each row. It consumes d(conic) before writing d(mean)
        # to the same three floats, and d(proj_opac) before writing d(sig_opac) when calc_comp.
        # Read the aliased parameters only via the RW refs.
        state_inputs: tuple[Array, ...] = (
            v_con_1d,
            quats_1d,
            scales_1d,
            *((v_cmp_1d,) if fuse_comp_opa else ()),
            *(x.reshape(-1) for x in moments),
        )
        v_con_1d = quats_1d = scales_1d = jnp.zeros((1,), jnp.float32)
        if fuse_comp_opa:
            v_cmp_1d = jnp.zeros((1,), jnp.float32)
        alias_indices = list(range(len(out_specs)))
        adam_inputs: tuple[Array, ...] = (lrs, n_active.reshape(1))
    else:
        adam_inputs = ()
        # Non-empty dense grids unconditionally overwrite every CTA's 12 gvm slots.
        gvm_needs_zero = is_packed or (B * C == 0) or (N == 0)
        alias_indices = [
            i
            for i, (name, _) in enumerate(out_specs)
            if ((name == "gvm" and gvm_needs_zero) or not single_cam)
        ]
        state_inputs = (
            mgpu_zero_buffers([out_specs[i][1] for i in alias_indices]) if alias_indices else ()
        )
    ro_args = (
        means_1d,
        quats_1d,
        scales_1d,
        covars_1d,
        vm_1d,
        k_1d,
        radii_1d if vis_words_1d is None else vis_words_1d,
        conics_1d,
        comps_1d,
        v_m2d_1d,
        v_dep_1d,
        v_con_1d,
        v_cmp_1d,
        b_ids_a,
        c_ids_a,
        g_ids_a,
        *opa_inputs,
        *adam_inputs,
    )
    n_ro = len(ro_args)
    n_out = len(out_specs)
    n_state = len(state_inputs)
    aliases = {n_ro + k: out_i for k, out_i in enumerate(alias_indices)}
    aliased_out_set = set(alias_indices)

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_state : n_ro + n_state + n_out]
        s_cam_refs = k_args[n_ro + n_state + n_out :]
        bc_arg = mgpu_program_id(0)
        nb_arg = mgpu_program_id(1)

        out_arg_types = tuple(_REF_RW if i in aliased_out_set else _REF_WO for i in range(n_out))
        arg_types: tuple[object, ...] = (
            *((_REF_RO,) * n_ro),
            *out_arg_types,
            *((_REF_RW,) * len(s_cam_refs)),
            plgpu.Layout.WG_SPLAT,
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_bwd(ctx, *ir_args):
            del ctx
            (
                m_ir,
                q_ir,
                s_ir,
                cov_ir,
                vm_ir,
                k_ir,
                rad_ir,
                con_ir,
                cmp_ir,
                vm2d_ir,
                vdep_ir,
                vcon_ir,
                vcmp_ir,
                bids_ir,
                cids_ir,
                gids_ir,
                *extra_ro_refs,
            ) = ir_args[:n_ro]
            opa_ir = extra_ro_refs[0] if fuse_comp_opa else None
            adam_refs = extra_ro_refs[1:] if fuse_comp_opa else extra_ro_refs
            out_irs = ir_args[n_ro : n_ro + n_out]
            out_map = {name: ref for (name, _), ref in zip(out_specs, out_irs, strict=True)}
            gm_ir = out_map["gm"]
            gq_ir = out_map.get("gq")
            gs_ir = out_map.get("gs")
            gop_ir = out_map.get("gop")
            if fuse_adam:
                lr_ir, active_ir = adam_refs
                q_ir, s_ir, vcon_ir = gq_ir, gs_ir, gm_ir
                if fuse_comp_opa:
                    vcmp_ir = gop_ir
            gcov_ir = out_map.get("gcov")
            gvm_ir = out_map.get("gvm")
            s_cam_ir = ir_args[n_ro + n_out] if use_smem_cam else None
            bc_grid = _extract_splat(ir_args[-2])
            nb = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))

            c0_i1 = arith.constant(i1, 0)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c3_idx = arith.constant(idx_ty, 3)
            c0_f = arith.constant(f32, 0.0)
            c05_f = arith.constant(f32, 0.5)
            c1_f = arith.constant(f32, 1.0)
            c2_f = arith.constant(f32, 2.0)
            cm2_f = arith.constant(f32, -2.0)

            elem_i32 = arith.addi(arith.muli(nb, arith.constant(i32, block)), tid_i32)
            in_b = arith.cmpi(
                arith.CmpIPredicate.slt, elem_i32, arith.constant(i32, nnz if is_packed else N)
            )

            s_reg_c: ir.Value | None = None
            if fuse_adam:
                n_act = memref_d.load(active_ir, [arith.constant(idx_ty, 0)])
                in_b = arith.andi(in_b, arith.cmpi(arith.CmpIPredicate.slt, elem_i32, n_act))
                if scale_reg > 0.0:
                    denom_s = arith.maximumf(
                        arith.mulf(arith.constant(f32, 3.0), arith.sitofp(f32, n_act)),
                        c1_f,
                    )
                    s_reg_c = arith.mulf(
                        arith.constant(f32, float(scale_reg)), _ptx_rcp_approx(denom_s)
                    )

            def _load_cam_rot_f(bc_val: ir.Value):
                vb = arith.muli(arith.index_cast(idx_ty, bc_val), arith.constant(idx_ty, 16))
                R00_ = memref_d.load(vm_ir, [vb])
                R01_ = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 1))])
                R02_ = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 2))])
                R10_ = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 4))])
                R11_ = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 5))])
                R12_ = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 6))])
                R20_ = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 8))])
                R21_ = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 9))])
                R22_ = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 10))])
                kb = arith.muli(arith.index_cast(idx_ty, bc_val), arith.constant(idx_ty, 9))
                fx_ = memref_d.load(k_ir, [kb])
                fy_ = memref_d.load(k_ir, [arith.addi(kb, arith.constant(idx_ty, 4))])
                return R00_, R01_, R02_, R10_, R11_, R12_, R20_, R21_, R22_, fx_, fy_

            def _load_cam_t(bc_val: ir.Value):
                vb = arith.muli(arith.index_cast(idx_ty, bc_val), arith.constant(idx_ty, 16))
                return (
                    memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 3))]),
                    memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 7))]),
                    memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 11))]),
                )

            def _load_cam_limits(bc_val: ir.Value, fx_: ir.Value, fy_: ir.Value):
                kb = arith.muli(arith.index_cast(idx_ty, bc_val), arith.constant(idx_ty, 9))
                cx_ = memref_d.load(k_ir, [arith.addi(kb, c2_idx)])
                cy_ = memref_d.load(k_ir, [arith.addi(kb, arith.constant(idx_ty, 5))])
                inv_fx_ = _ptx_rcp_rn(fx_)
                inv_fy_ = _ptx_rcp_rn(fy_)
                c_w_f = arith.constant(f32, float(width))
                c_h_f = arith.constant(f32, float(height))
                tan_fovx = arith.mulf(arith.constant(f32, 0.5 * width), inv_fx_)
                tan_fovy = arith.mulf(arith.constant(f32, 0.5 * height), inv_fy_)
                c03_f = arith.constant(f32, 0.3)
                lxp_ = math_d.fma(c03_f, tan_fovx, arith.mulf(arith.subf(c_w_f, cx_), inv_fx_))
                nlxn_ = arith.negf(math_d.fma(c03_f, tan_fovx, arith.mulf(cx_, inv_fx_)))
                lyp_ = math_d.fma(c03_f, tan_fovy, arith.mulf(arith.subf(c_h_f, cy_), inv_fy_))
                nlyn_ = arith.negf(math_d.fma(c03_f, tan_fovy, arith.mulf(cy_, inv_fy_)))
                return lxp_, nlxn_, lyp_, nlyn_

            # Keep only R (9) + fx, fy (2) hoisted; load t (3) & frustum limits (4) locally to stay <=64 regs.
            u_cam = None if is_packed else _load_cam_rot_f(bc_grid)

            cam_res_tys = [f32] * 12 if use_smem_cam else []
            if_in = scf.IfOp(in_b, cam_res_tys, has_else=use_smem_cam)
            with ir.InsertionPoint(if_in.then_block):
                if is_packed:
                    idx_i32 = elem_i32
                    idx_i = arith.index_cast(idx_ty, idx_i32)
                    b_idx = memref_d.load(bids_ir, [idx_i])
                    c_idx = memref_d.load(cids_ir, [idx_i])
                    n_i32 = memref_d.load(gids_ir, [idx_i])
                    bc = arith.addi(arith.muli(b_idx, arith.constant(i32, C)), c_idx)
                    bn_i32 = arith.addi(arith.muli(b_idx, arith.constant(i32, N)), n_i32)
                else:
                    bc = bc_grid
                    n_i32 = elem_i32
                    b_idx = arith.divui(bc, arith.constant(i32, C))
                    idx_i32 = arith.addi(arith.muli(bc, arith.constant(i32, N)), n_i32)
                    bn_i32 = arith.addi(arith.muli(b_idx, arith.constant(i32, N)), n_i32)
                    idx_i = arith.index_cast(idx_ty, idx_i32)
                bn_i = arith.index_cast(idx_ty, bn_i32)
                if vis_words:
                    assert not is_packed
                    w_idx = arith.addi(
                        arith.muli(bc, arith.constant(i32, cdiv(N, 32))),
                        arith.shrui(n_i32, arith.constant(i32, 5)),
                    )
                    word = memref_d.load(rad_ir, [arith.index_cast(idx_ty, w_idx)])
                    bit = arith.andi(
                        arith.shrui(word, arith.andi(n_i32, arith.constant(i32, 31))),
                        arith.constant(i32, 1),
                    )
                    vis = arith.cmpi(arith.CmpIPredicate.ne, bit, c0_i32)
                else:
                    idx2 = arith.muli(idx_i, c2_idx)
                    rx = memref_d.load(rad_ir, [idx2])
                    ry = memref_d.load(rad_ir, [arith.addi(idx2, c1_idx)])
                    vis = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                    )
                # Only load cotangents for visible Gaussians!
                cot_tys = [i1, f32, f32, f32, f32, f32, f32, f32]
                if_vis = scf.IfOp(vis, cot_tys, has_else=True)
                with ir.InsertionPoint(if_vis.then_block):
                    eff_cmp = calc_comp and has_cmp_grad
                    if has_con_grad:
                        idx3 = arith.muli(idx_i, c3_idx)
                        vc0 = memref_d.load(vcon_ir, [idx3])
                        vc1 = arith.mulf(c05_f, memref_d.load(vcon_ir, [arith.addi(idx3, c1_idx)]))
                        vc2 = memref_d.load(vcon_ir, [arith.addi(idx3, c2_idx)])
                    else:
                        vc0 = vc1 = vc2 = c0_f
                    if has_m2d_grad:
                        idx2_i64 = arith.shli(arith.extsi(i64, idx_i32), arith.constant(i64, 1))
                        vu, vv = _ptx_ld_global_v2_f32(vm2d_ir, idx2_i64)
                    else:
                        vu = vv = c0_f
                    vtz_in = memref_d.load(vdep_ir, [idx_i]) if has_dep_grad else c0_f
                    v_comp = memref_d.load(vcmp_ir, [idx_i]) if eff_cmp else c0_f
                    cmag = c0_f
                    if has_con_grad:
                        cmag = arith.addf(_ptx_abs(vc0), arith.addf(_ptx_abs(vc1), _ptx_abs(vc2)))
                    if has_m2d_grad:
                        cmag = arith.addf(cmag, arith.addf(_ptx_abs(vu), _ptx_abs(vv)))
                    if has_dep_grad:
                        cmag = arith.addf(cmag, _ptx_abs(vtz_in))
                    if eff_cmp:
                        cmag = arith.addf(cmag, _ptx_abs(v_comp))
                    has_g = arith.cmpf(arith.CmpFPredicate.OGT, cmag, c0_f)
                    # Compute v_cov2d = -C @ dC @ C inside if_vis so CFG separates _conic_dot
                    # from the T/J/B math in if_act (cuts peak register overlap).
                    if_con_g = scf.IfOp(has_g, [f32, f32, f32], has_else=True)
                    with ir.InsertionPoint(if_con_g.then_block):
                        idx3_c = arith.muli(idx_i, c3_idx)
                        c0 = memref_d.load(con_ir, [idx3_c])
                        c1 = memref_d.load(con_ir, [arith.addi(idx3_c, c1_idx)])
                        c2 = memref_d.load(con_ir, [arith.addi(idx3_c, c2_idx)])

                        def _conic_dot(a, b, c, d):
                            cd = arith.mulf(c, d)
                            dot = math_d.fma(a, b, cd)
                            if visible_only:
                                dot = arith.addf(dot, math_d.fma(c, d, arith.negf(cd)))
                            return dot

                        t00 = _conic_dot(c0, vc0, c1, vc1)
                        t01 = _conic_dot(c0, vc1, c1, vc2)
                        t10 = _conic_dot(c1, vc0, c2, vc1)
                        t11 = _conic_dot(c1, vc1, c2, vc2)
                        scf.yield_(
                            [
                                arith.negf(_conic_dot(t00, c0, t01, c1)),
                                arith.negf(_conic_dot(t00, c1, t01, c2)),
                                arith.negf(_conic_dot(t10, c1, t11, c2)),
                            ]
                        )
                    with ir.InsertionPoint(if_con_g.else_block):
                        scf.yield_([c0_f, c0_f, c0_f])
                    vc2d0, vc2d1, vc2d2 = list(if_con_g.results)
                    scf.yield_([has_g, vc2d0, vc2d1, vc2d2, vu, vv, vtz_in, v_comp])
                with ir.InsertionPoint(if_vis.else_block):
                    scf.yield_([c0_i1, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f])

                act, v_cov2d_00, v_cov2d_01, v_cov2d_11, vu, vv, vtz_in, v_comp = list(
                    if_vis.results
                )
                # Return the seven gradients in registers to a common Adam epilogue.
                act_tys = [f32] * 7 if fuse_adam else cam_res_tys
                if_act = scf.IfOp(act, act_tys, has_else=(single_cam or use_smem_cam))
                with ir.InsertionPoint(if_act.then_block):
                    (
                        R00,
                        R01,
                        R02,
                        R10,
                        R11,
                        R12,
                        R20,
                        R21,
                        R22,
                        fx,
                        fy,
                    ) = _load_cam_rot_f(bc) if u_cam is None else u_cam
                    t0, t1, t2 = _load_cam_t(bc)

                    bn3 = arith.muli(bn_i, c3_idx)
                    mx = memref_d.load(m_ir, [bn3])
                    my = memref_d.load(m_ir, [arith.addi(bn3, c1_idx)])
                    mz = memref_d.load(m_ir, [arith.addi(bn3, c2_idx)])
                    tx = math_d.fma(R00, mx, math_d.fma(R01, my, math_d.fma(R02, mz, t0)))
                    ty = math_d.fma(R10, mx, math_d.fma(R11, my, math_d.fma(R12, mz, t1)))
                    tz = math_d.fma(R20, mx, math_d.fma(R21, my, math_d.fma(R22, mz, t2)))
                    del t0, t1, t2

                    # Only keep (q_inv, w, x, y, z, sx, sy, sz) across Jacobian/conic math;
                    # drop Q (9), M (9), Sigma (6), and A=R@Sigma (9) to cut register pressure.
                    q_inv = w = x = y = z = sx = sy = sz = c0_f
                    if use_covars:
                        bn6 = arith.muli(bn_i, arith.constant(idx_ty, 6))
                        s00 = memref_d.load(cov_ir, [bn6])
                        s01 = memref_d.load(cov_ir, [arith.addi(bn6, c1_idx)])
                        s02 = memref_d.load(cov_ir, [arith.addi(bn6, c2_idx)])
                        s11 = memref_d.load(cov_ir, [arith.addi(bn6, c3_idx)])
                        s12 = memref_d.load(cov_ir, [arith.addi(bn6, arith.constant(idx_ty, 4))])
                        s22 = memref_d.load(cov_ir, [arith.addi(bn6, arith.constant(idx_ty, 5))])
                        a00 = math_d.fma(R00, s00, math_d.fma(R01, s01, arith.mulf(R02, s02)))
                        a01 = math_d.fma(R00, s01, math_d.fma(R01, s11, arith.mulf(R02, s12)))
                        a02 = math_d.fma(R00, s02, math_d.fma(R01, s12, arith.mulf(R02, s22)))
                        a10 = math_d.fma(R10, s00, math_d.fma(R11, s01, arith.mulf(R12, s02)))
                        a11 = math_d.fma(R10, s01, math_d.fma(R11, s11, arith.mulf(R12, s12)))
                        a12 = math_d.fma(R10, s02, math_d.fma(R11, s12, arith.mulf(R12, s22)))
                        a20 = math_d.fma(R20, s00, math_d.fma(R21, s01, arith.mulf(R22, s02)))
                        a21 = math_d.fma(R20, s01, math_d.fma(R21, s11, arith.mulf(R22, s12)))
                        a22 = math_d.fma(R20, s02, math_d.fma(R21, s12, arith.mulf(R22, s22)))
                        cc00 = math_d.fma(a00, R00, math_d.fma(a01, R01, arith.mulf(a02, R02)))
                        cc01 = math_d.fma(a00, R10, math_d.fma(a01, R11, arith.mulf(a02, R12)))
                        cc02 = math_d.fma(a00, R20, math_d.fma(a01, R21, arith.mulf(a02, R22)))
                        cc11 = math_d.fma(a10, R10, math_d.fma(a11, R11, arith.mulf(a12, R12)))
                        cc12 = math_d.fma(a10, R20, math_d.fma(a11, R21, arith.mulf(a12, R22)))
                        cc22 = math_d.fma(a20, R20, math_d.fma(a21, R21, arith.mulf(a22, R22)))
                        del (
                            a00,
                            a01,
                            a02,
                            a10,
                            a11,
                            a12,
                            a20,
                            a21,
                            a22,
                            s00,
                            s01,
                            s02,
                            s11,
                            s12,
                            s22,
                        )
                    else:
                        bn4_i64 = arith.muli(arith.extsi(i64, bn_i32), arith.constant(i64, 4))
                        qw, qx, qy, qz = _ptx_ld_global_v4_f32(q_ir, bn4_i64)
                        q_n2 = math_d.fma(
                            qw, qw, math_d.fma(qx, qx, math_d.fma(qy, qy, arith.mulf(qz, qz)))
                        )
                        c_qeps = arith.constant(f32, 1e-12)
                        q_inv = _ptx_rsqrt_approx(
                            arith.select(
                                arith.cmpf(arith.CmpFPredicate.OGT, q_n2, c_qeps), q_n2, c_qeps
                            )
                        )
                        w, x, y, z = (
                            arith.mulf(qw, q_inv),
                            arith.mulf(qx, q_inv),
                            arith.mulf(qy, q_inv),
                            arith.mulf(qz, q_inv),
                        )
                        sx = memref_d.load(s_ir, [bn3])
                        sy = memref_d.load(s_ir, [arith.addi(bn3, c1_idx)])
                        sz = memref_d.load(s_ir, [arith.addi(bn3, c2_idx)])
                        if fuse_activations:
                            sx, sy, sz = math_d.exp(sx), math_d.exp(sy), math_d.exp(sz)
                        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _mlir_quat_to_rot(
                            w, x, y, z, c1_f, c2_f, cm2_f
                        )
                        # T = R @ Q @ diag(s) -> cov_cam = T @ T^T (saves 6 regs & 18 FMAs vs R @ Sigma @ R^T).
                        t00_m = arith.mulf(
                            math_d.fma(R00, r00, math_d.fma(R01, r10, arith.mulf(R02, r20))), sx
                        )
                        t01_m = arith.mulf(
                            math_d.fma(R00, r01, math_d.fma(R01, r11, arith.mulf(R02, r21))), sy
                        )
                        t02_m = arith.mulf(
                            math_d.fma(R00, r02, math_d.fma(R01, r12, arith.mulf(R02, r22))), sz
                        )
                        t10_m = arith.mulf(
                            math_d.fma(R10, r00, math_d.fma(R11, r10, arith.mulf(R12, r20))), sx
                        )
                        t11_m = arith.mulf(
                            math_d.fma(R10, r01, math_d.fma(R11, r11, arith.mulf(R12, r21))), sy
                        )
                        t12_m = arith.mulf(
                            math_d.fma(R10, r02, math_d.fma(R11, r12, arith.mulf(R12, r22))), sz
                        )
                        t20_m = arith.mulf(
                            math_d.fma(R20, r00, math_d.fma(R21, r10, arith.mulf(R22, r20))), sx
                        )
                        t21_m = arith.mulf(
                            math_d.fma(R20, r01, math_d.fma(R21, r11, arith.mulf(R22, r21))), sy
                        )
                        t22_m = arith.mulf(
                            math_d.fma(R20, r02, math_d.fma(R21, r12, arith.mulf(R22, r22))), sz
                        )
                        cc00 = math_d.fma(
                            t00_m, t00_m, math_d.fma(t01_m, t01_m, arith.mulf(t02_m, t02_m))
                        )
                        cc01 = math_d.fma(
                            t00_m, t10_m, math_d.fma(t01_m, t11_m, arith.mulf(t02_m, t12_m))
                        )
                        cc02 = math_d.fma(
                            t00_m, t20_m, math_d.fma(t01_m, t21_m, arith.mulf(t02_m, t22_m))
                        )
                        cc11 = math_d.fma(
                            t10_m, t10_m, math_d.fma(t11_m, t11_m, arith.mulf(t12_m, t12_m))
                        )
                        cc12 = math_d.fma(
                            t10_m, t20_m, math_d.fma(t11_m, t21_m, arith.mulf(t12_m, t22_m))
                        )
                        cc22 = math_d.fma(
                            t20_m, t20_m, math_d.fma(t21_m, t21_m, arith.mulf(t22_m, t22_m))
                        )
                        del (
                            r00,
                            r01,
                            r02,
                            r10,
                            r11,
                            r12,
                            r20,
                            r21,
                            r22,
                            t00_m,
                            t01_m,
                            t02_m,
                            t10_m,
                            t11_m,
                            t12_m,
                            t20_m,
                            t21_m,
                            t22_m,
                        )

                    rz = rz2 = tx_c = ty_c = c0_f
                    tx_in = ty_in = c0_i1
                    if is_ortho:
                        j00, j02, j11, j12 = fx, c0_f, fy, c0_f
                    else:
                        lim_xp, neg_lxn, lim_yp, neg_lyn = _load_cam_limits(bc, fx, fy)
                        safe_tz = arith.select(
                            arith.cmpf(
                                arith.CmpFPredicate.OGT, _ptx_abs(tz), arith.constant(f32, 1e-8)
                            ),
                            tz,
                            c1_f,
                        )
                        rz = _ptx_rcp_rn(safe_tz)
                        rz2 = arith.mulf(rz, rz)
                        rx_r = arith.mulf(tx, rz)
                        ry_r = arith.mulf(ty, rz)
                        tx_in = arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OGE, rx_r, neg_lxn),
                            arith.cmpf(arith.CmpFPredicate.OLE, rx_r, lim_xp),
                        )
                        ty_in = arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OGE, ry_r, neg_lyn),
                            arith.cmpf(arith.CmpFPredicate.OLE, ry_r, lim_yp),
                        )
                        cl_x = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, rx_r, neg_lxn), rx_r, neg_lxn
                        )
                        cl_x = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLT, cl_x, lim_xp), cl_x, lim_xp
                        )
                        cl_y = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, ry_r, neg_lyn), ry_r, neg_lyn
                        )
                        cl_y = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLT, cl_y, lim_yp), cl_y, lim_yp
                        )
                        tx_c = arith.mulf(tz, cl_x)
                        ty_c = arith.mulf(tz, cl_y)
                        j00 = arith.mulf(fx, rz)
                        j02 = arith.negf(arith.mulf(arith.mulf(fx, tx_c), rz2))
                        j11 = arith.mulf(fy, rz)
                        j12 = arith.negf(arith.mulf(arith.mulf(fy, ty_c), rz2))

                    b00 = math_d.fma(j00, cc00, arith.mulf(j02, cc02))
                    b01 = math_d.fma(j00, cc01, arith.mulf(j02, cc12))
                    b02 = math_d.fma(j00, cc02, arith.mulf(j02, cc22))
                    b10 = math_d.fma(j11, cc01, arith.mulf(j12, cc02))
                    b11 = math_d.fma(j11, cc11, arith.mulf(j12, cc12))
                    b12 = math_d.fma(j11, cc12, arith.mulf(j12, cc22))

                    if calc_comp and has_cmp_grad:
                        v00 = math_d.fma(b00, j00, arith.mulf(b02, j02))
                        v01 = math_d.fma(b01, j11, arith.mulf(b02, j12))
                        v11 = math_d.fma(b11, j11, arith.mulf(b12, j12))
                        c_eps2d = arith.constant(f32, float(eps2d))
                        c00_b = arith.addf(v00, c_eps2d)
                        c11_b = arith.addf(v11, c_eps2d)
                        det_b = math_d.fma(c00_b, c11_b, arith.negf(arith.mulf(v01, v01)))
                        det_o = math_d.fma(v00, v11, arith.negf(arith.mulf(v01, v01)))
                        c_de = arith.constant(f32, 1e-12)
                        safe_db = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, det_b, c_de), det_b, c_de
                        )
                        ratio = arith.divf(det_o, safe_db)
                        c_mc2 = arith.constant(f32, float(MIN_COMPENSATION * MIN_COMPENSATION))
                        if fuse_comp_opa:
                            assert opa_ir is not None and gop_ir is not None
                            comp_v = math_d.sqrt(
                                arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, ratio, c_mc2), ratio, c_mc2
                                )
                            )
                            sig_op = _mlir_sigmoid(memref_d.load(opa_ir, [bn_i]))
                            v_comp_eff = arith.mulf(v_comp, sig_op)
                            memref_d.store(arith.mulf(v_comp, comp_v), gop_ir, [bn_i])
                        else:
                            comp_v = memref_d.load(cmp_ir, [idx_i])
                            v_comp_eff = v_comp
                        cmp_ok = arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OGT, ratio, c_mc2),
                            arith.cmpf(arith.CmpFPredicate.OGT, comp_v, c0_f),
                        )
                        v_ratio = arith.select(
                            cmp_ok,
                            arith.divf(
                                arith.mulf(c05_f, v_comp_eff), arith.select(cmp_ok, comp_v, c1_f)
                            ),
                            c0_f,
                        )
                        inv_db = arith.select(
                            cmp_ok, _ptx_rcp_rn(arith.select(cmp_ok, det_b, c1_f)), c0_f
                        )
                        v_do = arith.mulf(v_ratio, inv_db)
                        v_db = arith.negf(
                            arith.mulf(arith.mulf(v_ratio, det_o), arith.mulf(inv_db, inv_db))
                        )
                        v_cov2d_00 = math_d.fma(v_db, c11_b, math_d.fma(v_do, v11, v_cov2d_00))
                        v_cov2d_11 = math_d.fma(v_db, c00_b, math_d.fma(v_do, v00, v_cov2d_11))
                        v_cov2d_01 = math_d.fma(arith.negf(arith.addf(v_do, v_db)), v01, v_cov2d_01)

                    jt00 = arith.mulf(j00, v_cov2d_00)
                    jt01 = arith.mulf(j00, v_cov2d_01)
                    jt10 = arith.mulf(j11, v_cov2d_01)
                    jt11 = arith.mulf(j11, v_cov2d_11)
                    jt20 = math_d.fma(j02, v_cov2d_00, arith.mulf(j12, v_cov2d_01))
                    jt21 = math_d.fma(j02, v_cov2d_01, arith.mulf(j12, v_cov2d_11))
                    vcc00 = arith.mulf(jt00, j00)
                    vcc01 = arith.mulf(jt01, j11)
                    vcc02 = math_d.fma(jt00, j02, arith.mulf(jt01, j12))
                    vcc11 = arith.mulf(jt11, j11)
                    vcc12 = math_d.fma(jt10, j02, arith.mulf(jt11, j12))
                    vcc22 = math_d.fma(jt20, j02, arith.mulf(jt21, j12))

                    vj00 = arith.mulf(
                        c2_f, math_d.fma(v_cov2d_00, b00, arith.mulf(v_cov2d_01, b10))
                    )
                    vj02 = arith.mulf(
                        c2_f, math_d.fma(v_cov2d_00, b02, arith.mulf(v_cov2d_01, b12))
                    )
                    vj11 = arith.mulf(
                        c2_f, math_d.fma(v_cov2d_01, b01, arith.mulf(v_cov2d_11, b11))
                    )
                    vj12 = arith.mulf(
                        c2_f, math_d.fma(v_cov2d_01, b02, arith.mulf(v_cov2d_11, b12))
                    )

                    if is_ortho:
                        vtx = arith.mulf(fx, vu)
                        vty = arith.mulf(fy, vv)
                        vtz = vtz_in
                    else:
                        v_txc = arith.negf(arith.mulf(arith.mulf(fx, rz2), vj02))
                        v_tyc = arith.negf(arith.mulf(arith.mulf(fy, rz2), vj12))
                        vtx = arith.addf(
                            arith.mulf(arith.mulf(fx, rz), vu),
                            arith.select(tx_in, v_txc, c0_f),
                        )
                        vty = arith.addf(
                            arith.mulf(arith.mulf(fy, rz), vv),
                            arith.select(ty_in, v_tyc, c0_f),
                        )
                        t_sub1 = arith.mulf(
                            math_d.fma(fx, arith.mulf(tx, vu), arith.mulf(fy, arith.mulf(ty, vv))),
                            rz2,
                        )
                        t_sub2 = arith.mulf(math_d.fma(fx, vj00, arith.mulf(fy, vj11)), rz2)
                        t_add3 = arith.mulf(
                            arith.mulf(
                                c2_f,
                                math_d.fma(
                                    arith.mulf(fx, tx_c),
                                    vj02,
                                    arith.mulf(arith.mulf(fy, ty_c), vj12),
                                ),
                            ),
                            arith.mulf(rz2, rz),
                        )
                        vtz = arith.addf(
                            arith.subf(arith.subf(vtz_in, t_sub1), t_sub2),
                            arith.addf(
                                t_add3,
                                arith.addf(
                                    arith.select(
                                        tx_in, c0_f, arith.mulf(v_txc, arith.mulf(tx_c, rz))
                                    ),
                                    arith.select(
                                        ty_in, c0_f, arith.mulf(v_tyc, arith.mulf(ty_c, rz))
                                    ),
                                ),
                            ),
                        )

                    vmx = math_d.fma(R00, vtx, math_d.fma(R10, vty, arith.mulf(R20, vtz)))
                    vmy = math_d.fma(R01, vtx, math_d.fma(R11, vty, arith.mulf(R21, vtz)))
                    vmz = math_d.fma(R02, vtx, math_d.fma(R12, vty, arith.mulf(R22, vtz)))
                    if single_cam:
                        memref_d.store(vmx, gm_ir, [bn3])
                        memref_d.store(vmy, gm_ir, [arith.addi(bn3, c1_idx)])
                        memref_d.store(vmz, gm_ir, [arith.addi(bn3, c2_idx)])
                    else:
                        bn3_i32 = arith.muli(bn_i32, arith.constant(i32, 3))
                        _emit_atomic_add_elem(gm_ir, bn3_i32, vmx, True)
                        _emit_atomic_add_elem(gm_ir, arith.addi(bn3_i32, c1_i32), vmy, True)
                        _emit_atomic_add_elem(
                            gm_ir, arith.addi(bn3_i32, arith.constant(i32, 2)), vmz, True
                        )

                    p00 = math_d.fma(R00, vcc00, math_d.fma(R10, vcc01, arith.mulf(R20, vcc02)))
                    p01 = math_d.fma(R00, vcc01, math_d.fma(R10, vcc11, arith.mulf(R20, vcc12)))
                    p02 = math_d.fma(R00, vcc02, math_d.fma(R10, vcc12, arith.mulf(R20, vcc22)))
                    p10 = math_d.fma(R01, vcc00, math_d.fma(R11, vcc01, arith.mulf(R21, vcc02)))
                    p11 = math_d.fma(R01, vcc01, math_d.fma(R11, vcc11, arith.mulf(R21, vcc12)))
                    p12 = math_d.fma(R01, vcc02, math_d.fma(R11, vcc12, arith.mulf(R21, vcc22)))
                    p20 = math_d.fma(R02, vcc00, math_d.fma(R12, vcc01, arith.mulf(R22, vcc02)))
                    p21 = math_d.fma(R02, vcc01, math_d.fma(R12, vcc11, arith.mulf(R22, vcc12)))
                    p22 = math_d.fma(R02, vcc02, math_d.fma(R12, vcc12, arith.mulf(R22, vcc22)))

                    vs00 = math_d.fma(p00, R00, math_d.fma(p01, R10, arith.mulf(p02, R20)))
                    vs01 = math_d.fma(p00, R01, math_d.fma(p01, R11, arith.mulf(p02, R21)))
                    vs02 = math_d.fma(p00, R02, math_d.fma(p01, R12, arith.mulf(p02, R22)))
                    vs11 = math_d.fma(p10, R01, math_d.fma(p11, R11, arith.mulf(p12, R21)))
                    vs12 = math_d.fma(p10, R02, math_d.fma(p11, R12, arith.mulf(p12, R22)))
                    vs22 = math_d.fma(p20, R02, math_d.fma(p21, R12, arith.mulf(p22, R22)))

                    if use_covars:
                        assert gcov_ir is not None
                        gcv = (
                            vs00,
                            arith.mulf(c2_f, vs01),
                            arith.mulf(c2_f, vs02),
                            vs11,
                            arith.mulf(c2_f, vs12),
                            vs22,
                        )
                        if single_cam:
                            bn6 = arith.muli(bn_i, arith.constant(idx_ty, 6))
                            for ki in range(6):
                                memref_d.store(
                                    gcv[ki],
                                    gcov_ir,
                                    [
                                        bn6
                                        if ki == 0
                                        else arith.addi(bn6, arith.constant(idx_ty, ki))
                                    ],
                                )
                        else:
                            bn6_i32 = arith.muli(bn_i32, arith.constant(i32, 6))
                            for ki in range(6):
                                _emit_atomic_add_elem(
                                    gcov_ir,
                                    bn6_i32
                                    if ki == 0
                                    else arith.addi(bn6_i32, arith.constant(i32, ki)),
                                    gcv[ki],
                                    True,
                                )
                    else:
                        assert gs_ir is not None and gq_ir is not None
                        q00, q01, q02, q10, q11, q12, q20, q21, q22 = _mlir_quat_to_rot(
                            w, x, y, z, c1_f, c2_f, cm2_f
                        )
                        # Column-wise wq = vs @ Q avoids holding M (9 regs) alongside Q (9 regs).
                        wq00 = math_d.fma(vs00, q00, math_d.fma(vs01, q10, arith.mulf(vs02, q20)))
                        wq10 = math_d.fma(vs01, q00, math_d.fma(vs11, q10, arith.mulf(vs12, q20)))
                        wq20 = math_d.fma(vs02, q00, math_d.fma(vs12, q10, arith.mulf(vs22, q20)))
                        fuse_log_s = fuse_adam and (s_reg_c is None)
                        s2x = arith.mulf(c2_f, sx)
                        s2x2 = arith.mulf(s2x, sx)
                        dot_x = math_d.fma(wq00, q00, math_d.fma(wq10, q10, arith.mulf(wq20, q20)))
                        gsx = arith.mulf(s2x, dot_x)
                        if fuse_log_s:
                            gsx = arith.mulf(gsx, sx)
                        vr00, vr10, vr20 = (
                            arith.mulf(s2x2, wq00),
                            arith.mulf(s2x2, wq10),
                            arith.mulf(s2x2, wq20),
                        )

                        wq01 = math_d.fma(vs00, q01, math_d.fma(vs01, q11, arith.mulf(vs02, q21)))
                        wq11 = math_d.fma(vs01, q01, math_d.fma(vs11, q11, arith.mulf(vs12, q21)))
                        wq21 = math_d.fma(vs02, q01, math_d.fma(vs12, q11, arith.mulf(vs22, q21)))
                        s2y = arith.mulf(c2_f, sy)
                        s2y2 = arith.mulf(s2y, sy)
                        dot_y = math_d.fma(wq01, q01, math_d.fma(wq11, q11, arith.mulf(wq21, q21)))
                        gsy = arith.mulf(s2y, dot_y)
                        if fuse_log_s:
                            gsy = arith.mulf(gsy, sy)
                        vr01, vr11, vr21 = (
                            arith.mulf(s2y2, wq01),
                            arith.mulf(s2y2, wq11),
                            arith.mulf(s2y2, wq21),
                        )

                        wq02 = math_d.fma(vs00, q02, math_d.fma(vs01, q12, arith.mulf(vs02, q22)))
                        wq12 = math_d.fma(vs01, q02, math_d.fma(vs11, q12, arith.mulf(vs12, q22)))
                        wq22 = math_d.fma(vs02, q02, math_d.fma(vs12, q12, arith.mulf(vs22, q22)))
                        s2z = arith.mulf(c2_f, sz)
                        s2z2 = arith.mulf(s2z, sz)
                        dot_z = math_d.fma(wq02, q02, math_d.fma(wq12, q12, arith.mulf(wq22, q22)))
                        gsz = arith.mulf(s2z, dot_z)
                        if fuse_log_s:
                            gsz = arith.mulf(gsz, sz)
                        vr02, vr12, vr22 = (
                            arith.mulf(s2z2, wq02),
                            arith.mulf(s2z2, wq12),
                            arith.mulf(s2z2, wq22),
                        )
                        vw = arith.mulf(
                            c2_f,
                            math_d.fma(
                                x,
                                arith.subf(vr21, vr12),
                                math_d.fma(
                                    y,
                                    arith.subf(vr02, vr20),
                                    arith.mulf(z, arith.subf(vr10, vr01)),
                                ),
                            ),
                        )
                        vx = arith.mulf(
                            c2_f,
                            math_d.fma(
                                cm2_f,
                                arith.mulf(x, arith.addf(vr11, vr22)),
                                math_d.fma(
                                    y,
                                    arith.addf(vr01, vr10),
                                    math_d.fma(
                                        z,
                                        arith.addf(vr02, vr20),
                                        arith.mulf(w, arith.subf(vr21, vr12)),
                                    ),
                                ),
                            ),
                        )
                        vy = arith.mulf(
                            c2_f,
                            math_d.fma(
                                cm2_f,
                                arith.mulf(y, arith.addf(vr00, vr22)),
                                math_d.fma(
                                    x,
                                    arith.addf(vr01, vr10),
                                    math_d.fma(
                                        z,
                                        arith.addf(vr12, vr21),
                                        arith.mulf(w, arith.subf(vr02, vr20)),
                                    ),
                                ),
                            ),
                        )
                        vz = arith.mulf(
                            c2_f,
                            math_d.fma(
                                cm2_f,
                                arith.mulf(z, arith.addf(vr00, vr11)),
                                math_d.fma(
                                    x,
                                    arith.addf(vr02, vr20),
                                    math_d.fma(
                                        y,
                                        arith.addf(vr12, vr21),
                                        arith.mulf(w, arith.subf(vr10, vr01)),
                                    ),
                                ),
                            ),
                        )
                        dot_q = math_d.fma(
                            vw, w, math_d.fma(vx, x, math_d.fma(vy, y, arith.mulf(vz, z)))
                        )
                        neg_dq = arith.negf(dot_q)
                        gqw = arith.mulf(math_d.fma(neg_dq, w, vw), q_inv)
                        gqx = arith.mulf(math_d.fma(neg_dq, x, vx), q_inv)
                        gqy = arith.mulf(math_d.fma(neg_dq, y, vy), q_inv)
                        gqz = arith.mulf(math_d.fma(neg_dq, z, vz), q_inv)

                        if single_cam and not fuse_adam:
                            memref_d.store(gsx, gs_ir, [bn3])
                            memref_d.store(gsy, gs_ir, [arith.addi(bn3, c1_idx)])
                            memref_d.store(gsz, gs_ir, [arith.addi(bn3, c2_idx)])
                            bn4_i64 = arith.muli(arith.extsi(i64, bn_i32), arith.constant(i64, 4))
                            _ptx_st_global_v4_f32(gqw, gqx, gqy, gqz, gq_ir, bn4_i64)
                        elif not single_cam:
                            bn3_i32 = arith.muli(bn_i32, arith.constant(i32, 3))
                            _emit_atomic_add_elem(gs_ir, bn3_i32, gsx, True)
                            _emit_atomic_add_elem(gs_ir, arith.addi(bn3_i32, c1_i32), gsy, True)
                            _emit_atomic_add_elem(
                                gs_ir, arith.addi(bn3_i32, arith.constant(i32, 2)), gsz, True
                            )
                            bn4_i32 = arith.muli(bn_i32, arith.constant(i32, 4))
                            _emit_atomic_add_elem(gq_ir, bn4_i32, gqw, True)
                            _emit_atomic_add_elem(gq_ir, arith.addi(bn4_i32, c1_i32), gqx, True)
                            _emit_atomic_add_elem(
                                gq_ir, arith.addi(bn4_i32, arith.constant(i32, 2)), gqy, True
                            )
                            _emit_atomic_add_elem(
                                gq_ir, arith.addi(bn4_i32, arith.constant(i32, 3)), gqz, True
                            )

                    if compute_cam_grad:
                        # vcc @ (R @ Sigma) = (vcc @ R) @ Sigma = P^T @ Sigma (avoids holding A=R@Sigma live).
                        if use_covars:
                            bn6_c = arith.muli(bn_i, arith.constant(idx_ty, 6))
                            cs00 = memref_d.load(cov_ir, [bn6_c])
                            cs01 = memref_d.load(cov_ir, [arith.addi(bn6_c, c1_idx)])
                            cs02 = memref_d.load(cov_ir, [arith.addi(bn6_c, c2_idx)])
                            cs11 = memref_d.load(cov_ir, [arith.addi(bn6_c, c3_idx)])
                            cs12 = memref_d.load(
                                cov_ir, [arith.addi(bn6_c, arith.constant(idx_ty, 4))]
                            )
                            cs22 = memref_d.load(
                                cov_ir, [arith.addi(bn6_c, arith.constant(idx_ty, 5))]
                            )
                        else:
                            cs00, cs01, cs02, cs11, cs12, cs22 = _mlir_cov_from_rot_scale(
                                q00, q01, q02, q10, q11, q12, q20, q21, q22, sx, sy, sz
                            )
                        cmx = memref_d.load(m_ir, [bn3])
                        cmy = memref_d.load(m_ir, [arith.addi(bn3, c1_idx)])
                        cmz = memref_d.load(m_ir, [arith.addi(bn3, c2_idx)])
                        cam12_vals = [
                            math_d.fma(
                                vtx,
                                cmx,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        p00,
                                        cs00,
                                        math_d.fma(p10, cs01, arith.mulf(p20, cs02)),
                                    ),
                                ),
                            ),
                            math_d.fma(
                                vtx,
                                cmy,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        p00,
                                        cs01,
                                        math_d.fma(p10, cs11, arith.mulf(p20, cs12)),
                                    ),
                                ),
                            ),
                            math_d.fma(
                                vtx,
                                cmz,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        p00,
                                        cs02,
                                        math_d.fma(p10, cs12, arith.mulf(p20, cs22)),
                                    ),
                                ),
                            ),
                            vtx,
                            math_d.fma(
                                vty,
                                cmx,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        p01,
                                        cs00,
                                        math_d.fma(p11, cs01, arith.mulf(p21, cs02)),
                                    ),
                                ),
                            ),
                            math_d.fma(
                                vty,
                                cmy,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        p01,
                                        cs01,
                                        math_d.fma(p11, cs11, arith.mulf(p21, cs12)),
                                    ),
                                ),
                            ),
                            math_d.fma(
                                vty,
                                cmz,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        p01,
                                        cs02,
                                        math_d.fma(p11, cs12, arith.mulf(p21, cs22)),
                                    ),
                                ),
                            ),
                            vty,
                            math_d.fma(
                                vtz,
                                cmx,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        p02,
                                        cs00,
                                        math_d.fma(p12, cs01, arith.mulf(p22, cs02)),
                                    ),
                                ),
                            ),
                            math_d.fma(
                                vtz,
                                cmy,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        p02,
                                        cs01,
                                        math_d.fma(p12, cs11, arith.mulf(p22, cs12)),
                                    ),
                                ),
                            ),
                            math_d.fma(
                                vtz,
                                cmz,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        p02,
                                        cs02,
                                        math_d.fma(p12, cs12, arith.mulf(p22, cs22)),
                                    ),
                                ),
                            ),
                            vtz,
                        ]
                        if is_packed:
                            assert gvm_ir is not None
                            eb_i32 = arith.muli(elem_i32, arith.constant(i32, 12))
                            for ki in range(12):
                                slot_ki = (
                                    eb_i32
                                    if ki == 0
                                    else arith.addi(eb_i32, arith.constant(i32, ki))
                                )
                                memref_d.store(
                                    cam12_vals[ki], gvm_ir, [arith.index_cast(idx_ty, slot_ki)]
                                )
                            scf.yield_([])
                        else:
                            scf.yield_(cam12_vals)
                    elif fuse_adam:
                        scf.yield_([gqw, gqx, gqy, gqz, gsx, gsy, gsz])
                    else:
                        scf.yield_([])
                if single_cam or use_smem_cam:
                    with contextlib.ExitStack() as zero_stack:
                        zero_stack.enter_context(ir.InsertionPoint(if_act.else_block))
                        zero_stack.callback(scf.yield_, [c0_f] * len(act_tys))
                        if single_cam:
                            if fuse_comp_opa and not fuse_adam:
                                assert gop_ir is not None
                                # Always zero unaliased opacity grad (even invisible rows for opacity_reg).
                                memref_d.store(c0_f, gop_ir, [bn_i])
                            if visible_only:
                                # Visible rows with zero cotangents still need explicit zeros:
                                # SelectiveAdam can update them from historical moments.
                                if_zero = scf.IfOp(vis)
                                zero_stack.enter_context(ir.InsertionPoint(if_zero.then_block))
                                zero_stack.callback(scf.yield_, [])
                            bn3 = arith.muli(bn_i, c3_idx)
                            memref_d.store(c0_f, gm_ir, [bn3])
                            memref_d.store(c0_f, gm_ir, [arith.addi(bn3, c1_idx)])
                            memref_d.store(c0_f, gm_ir, [arith.addi(bn3, c2_idx)])
                            if use_covars:
                                assert gcov_ir is not None
                                bn6 = arith.muli(bn_i, arith.constant(idx_ty, 6))
                                for ki in range(6):
                                    memref_d.store(
                                        c0_f,
                                        gcov_ir,
                                        [
                                            bn6
                                            if ki == 0
                                            else arith.addi(bn6, arith.constant(idx_ty, ki))
                                        ],
                                    )
                            elif not fuse_adam:
                                assert gs_ir is not None and gq_ir is not None
                                memref_d.store(c0_f, gs_ir, [bn3])
                                memref_d.store(c0_f, gs_ir, [arith.addi(bn3, c1_idx)])
                                memref_d.store(c0_f, gs_ir, [arith.addi(bn3, c2_idx)])
                                bn4_i64 = arith.muli(
                                    arith.extsi(i64, bn_i32), arith.constant(i64, 4)
                                )
                                _ptx_st_global_v4_f32(c0_f, c0_f, c0_f, c0_f, gq_ir, bn4_i64)
                if fuse_adam:
                    from ._adam_common import _mlir_adam_elem
                    from .selective_adam import _mlir_adam_vec

                    coeffs = tuple(
                        arith.constant(f32, x) for x in (b1, 1.0 - b1, b2, 1.0 - b2, eps)
                    )
                    grads = tuple(if_act.results)

                    def _emit_scales_adam() -> None:
                        lr_s = memref_d.load(lr_ir, [c1_idx])
                        bn3 = arith.muli(bn_i, c3_idx)
                        for i, g in enumerate(grads[4:]):
                            idx = arith.addi(bn3, arith.constant(idx_ty, i))
                            if s_reg_c is not None:
                                log_s = memref_d.load(s_ir, [idx])
                                gv_s = arith.mulf(arith.addf(g, s_reg_c), math_d.exp(log_s))
                                _mlir_adam_elem(
                                    s_ir,
                                    out_map["ms"],
                                    out_map["vs"],
                                    idx,
                                    gv_s,
                                    lr_s,
                                    *coeffs,
                                    pv_pre_val=log_s,
                                )
                            else:
                                _mlir_adam_elem(
                                    s_ir,
                                    out_map["ms"],
                                    out_map["vs"],
                                    idx,
                                    g,
                                    lr_s,
                                    *coeffs,
                                )

                    # Even zero cotangents can move visible rows via historical moments.
                    update = scf.IfOp(vis)
                    with ir.InsertionPoint(update.then_block):
                        bn4_i64 = arith.muli(arith.extsi(i64, bn_i32), arith.constant(i64, 4))
                        _mlir_adam_vec(
                            q_ir,
                            out_map["mq"],
                            out_map["vq"],
                            bn4_i64,
                            grads[:4],
                            memref_d.load(lr_ir, [c2_idx]),
                            *coeffs,
                        )
                        scf.yield_([])
                    if scale_reg > 0.0:
                        # Scale regularization updates every active row (in_b checks elem_i32 < n_act).
                        _emit_scales_adam()
                    else:
                        update_s = scf.IfOp(vis)
                        with ir.InsertionPoint(update_s.then_block):
                            _emit_scales_adam()
                            scf.yield_([])
                scf.yield_(list(if_act.results) if use_smem_cam else [])
            if use_smem_cam:
                with ir.InsertionPoint(if_in.else_block):
                    scf.yield_([c0_f] * 12)
                assert s_cam_ir is not None and gvm_ir is not None
                level: list[ir.Value] = list(if_in.results) + [c0_f] * 4
                for step in range(5):
                    bit = 4 - step
                    delta = 1 << bit
                    if step < 4:
                        half = len(level) // 2
                        shifted = (
                            lane_i32
                            if bit == 0
                            else arith.shrui(lane_i32, arith.constant(i32, bit))
                        )
                        upper = arith.cmpi(
                            arith.CmpIPredicate.ne, arith.andi(shifted, c1_i32), c0_i32
                        )
                        merged: list[ir.Value] = []
                        for j in range(half):
                            a_v, b_v = level[j], level[j + half]
                            keep = arith.select(upper, b_v, a_v)
                            send = arith.select(upper, a_v, b_v)
                            merged.append(arith.addf(keep, _shfl_bfly(send, delta)))
                        level = merged
                    else:
                        level = [arith.addf(level[0], _shfl_bfly(level[0], delta))]
                k_i32 = arith.shrui(lane_i32, c1_i32)
                do_st = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.eq, arith.andi(lane_i32, c1_i32), c0_i32),
                    arith.cmpi(arith.CmpIPredicate.slt, k_i32, arith.constant(i32, 12)),
                )
                if_st = scf.IfOp(do_st)
                with ir.InsertionPoint(if_st.then_block):
                    s_off = arith.addi(
                        arith.muli(arith.index_cast(idx_ty, warp_i32), arith.constant(idx_ty, 12)),
                        arith.index_cast(idx_ty, k_i32),
                    )
                    memref_d.store(level[0], s_cam_ir, [s_off])
                    scf.yield_([])
                gpu_d.barrier()
                if_fl = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, 12))
                )
                with ir.InsertionPoint(if_fl.then_block):
                    acc = memref_d.load(s_cam_ir, [tid])
                    for w in range(1, 8):
                        acc = arith.addf(
                            acc,
                            memref_d.load(
                                s_cam_ir, [arith.addi(arith.constant(idx_ty, w * 12), tid)]
                            ),
                        )
                    slot = arith.addi(arith.muli(bc_grid, arith.constant(i32, nb_count)), nb)
                    slot_k = arith.addi(arith.muli(slot, arith.constant(i32, 12)), tid_i32)
                    memref_d.store(acc, gvm_ir, [arith.index_cast(idx_ty, slot_k)])
                    scf.yield_([])

        _run_bwd(*ro_refs, *out_refs, *s_cam_refs, bc_arg, nb_arg)

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for _, sz in out_specs),
        grid=(1, cdiv(nnz, block)) if is_packed else (B * C, cdiv(N, block)),
        input_output_aliases=aliases,
        scratch_types=(plgpu.SMEM((8 * 12,), jnp.float32),) if use_smem_cam else (),
        num_threads=2,
        uninit_outputs=True,
        pdl_wait=True,
        pdl_launch=True,
    )(*ro_args, *state_inputs)
    res_t = tuple(res) if isinstance(res, (tuple, list)) else (res,)
    if fuse_adam:
        return res_t
    out_vals = {name: arr for (name, _), arr in zip(out_specs, res_t, strict=True)}
    z1 = jnp.zeros((1,), dtype=jnp.float32)
    gvm = out_vals.get("gvm", z1)
    if compute_cam_grad:
        if is_packed:
            # Entries of one camera are not contiguous in general: add each camera's slots.
            part = gvm.reshape(-1, 12)[:nnz]
            if nnz == 0:
                gvm = jnp.zeros((bc_count, 12), jnp.float32)
            elif bc_count == 1:
                gvm = _fixed_order_sum(part, axis=0)[None]
            else:
                cam = (b_ids_a * C + c_ids_a).astype(jnp.int32)[:nnz]
                gvm = jnp.stack(
                    [
                        _fixed_order_sum(jnp.where((cam == c)[:, None], part, 0.0), axis=0)
                        for c in range(bc_count)
                    ]
                )
        else:
            gvm = _fixed_order_sum(gvm.reshape(bc_count, nb_count, 12), axis=1)
        gvm = jnp.pad(gvm, ((0, 0), (0, 4))).reshape(-1)  # [B * C, 16], as before
    if fuse_comp_opa:
        return (
            out_vals["gm"],
            out_vals.get("gq", z1),
            out_vals.get("gs", z1),
            out_vals.get("gcov", z1),
            gvm,
            out_vals["gop"],
        )
    return (
        out_vals["gm"],
        out_vals.get("gq", z1),
        out_vals.get("gs", z1),
        out_vals.get("gcov", z1),
        gvm,
    )
