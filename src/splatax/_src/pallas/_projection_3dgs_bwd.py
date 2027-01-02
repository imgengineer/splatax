# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU 3DGS backward projection and fused Adam kernels."""

from __future__ import annotations

import contextlib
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

from ..constants import MIN_COMPENSATION
from ..numerics import _fixed_order_sum
from ._adam_common import _mlir_update_gaussian
from ._mgpu import mgpu_call, mgpu_program_id, mgpu_zero_buffers
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, _extract_splat, inline_mgpu
from ._mlir_math import _mlir_quat_to_rot_unit as _mlir_quat_to_rot
from ._ptx import (
    _emit_atomic_add_elem,
    _mlir_sigmoid,
    _ptx_abs,
    _ptx_ld_global_v2_f32,
    _ptx_ld_global_v4_f32,
    _ptx_rcp_approx,
    _ptx_rsqrt_approx,
    _ptx_st_global_v4_f32,
    _shfl_bfly,
)
from ._rasterize_3dgs_fused_bwd import _mlir_load_numbers


def _rcp_nr(x: ir.Value) -> ir.Value:
    """Inline 1-step Newton-Raphson refined reciprocal (~0.5 ULP, zero ABI CALL slowpath)."""
    y = _ptx_rcp_approx(x)
    return math_d.fma(math_d.fma(arith.negf(x), y, arith.constant(ir.F32Type.get(), 1.0)), y, y)


def _proj_3dgs_bwd_pallas(
    means_1d: Array,
    quats_1d: Array,
    scales_1d: Array,
    covars_1d: Array,
    vm_1d: Array,
    k_1d: Array,
    radii_1d: Array | None,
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
    has_m2d_grad: bool = True,
    has_dep_grad: bool = True,
    has_con_grad: bool = True,
    has_cmp_grad: bool = True,
    visible_only: bool = False,
    fuse_activations: bool = False,
    adam: tuple[tuple[Array, ...], Array, Array, Array, float, float, float] | None = None,
    opa_1d: Array | None = None,
    scale_reg: float = 0.0,
    vis_words_1d: Array | None = None,
    grad_rows: Array | None = None,
    needs_screen_grad: bool = False,
):
    # With ``adam = (moments, lrs, n_active, rounding_seed, b1, b2, eps)``, the kernel updates the
    # quaternions, scales and means itself, with the sum of the gradients from all cameras.
    # ``moments`` are the first and second ones of each.
    # ``grad_rows``, those of ``GaussianGradients``, then replace the four cotangents. With
    # ``needs_screen_grad``, the gradients of the 2D means take the place of their first two
    # numbers, and the rows are the last output.
    # ``vis_words_1d`` (the projection's visibility words: bit ``n % 32`` of word
    # ``bc * ceil(N / 32) + n // 32``) replaces the radii read.
    vis_words = vis_words_1d is not None
    bn_count = max(B * N, 1)
    bc_count = max(B * C, 1)
    single_cam = C == 1
    block = 256
    nb_count = cdiv(N, block)  # blocks per camera

    out_specs: list[tuple[str, int]] = [("gm", bn_count * 3)]
    if use_covars:
        out_specs.append(("gcov", bn_count * 6))
    else:
        out_specs.append(("gq", bn_count * 4))
        out_specs.append(("gs", bn_count * 3))
    if compute_cam_grad:
        # Camera gradients are summed over all Gaussians. Each block writes its 12 terms to a
        # slot of its own, and the slots are added in a fixed order after the kernel, so the
        # result does not depend on scheduling as atomic adds would.
        out_specs.append(("gvm", bc_count * nb_count * 12))

    fuse_adam = adam is not None
    moment_types: dict[str, Any] = {}
    has_rows = grad_rows is not None
    row_size = 0 if grad_rows is None else grad_rows.size // (bn_count * C)
    # The kernel with ``adam`` leaves the gradient of the opacities to the end of the step.
    fuse_comp_opa = bool(calc_comp and fuse_activations and has_cmp_grad and adam is None)
    if fuse_comp_opa:
        assert opa_1d is not None and single_cam
        out_specs.append(("gop", bn_count))
    opa_inputs = (opa_1d,) if fuse_comp_opa else ()
    if adam is not None:
        assert B == 1 and visible_only and fuse_activations
        assert not (compute_cam_grad or use_covars or is_ortho) and grad_rows is not None
        moments, lrs, n_active, rounding_seed, b1, b2, eps = adam
        names = ("mq", "vq", "ms", "vs", "mm", "vm")
        moment_types = dict(zip(names, (x.dtype for x in moments), strict=True))
        out_specs.extend((name, int(x.size)) for name, x in zip(names, moments, strict=True))
        # One thread owns each row. Read the aliased parameters only via the RW refs. The new means
        # take the place of their gradient.
        state_inputs: tuple[Array, ...] = (
            means_1d,
            quats_1d,
            scales_1d,
            *(x.reshape(-1) for x in moments),
        )
        means_1d = quats_1d = scales_1d = jnp.zeros((1,), jnp.float32)
        adam_inputs: tuple[Array, ...] = (lrs, n_active, rounding_seed)
        if needs_screen_grad:
            out_specs.append(("rows", int(grad_rows.size)))
            state_inputs += (grad_rows.reshape(-1),)
        else:
            adam_inputs += (grad_rows.reshape(-1),)
        alias_indices = list(range(len(out_specs)))
    else:
        adam_inputs = ()
        # Non-empty grids unconditionally overwrite every CTA's 12 gvm slots.
        gvm_needs_zero = B * C == 0 or N == 0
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
        comps_1d,
        v_m2d_1d,
        v_dep_1d,
        v_con_1d,
        v_cmp_1d,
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

        @inline_mgpu(arg_types=arg_types, return_type=())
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
                cmp_ir,
                vm2d_ir,
                vdep_ir,
                vcon_ir,
                vcmp_ir,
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
                lr_ir, active_ir, seed_ir = adam_refs[:3]
                rows_ir = out_map.get("rows", adam_refs[-1])
                q_ir, s_ir, m_ir = gq_ir, gs_ir, gm_ir
            gcov_ir = out_map.get("gcov")
            gvm_ir = out_map.get("gvm")
            s_cam_ir = ir_args[n_ro + n_out] if compute_cam_grad else None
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
            in_b = arith.cmpi(arith.CmpIPredicate.slt, elem_i32, arith.constant(i32, N))

            s_reg_c: ir.Value | None = None
            if fuse_adam:
                n_act = memref_d.load(active_ir, [arith.constant(idx_ty, 0)])
                seed = memref_d.load(seed_ir, [arith.constant(idx_ty, 0)])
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
                inv_fx_ = _rcp_nr(fx_)
                inv_fy_ = _rcp_nr(fy_)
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

            def _dot(a, b):
                return math_d.fma(a[0], b[0], math_d.fma(a[1], b[1], arith.mulf(a[2], b[2])))

            def _scaled(a, b):
                return [arith.mulf(x, y) for x, y in zip(a, b, strict=True)]

            def _combined(x, a, y, b):
                """``x * a + y * b`` for the vectors ``a`` and ``b``."""
                return [math_d.fma(x, p, arith.mulf(y, q)) for p, q in zip(a, b, strict=True)]

            # Keep only R (9) + fx, fy (2) hoisted; load t (3) & frustum limits (4) locally to stay <=64 regs.
            loops_cameras = fuse_adam and not single_cam
            u_cam = None if loops_cameras else _load_cam_rot_f(bc_grid)

            cam_res_tys = [f32] * 12 if compute_cam_grad else []
            if_in = scf.IfOp(in_b, cam_res_tys, has_else=compute_cam_grad)
            with ir.InsertionPoint(if_in.then_block):
                bc = bc_grid
                per_camera = contextlib.ExitStack()
                if loops_cameras:
                    # Whether a camera has seen the Gaussian, and the sums of its gradients
                    loop = scf.ForOp(c0_i32, arith.constant(i32, C), c1_i32, [c0_i1, *[c0_f] * 10])
                    per_camera.enter_context(ir.InsertionPoint(loop.body))
                    bc = loop.induction_variable
                n_i32 = elem_i32
                b_idx = arith.divui(bc, arith.constant(i32, C))
                idx_i32 = arith.addi(arith.muli(bc, arith.constant(i32, N)), n_i32)
                bn_i32 = arith.addi(arith.muli(b_idx, arith.constant(i32, N)), n_i32)
                idx_i = arith.index_cast(idx_ty, idx_i32)
                bn_i = arith.index_cast(idx_ty, bn_i32)
                if vis_words:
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
                    if has_rows:
                        # Half of the sums of v dx^2 and v dx dy, ... are the gradient of the conic.
                        vu, vv, vc0, vc1, vc2, *more = _mlir_load_numbers(
                            rows_ir, idx_i32, row_size, range(6 if eff_cmp else 5)
                        )
                        vc0, vc1, vc2 = (arith.mulf(c05_f, x) for x in (vc0, vc1, vc2))
                    elif has_con_grad:
                        idx3 = arith.muli(idx_i, c3_idx)
                        vc0 = memref_d.load(vcon_ir, [idx3])
                        vc1 = arith.mulf(c05_f, memref_d.load(vcon_ir, [arith.addi(idx3, c1_idx)]))
                        vc2 = memref_d.load(vcon_ir, [arith.addi(idx3, c2_idx)])
                    else:
                        vc0 = vc1 = vc2 = c0_f
                    if has_m2d_grad and not has_rows:
                        idx2_i64 = arith.shli(arith.extsi(i64, idx_i32), arith.constant(i64, 1))
                        vu, vv = _ptx_ld_global_v2_f32(vm2d_ir, idx2_i64)
                    elif not has_rows:
                        vu = vv = c0_f
                    vtz_in = memref_d.load(vdep_ir, [idx_i]) if has_dep_grad else c0_f
                    v_comp = c0_f
                    if eff_cmp:
                        v_comp = more[0] if has_rows else memref_d.load(vcmp_ir, [idx_i])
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
                    scf.yield_([has_g, vc0, vc1, vc2, vu, vv, vtz_in, v_comp])
                with ir.InsertionPoint(if_vis.else_block):
                    scf.yield_([c0_i1, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f])

                act, vc0, vc1, vc2, vu, vv, vtz_in, v_comp = if_vis.results
                # Return the ten gradients in registers to a common Adam epilogue, and with
                # ``needs_screen_grad`` also that of the 2D mean.
                act_tys = [f32] * (10 + 2 * needs_screen_grad) if fuse_adam else cam_res_tys
                has_else = single_cam or fuse_adam or compute_cam_grad
                if_act = scf.IfOp(act, act_tys, has_else=has_else)
                with ir.InsertionPoint(if_act.then_block):
                    camera = _load_cam_rot_f(bc) if u_cam is None else u_cam
                    R00, R01, R02, R10, R11, R12, R20, R21, R22, fx, fy = camera
                    rot = (camera[:3], camera[3:6], camera[6:9])
                    t0, t1, t2 = _load_cam_t(bc)

                    bn3 = arith.muli(bn_i, c3_idx)
                    mx = memref_d.load(m_ir, [bn3])
                    my = memref_d.load(m_ir, [arith.addi(bn3, c1_idx)])
                    mz = memref_d.load(m_ir, [arith.addi(bn3, c2_idx)])
                    tx = math_d.fma(R00, mx, math_d.fma(R01, my, math_d.fma(R02, mz, t0)))
                    ty = math_d.fma(R10, mx, math_d.fma(R11, my, math_d.fma(R12, mz, t1)))
                    tz = math_d.fma(R20, mx, math_d.fma(R21, my, math_d.fma(R22, mz, t2)))
                    del t0, t1, t2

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
                        rz = _rcp_nr(safe_tz)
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

                    # cov2d = K @ covar @ K^T with K = J @ R, computed like in the forward kernel.
                    k = [_combined(j00, rot[0], j02, rot[2]), _combined(j11, rot[1], j12, rot[2])]
                    if use_covars:
                        bn6 = arith.muli(bn_i, arith.constant(idx_ty, 6))
                        s00, s01, s02, s11, s12, s22 = (
                            memref_d.load(cov_ir, [arith.addi(bn6, arith.constant(idx_ty, i))])
                            for i in range(6)
                        )
                        covar = ((s00, s01, s02), (s01, s11, s12), (s02, s12, s22))
                        k_covar = [[_dot(row, col) for col in covar] for row in k]
                        left, right = k_covar, k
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
                        w, x, y, z = (arith.mulf(a, q_inv) for a in (qw, qx, qy, qz))
                        q = _mlir_quat_to_rot(w, x, y, z, c1_f, c2_f, cm2_f)
                        sizes = [
                            memref_d.load(s_ir, [arith.addi(bn3, arith.constant(idx_ty, i))])
                            for i in range(3)
                        ]
                        if fuse_activations:
                            sizes = [math_d.exp(a) for a in sizes]
                        # The rows of K in the coordinate system of the axes of each Gaussian.
                        k_axes = [[_dot(row, q[i::3]) for i in range(3)] for row in k]
                        left = right = [_scaled(row, sizes) for row in k_axes]
                    v00, v01, v11 = (_dot(left[i], right[j]) for i, j in ((0, 0), (0, 1), (1, 1)))

                    c_eps2d = arith.constant(f32, float(eps2d))
                    c00_b, c11_b = arith.addf(v00, c_eps2d), arith.addf(v11, c_eps2d)
                    det_b = math_d.fma(c00_b, c11_b, arith.negf(arith.mulf(v01, v01)))
                    v_cov2d_00 = v_cov2d_01 = v_cov2d_11 = c0_f
                    if has_con_grad:
                        # The gradient of cov2d is -C @ dC @ C with C = cov2d^-1, the conic.
                        det_ok = arith.cmpf(arith.CmpFPredicate.OGT, det_b, c0_f)
                        inv_det = arith.select(
                            det_ok, arith.divf(c1_f, arith.select(det_ok, det_b, c1_f)), c0_f
                        )
                        c0 = arith.mulf(c11_b, inv_det)
                        c1 = arith.negf(arith.mulf(v01, inv_det))
                        c2 = arith.mulf(c00_b, inv_det)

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
                        v_cov2d_00 = arith.negf(_conic_dot(t00, c0, t01, c1))
                        v_cov2d_01 = arith.negf(_conic_dot(t00, c1, t01, c2))
                        v_cov2d_11 = arith.negf(_conic_dot(t10, c1, t11, c2))
                    if has_rows:
                        # The gradient of the 2D mean is the conic times the sums of v dx and v dy.
                        vu, vv = (
                            math_d.fma(c0, vu, arith.mulf(c1, vv)),
                            math_d.fma(c1, vu, arith.mulf(c2, vv)),
                        )

                    if calc_comp and has_cmp_grad:
                        det_o = math_d.fma(v00, v11, arith.negf(arith.mulf(v01, v01)))
                        c_de = arith.constant(f32, 1e-12)
                        safe_db = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, det_b, c_de), det_b, c_de
                        )
                        ratio = arith.divf(det_o, safe_db)
                        c_mc2 = arith.constant(f32, float(MIN_COMPENSATION * MIN_COMPENSATION))
                        if fuse_comp_opa or has_rows:
                            comp_v = math_d.sqrt(
                                arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, ratio, c_mc2), ratio, c_mc2
                                )
                            )
                        if has_rows:
                            # The sum of v is the negative gradient times the compensated opacity.
                            v_comp_eff = arith.negf(arith.divf(v_comp, comp_v))
                        elif fuse_comp_opa:
                            assert opa_ir is not None and gop_ir is not None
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
                            cmp_ok, _rcp_nr(arith.select(cmp_ok, det_b, c1_f)), c0_f
                        )
                        v_do = arith.mulf(v_ratio, inv_db)
                        v_db = arith.negf(
                            arith.mulf(arith.mulf(v_ratio, det_o), arith.mulf(inv_db, inv_db))
                        )
                        v_cov2d_00 = math_d.fma(v_db, c11_b, math_d.fma(v_do, v11, v_cov2d_00))
                        v_cov2d_11 = math_d.fma(v_db, c00_b, math_d.fma(v_do, v00, v_cov2d_11))
                        v_cov2d_01 = math_d.fma(arith.negf(arith.addf(v_do, v_db)), v01, v_cov2d_01)

                    # The gradient of K is 2 V @ K @ covar with V, that of cov2d.
                    def _times_v(rows):
                        return [
                            _combined(v_cov2d_00, rows[0], v_cov2d_01, rows[1]),
                            _combined(v_cov2d_01, rows[0], v_cov2d_11, rows[1]),
                        ]

                    if use_covars:
                        v_k = _times_v(k_covar)
                    else:
                        v_axes = _times_v(k_axes)
                        squares = _scaled(sizes, sizes)
                        v_k = [
                            [_dot(_scaled(row, squares), q[3 * j : 3 * j + 3]) for j in range(3)]
                            for row in v_axes
                        ]
                    vj00, vj02, vj11, vj12 = (
                        arith.mulf(c2_f, _dot(v_k[i], rot[j]))
                        for i, j in ((0, 0), (0, 2), (1, 1), (1, 2))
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
                    if single_cam and not fuse_adam:
                        memref_d.store(vmx, gm_ir, [bn3])
                        memref_d.store(vmy, gm_ir, [arith.addi(bn3, c1_idx)])
                        memref_d.store(vmz, gm_ir, [arith.addi(bn3, c2_idx)])
                    elif not fuse_adam:
                        bn3_i32 = arith.muli(bn_i32, arith.constant(i32, 3))
                        _emit_atomic_add_elem(gm_ir, bn3_i32, vmx, True)
                        _emit_atomic_add_elem(gm_ir, arith.addi(bn3_i32, c1_i32), vmy, True)
                        _emit_atomic_add_elem(
                            gm_ir, arith.addi(bn3_i32, arith.constant(i32, 2)), vmz, True
                        )

                    if use_covars:
                        assert gcov_ir is not None
                        v_rows = _times_v(k)
                        gcv = [
                            math_d.fma(k[0][i], v_rows[0][j], arith.mulf(k[1][i], v_rows[1][j]))
                            for i in range(3)
                            for j in range(i, 3)
                        ]
                        for i in (1, 2, 4):
                            gcv[i] = arith.mulf(c2_f, gcv[i])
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

                        def _of_axes(i: int, j: int) -> ir.Value:
                            """Twice the gradient of the covariance along the axes i and j."""
                            v = arith.mulf(k_axes[1][i], v_axes[1][j])
                            return arith.mulf(c2_f, math_d.fma(k_axes[0][i], v_axes[0][j], v))

                        gs = [arith.mulf(_of_axes(i, i), sizes[i]) for i in range(3)]
                        if fuse_adam and s_reg_c is None:
                            gs = _scaled(gs, sizes)  # of the logarithms
                        gsx, gsy, gsz = gs
                        # A small turn t about the axes of a Gaussian changes its quaternion q by
                        # q * (0, t / 2). It has no effect, and no gradient, for axes of equal size.
                        tx_a, ty_a, tz_a = (
                            arith.mulf(
                                _of_axes(i, j),
                                arith.mulf(
                                    arith.subf(sizes[i], sizes[j]), arith.addf(sizes[i], sizes[j])
                                ),
                            )
                            for i, j in ((1, 2), (2, 0), (0, 1))
                        )
                        q_scale = arith.mulf(c2_f, q_inv)
                        gqw, gqx, gqy, gqz = (
                            arith.mulf(q_scale, g)
                            for g in (
                                arith.negf(_dot((x, y, z), (tx_a, ty_a, tz_a))),
                                _dot((w, y, arith.negf(z)), (tx_a, tz_a, ty_a)),
                                _dot((w, z, arith.negf(x)), (ty_a, tx_a, tz_a)),
                                _dot((w, x, arith.negf(y)), (tz_a, ty_a, tx_a)),
                            )
                        )

                        if single_cam and not fuse_adam:
                            memref_d.store(gsx, gs_ir, [bn3])
                            memref_d.store(gsy, gs_ir, [arith.addi(bn3, c1_idx)])
                            memref_d.store(gsz, gs_ir, [arith.addi(bn3, c2_idx)])
                            bn4_i64 = arith.muli(arith.extsi(i64, bn_i32), arith.constant(i64, 4))
                            _ptx_st_global_v4_f32(gqw, gqx, gqy, gqz, gq_ir, bn4_i64)
                        elif not fuse_adam:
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
                        # That of R is J^T times the gradient of K, and the points add theirs.
                        v_r = [
                            [arith.mulf(j00, a) for a in v_k[0]],
                            [arith.mulf(j11, a) for a in v_k[1]],
                            _combined(j02, v_k[0], j12, v_k[1]),
                        ]
                        cam12_vals = []
                        for row, vt in zip(v_r, (vtx, vty, vtz), strict=True):
                            cam12_vals += [*_combined(vt, (mx, my, mz), c2_f, row), vt]
                        scf.yield_(cam12_vals)
                    elif fuse_adam:
                        screen = [vu, vv] if needs_screen_grad else []
                        scf.yield_([gqw, gqx, gqy, gqz, gsx, gsy, gsz, vmx, vmy, vmz, *screen])
                    else:
                        scf.yield_([])
                if has_else:
                    with contextlib.ExitStack() as zero_stack:
                        zero_stack.enter_context(ir.InsertionPoint(if_act.else_block))
                        zero_stack.callback(scf.yield_, [c0_f] * len(act_tys))
                        if single_cam and not fuse_adam:
                            if fuse_comp_opa:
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
                            else:
                                assert gs_ir is not None and gq_ir is not None
                                memref_d.store(c0_f, gs_ir, [bn3])
                                memref_d.store(c0_f, gs_ir, [arith.addi(bn3, c1_idx)])
                                memref_d.store(c0_f, gs_ir, [arith.addi(bn3, c2_idx)])
                                bn4_i64 = arith.muli(
                                    arith.extsi(i64, bn_i32), arith.constant(i64, 4)
                                )
                                _ptx_st_global_v4_f32(c0_f, c0_f, c0_f, c0_f, gq_ir, bn4_i64)

                def store_screen_grad() -> None:
                    # Even if it is zero, because integers can have been in the rows.
                    if_seen = scf.IfOp(vis)
                    with ir.InsertionPoint(if_seen.then_block):
                        at = arith.muli(idx_i, arith.constant(idx_ty, row_size))
                        for i, x in enumerate(if_act.results[10:]):
                            memref_d.store(x, rows_ir, [arith.addi(at, arith.constant(idx_ty, i))])
                        scf.yield_([])

                is_seen, gradients = vis, if_act.results[:10]
                if loops_cameras:
                    if needs_screen_grad:
                        store_screen_grad()
                    was_seen, *sums = loop.inner_iter_args
                    sums = [arith.addf(a, b) for a, b in zip(sums, gradients, strict=True)]
                    scf.yield_([arith.ori(was_seen, vis), *sums])
                    per_camera.close()
                    is_seen, *gradients = loop.results
                if fuse_adam:
                    _mlir_update_gaussian(
                        {
                            "quats": (q_ir, out_map["mq"], out_map["vq"]),
                            "scales": (s_ir, out_map["ms"], out_map["vs"]),
                            "means": (m_ir, out_map["mm"], out_map["vm"]),
                        },
                        elem_i32,
                        tuple(gradients),
                        is_seen,
                        lr_ir,
                        *(arith.constant(f32, x) for x in (b1, 1.0 - b1, b2, 1.0 - b2, eps)),
                        seed=seed,
                        # Every row before ``n_act`` has a gradient from the regularization.
                        scale_reg=s_reg_c,
                    )
                    if needs_screen_grad and not loops_cameras:
                        store_screen_grad()
                scf.yield_(list(if_act.results) if compute_cam_grad else [])
            if compute_cam_grad:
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
        out_shape=tuple(
            jax.ShapeDtypeStruct((sz,), moment_types.get(name, jnp.float32))
            for name, sz in out_specs
        ),
        grid=(1 if fuse_adam else B * C, cdiv(N, block)),
        input_output_aliases=aliases,
        scratch_types=(plgpu.SMEM((8 * 12,), jnp.float32),) if compute_cam_grad else (),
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
