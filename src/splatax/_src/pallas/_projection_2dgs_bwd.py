# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU 2DGS backward projection kernel."""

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

from ._adam_common import _mlir_update_gaussian
from ._mgpu import mgpu_call, mgpu_program_id, mgpu_zero_buffers
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, _extract_splat, inline_mgpu
from ._ptx import (
    _emit_atomic_add_elem,
    _ptx_abs,
    _ptx_ld_global_v2_f32,
    _ptx_ld_global_v4_f32,
    _ptx_rcp_rn,
    _ptx_rsqrt_approx,
    _ptx_st_global_v2_f32,
    _ptx_st_global_v4_f32,
    _shfl_bfly,
)
from ._rasterize_2dgs_aux import _mlir_reference_point
from ._rasterize_2dgs_fused_bwd import gradient_row


def _proj_2dgs_bwd_pallas(
    m_f: Array,
    q_f: Array,
    s_f: Array,
    vm_f: Array,
    k_f: Array,
    rad_f: Array,
    v_m2d_f: Array,
    v_dep_f: Array,
    v_rt_f: Array,
    v_nor_f: Array,
    *,
    B: int,
    C: int,
    N: int,
    compute_cam_grad: bool = True,
    has_m2d_grad: bool = True,
    has_dep_grad: bool = True,
    has_rt_grad: bool = True,
    has_nor_grad: bool = True,
    vis_words_1d: Array | None = None,
    visible_only: bool = False,
    fuse_activations: bool = False,
    adam: tuple[tuple[Array, ...], Array, Array, Array, float, float, float] | None = None,
    grad_rows: Array | None = None,
    size: tuple[int, int] = (0, 0),
    needs_screen_grad: bool = False,
    scale_reg: float = 0.0,
):
    """2DGS projection pullback to means, quaternions, scales (and optionally the viewmats).

    ``vis_words_1d`` (the projection's visibility words) replaces the radii read.
    ``visible_only`` (one camera) leaves the gradients of culled rows unwritten, for a consumer
    that reads only visible rows.
    With ``adam = (moments, lrs, n_active, rounding_seed, b1, b2, eps)`` (one camera,
    ``visible_only``, ``fuse_activations``), it updates the quaternions, scales, and means and their
    moments (first and second ones of each) in place instead of writing gradients. ``grad_rows``,
    those of ``SurfelGradients`` for an image with the width and height ``size``, then replace the
    four cotangents. With ``needs_screen_grad``, the last output has the gradients of the positions
    on the screen, as ``_from_gradient_rows``.
    """
    bn_count = max(B * N, 1)
    bc_count = max(B * C, 1)
    single_cam = C == 1
    use_words = vis_words_1d is not None
    visible_only = visible_only and single_cam
    if use_words:
        assert vis_words_1d is not None
        rad_f = vis_words_1d
    block = 128

    fuse_adam = adam is not None
    moment_types: dict[str, Any] = {}
    out_specs: list[tuple[str, int]] = [
        ("gm", bn_count * 3),
        ("gq", bn_count * 4),
        ("gs", bn_count * 3),
    ]
    if compute_cam_grad:
        out_specs.append(("gvm", bc_count * 16))
    if adam is not None:
        assert B == 1 and single_cam and visible_only and fuse_activations and not compute_cam_grad
        assert grad_rows is not None
        moments, lrs, n_active, rounding_seed, b1, b2, eps = adam
        names = ("mq", "vq", "ms", "vs", "mm", "vm")
        moment_types = dict(zip(names, (x.dtype for x in moments), strict=True))
        out_specs.extend((name, int(x.size)) for name, x in zip(names, moments, strict=True))
        # One thread owns each row. The new values take the place of the old ones, which are only
        # read via the RW refs.
        state_inputs: tuple[Array, ...] = (m_f, q_f, s_f, *(x.reshape(-1) for x in moments))
        alias_indices = list(range(len(out_specs)))
        m_f = q_f = s_f = jnp.zeros((1,), dtype=jnp.float32)
        if needs_screen_grad:
            out_specs.append(("screen", bn_count * 2))
        adam_inputs: tuple[Array, ...] = (lrs, n_active, rounding_seed, grad_rows)
    else:
        adam_inputs = ()
        # All blocks of a camera add to its gvm, and all cameras to the rows of the other outputs.
        alias_indices = [
            i for i, (name, _) in enumerate(out_specs) if name == "gvm" or not single_cam
        ]
        state_inputs = (
            mgpu_zero_buffers([out_specs[i][1] for i in alias_indices]) if alias_indices else ()
        )
    ro_args = (
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        rad_f,
        v_m2d_f,
        v_dep_f,
        v_rt_f,
        v_nor_f,
        *adam_inputs,
    )
    n_ro = len(ro_args)
    n_out = len(out_specs)
    n_state = len(state_inputs)
    aliases = {n_ro + k: out_i for k, out_i in enumerate(alias_indices)} if alias_indices else None

    aliased_out_set = set(alias_indices)

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_state : n_ro + n_state + n_out]
        s_cam_refs = k_args[n_ro + n_state + n_out :]
        bc_arg = mgpu_program_id(0)
        nb_arg = mgpu_program_id(1)
        out_arg_types = tuple(_REF_RW if i in aliased_out_set else _REF_WO for i in range(n_out))

        @inline_mgpu(
            arg_types=(
                *((_REF_RO,) * n_ro),
                *out_arg_types,
                *((_REF_RW,) * len(s_cam_refs)),
                plgpu.Layout.WG_SPLAT,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run_bwd_2dgs_proj(ctx, *ir_args):
            del ctx
            (
                m_ir,
                q_ir,
                s_ir,
                vm_ir,
                k_ir,
                rad_ir,
                vm2d_ir,
                vdep_ir,
                vrt_ir,
                vnor_ir,
                *adam_refs,
            ) = ir_args[:n_ro]
            o_irs = ir_args[n_ro : n_ro + n_out]
            out_map = {name: ref for (name, _), ref in zip(out_specs, o_irs, strict=True)}
            gm_ir, gq_ir, gs_ir = out_map["gm"], out_map["gq"], out_map["gs"]
            gvm_ir = out_map.get("gvm")
            if fuse_adam:
                lr_ir, active_ir, seed_ir, rows_ir = adam_refs
                m_ir, q_ir, s_ir = gm_ir, gq_ir, gs_ir
            scam_ir = ir_args[n_ro + n_out] if compute_cam_grad else None
            bc_blk = _extract_splat(ir_args[-2])
            nb_blk = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            c0_i1 = arith.constant(i1, 0)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c3_i32 = arith.constant(i32, 3)
            c4_i32 = arith.constant(i32, 4)
            c9_i32 = arith.constant(i32, 9)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c0_f = arith.constant(f32, 0.0)
            c1_f = arith.constant(f32, 1.0)
            cm1_f = arith.constant(f32, -1.0)
            c2_f = arith.constant(f32, 2.0)
            cm2_f = arith.constant(f32, -2.0)
            c_C = arith.constant(i32, C)
            c_N = arith.constant(i32, N)

            def _dot3(a0, a1, a2, b0, b1, b2):
                return math_d.fma(a0, b0, math_d.fma(a1, b1, arith.mulf(a2, b2)))

            n_i32 = arith.addi(arith.muli(nb_blk, arith.constant(i32, block)), tid_i32)
            if fuse_adam:
                n_act_v = memref_d.load(active_ir, [arith.constant(idx_ty, 0)])
                seed = memref_d.load(seed_ir, [arith.constant(idx_ty, 0)])
                n_lim = arith.minsi(n_act_v, c_N)
                s_reg_c = (
                    arith.mulf(
                        arith.constant(f32, float(scale_reg) / 3.0),
                        _ptx_rcp_rn(
                            arith.sitofp(f32, arith.maxsi(n_act_v, c1_i32)),
                        ),
                    )
                    if scale_reg > 0.0
                    else None
                )
            else:
                n_lim = c_N
                s_reg_c = None
            in_b = arith.cmpi(arith.CmpIPredicate.slt, n_i32, n_lim)
            bc_v = bc_blk
            b_idx = c0_i32 if B == 1 else arith.divui(bc_blk, c_C)
            idx_i32 = arith.addi(arith.muli(bc_blk, c_N), n_i32)
            bn_i32 = n_i32 if B == 1 else arith.addi(arith.muli(b_idx, c_N), n_i32)
            idx_v = arith.index_cast(idx_ty, idx_i32)
            if_chk = scf.IfOp(in_b, [i1], has_else=True)
            with ir.InsertionPoint(if_chk.then_block):
                if use_words:
                    w_idx = arith.addi(
                        arith.muli(bc_blk, arith.constant(i32, cdiv(N, 32))),
                        arith.shrui(n_i32, arith.constant(i32, 5)),
                    )
                    word = memref_d.load(rad_ir, [arith.index_cast(idx_ty, w_idx)])
                    bit = arith.andi(
                        arith.shrui(word, arith.andi(n_i32, arith.constant(i32, 31))),
                        c1_i32,
                    )
                    scf.yield_([arith.cmpi(arith.CmpIPredicate.ne, bit, c0_i32)])
                else:
                    r_b = arith.index_cast(idx_ty, arith.shli(idx_i32, c1_i32))
                    rx = memref_d.load(rad_ir, [r_b])
                    ry = memref_d.load(rad_ir, [arith.addi(r_b, c1_idx)])
                    scf.yield_(
                        [
                            arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                                arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                            )
                        ]
                    )
            with ir.InsertionPoint(if_chk.else_block):
                scf.yield_([c0_i1])
            act_v = if_chk.results[0]
            vis_row = act_v

            # Load cotangents first and skip occluded/zero-gradient surfels before heavy math.
            cot2_tys = [i1] + [f32] * 15
            if_c2 = scf.IfOp(act_v, cot2_tys, has_else=True)
            with ir.InsertionPoint(if_c2.then_block):
                if fuse_adam:
                    n_row = gradient_row(has_nor_grad)
                    row_c = arith.muli(arith.extsi(i64, n_i32), arith.constant(i64, n_row))
                    row = [
                        x
                        for j in range(0, n_row, 4)
                        for x in _ptx_ld_global_v4_f32(
                            rows_ir, arith.addi(row_c, arith.constant(i64, j))
                        )
                    ]
                    vMs_c = row[:9]
                elif has_rt_grad:
                    rb_c = arith.index_cast(idx_ty, arith.muli(idx_i32, c9_i32))
                    vMs_c = [
                        memref_d.load(
                            vrt_ir,
                            [rb_c if j == 0 else arith.addi(rb_c, arith.constant(idx_ty, j))],
                        )
                        for j in range(9)
                    ]
                else:
                    vMs_c = [c0_f] * 9
                if fuse_adam:
                    vmx_c, vmy_c = row[9:11]
                elif has_m2d_grad:
                    i2_c = arith.shli(arith.extsi(i64, idx_i32), arith.constant(i64, 1))
                    vmx_c, vmy_c = _ptx_ld_global_v2_f32(vm2d_ir, i2_c)
                else:
                    vmx_c = vmy_c = c0_f
                if not has_dep_grad:
                    vdep_c = c0_f
                else:
                    vdep_c = row[11] if fuse_adam else memref_d.load(vdep_ir, [idx_v])
                if fuse_adam and has_nor_grad:
                    vn0_c, vn1_c, vn2_c = row[12:15]
                elif has_nor_grad:
                    i3_c = arith.index_cast(idx_ty, arith.muli(idx_i32, c3_i32))
                    vn0_c = memref_d.load(vnor_ir, [i3_c])
                    vn1_c = memref_d.load(vnor_ir, [arith.addi(i3_c, c1_idx)])
                    vn2_c = memref_d.load(vnor_ir, [arith.addi(i3_c, c2_idx)])
                else:
                    vn0_c = vn1_c = vn2_c = c0_f
                cmag2 = c0_f
                if has_rt_grad:
                    for v_el in vMs_c:
                        cmag2 = arith.addf(cmag2, _ptx_abs(v_el))
                if has_m2d_grad:
                    cmag2 = arith.addf(cmag2, arith.addf(_ptx_abs(vmx_c), _ptx_abs(vmy_c)))
                if has_dep_grad:
                    cmag2 = arith.addf(cmag2, _ptx_abs(vdep_c))
                if has_nor_grad:
                    cmag2 = arith.addf(
                        cmag2,
                        arith.addf(_ptx_abs(vn0_c), arith.addf(_ptx_abs(vn1_c), _ptx_abs(vn2_c))),
                    )
                has_g2 = arith.cmpf(arith.CmpFPredicate.OGT, cmag2, c0_f)
                scf.yield_([has_g2, *vMs_c, vmx_c, vmy_c, vdep_c, vn0_c, vn1_c, vn2_c])
            with ir.InsertionPoint(if_c2.else_block):
                scf.yield_([c0_i1] + [c0_f] * 15)
            c2_res = list(if_c2.results)
            act_v = c2_res[0]
            vM00, vM01, vM02, vM10, vM11, vM12, vM20, vM21, vM22 = c2_res[1:10]
            vmx, vmy, vdep_in, vn0_in, vn1_in, vn2_in = c2_res[10:16]

            act_tys = [f32] * 12 if compute_cam_grad else ([f32] * 10 if fuse_adam else [])
            if_act = scf.IfOp(act_v, act_tys, has_else=(single_cam or compute_cam_grad))
            with ir.InsertionPoint(if_act.then_block):
                vb_i32 = arith.shli(bc_v, c4_i32)
                vb_idx = arith.index_cast(idx_ty, vb_i32)

                def _lvm(j: int) -> ir.Value:
                    return memref_d.load(
                        vm_ir, [vb_idx if j == 0 else arith.addi(vb_idx, arith.constant(idx_ty, j))]
                    )

                R00, R01, R02, t0 = _lvm(0), _lvm(1), _lvm(2), _lvm(3)
                R10, R11, R12, t1 = _lvm(4), _lvm(5), _lvm(6), _lvm(7)
                R20, R21, R22, t2 = _lvm(8), _lvm(9), _lvm(10), _lvm(11)

                bn3_i32 = arith.muli(bn_i32, c3_i32)
                bn3 = arith.index_cast(idx_ty, bn3_i32)
                mx = memref_d.load(m_ir, [bn3])
                my = memref_d.load(m_ir, [arith.addi(bn3, c1_idx)])
                mz = memref_d.load(m_ir, [arith.addi(bn3, c2_idx)])
                mc0 = math_d.fma(R00, mx, math_d.fma(R01, my, math_d.fma(R02, mz, t0)))
                mc1 = math_d.fma(R10, mx, math_d.fma(R11, my, math_d.fma(R12, mz, t1)))
                mc2 = math_d.fma(R20, mx, math_d.fma(R21, my, math_d.fma(R22, mz, t2)))

                q_off_i64 = arith.shli(arith.extsi(i64, bn_i32), arith.constant(i64, 2))
                qw, qx, qy, qz = _ptx_ld_global_v4_f32(q_ir, q_off_i64)
                qn2 = math_d.fma(qw, qw, math_d.fma(qx, qx, math_d.fma(qy, qy, arith.mulf(qz, qz))))
                c_eps = arith.constant(f32, 1e-12)
                q_inv = _ptx_rsqrt_approx(
                    arith.select(arith.cmpf(arith.CmpFPredicate.OGT, qn2, c_eps), qn2, c_eps)
                )
                w = arith.mulf(qw, q_inv)
                x = arith.mulf(qx, q_inv)
                y = arith.mulf(qy, q_inv)
                z = arith.mulf(qz, q_inv)
                rq00 = math_d.fma(cm2_f, math_d.fma(y, y, arith.mulf(z, z)), c1_f)
                rq01 = arith.mulf(c2_f, math_d.fma(x, y, arith.negf(arith.mulf(w, z))))
                rq02 = arith.mulf(c2_f, math_d.fma(x, z, arith.mulf(w, y)))
                rq10 = arith.mulf(c2_f, math_d.fma(x, y, arith.mulf(w, z)))
                rq11 = math_d.fma(cm2_f, math_d.fma(x, x, arith.mulf(z, z)), c1_f)
                rq12 = arith.mulf(c2_f, math_d.fma(y, z, arith.negf(arith.mulf(w, x))))
                rq20 = arith.mulf(c2_f, math_d.fma(x, z, arith.negf(arith.mulf(w, y))))
                rq21 = arith.mulf(c2_f, math_d.fma(y, z, arith.mulf(w, x)))
                rq22 = math_d.fma(cm2_f, math_d.fma(x, x, arith.mulf(y, y)), c1_f)

                sx = memref_d.load(s_ir, [bn3])
                sy = memref_d.load(s_ir, [arith.addi(bn3, c1_idx)])
                if fuse_activations:
                    sx = math_d.exp(sx)
                    sy = math_d.exp(sy)
                n0 = _dot3(R00, R01, R02, rq02, rq12, rq22)
                n1 = _dot3(R10, R11, R12, rq02, rq12, rq22)
                n2 = _dot3(R20, R21, R22, rq02, rq12, rq22)
                dot_view = arith.negf(_dot3(n0, n1, n2, mc0, mc1, mc2))
                sgn = arith.select(arith.cmpf(arith.CmpFPredicate.OLE, dot_view, c0_f), cm1_f, c1_f)

                kb = arith.index_cast(idx_ty, arith.muli(bc_v, c9_i32))

                def _lk(j: int) -> ir.Value:
                    return memref_d.load(
                        k_ir, [kb if j == 0 else arith.addi(kb, arith.constant(idx_ty, j))]
                    )

                k00, k01, k02 = _lk(0), _lk(1), _lk(2)
                k10, k11, k12 = _lk(3), _lk(4), _lk(5)
                k20, k21, k22 = _lk(6), _lk(7), _lk(8)

                # The ray transform and the 2D mean as in the forward projection.
                w0 = [arith.mulf(r, sx) for r in (rq00, rq10, rq20)]
                w1 = [arith.mulf(r, sy) for r in (rq01, rq11, rq21)]
                axis_u, axis_v = (
                    [_dot3(*row, *w) for row in ((R00, R01, R02), (R10, R11, R12), (R20, R21, R22))]
                    for w in (w0, w1)
                )
                columns = (axis_u, axis_v, (mc0, mc1, mc2))
                (M00, M01, M02), (M10, M11, M12), (M20, M21, M22) = (
                    [_dot3(*row, *column) for column in columns]
                    for row in ((k00, k01, k02), (k10, k11, k12), (k20, k21, k22))
                )

                d = math_d.fma(M20, M20, math_d.fma(M21, M21, arith.negf(arith.mulf(M22, M22))))
                d_ok = arith.cmpf(arith.CmpFPredicate.OGT, _ptx_abs(d), c_eps)
                inv_d = arith.select(d_ok, _ptx_rcp_rn(arith.select(d_ok, d, c1_f)), c0_f)
                mean_x, mean_y = (
                    arith.mulf(
                        inv_d,
                        math_d.fma(a, M20, math_d.fma(b, M21, arith.negf(arith.mulf(c, M22)))),
                    )
                    for a, b, c in ((M00, M01, M02), (M10, M11, M12))
                )
                if fuse_adam:
                    # The derivatives of the cofactors, see ``_from_gradient_rows``
                    m2 = (M20, M21, M22)
                    point = _mlir_reference_point(mean_x, mean_y, *size)
                    a, b = (
                        [math_d.fma(p, x, arith.negf(y)) for x, y in zip(m2, other, strict=True)]
                        for p, other in zip(point, ((M00, M01, M02), (M10, M11, M12)), strict=True)
                    )
                    g0, g1 = (vM00, vM01, vM02), (vM10, vM11, vM12)
                    g2 = (vM20, vM21, vM22)

                    def _cross(p, q, s=(c0_f, c0_f, c0_f)):
                        """``p x q + s``"""
                        return [
                            math_d.fma(p[i], q[j], math_d.fma(arith.negf(p[j]), q[i], s[k]))
                            for k, (i, j) in enumerate(((1, 2), (2, 0), (0, 1)))
                        ]

                    g_a = _cross(b, g0, _cross(m2, g2))
                    g_b = _cross(g0, a, _cross(m2, g1))
                    vM00, vM01, vM02 = (arith.negf(x) for x in g_a)
                    vM10, vM11, vM12 = (arith.negf(x) for x in g_b)
                    vM20, vM21, vM22 = (
                        math_d.fma(point[0], x, math_d.fma(point[1], y, z))
                        for x, y, z in zip(g_a, g_b, _cross(g1, b, _cross(g2, a)), strict=True)
                    )
                    if needs_screen_grad:
                        _ptx_st_global_v2_f32(
                            arith.mulf(vM02, M22),
                            arith.mulf(vM12, M22),
                            out_map["screen"],
                            arith.shli(arith.extsi(i64, n_i32), arith.constant(i64, 1)),
                        )
                ninv_d = arith.negf(inv_d)
                vmx_id = arith.mulf(vmx, inv_d)
                vmy_id = arith.mulf(vmy, inv_d)
                vM00 = math_d.fma(vmx_id, M20, vM00)
                vM01 = math_d.fma(vmx_id, M21, vM01)
                vM02 = math_d.fma(arith.negf(vmx_id), M22, vM02)
                vM10 = math_d.fma(vmy_id, M20, vM10)
                vM11 = math_d.fma(vmy_id, M21, vM11)
                vM12 = math_d.fma(arith.negf(vmy_id), M22, vM12)
                m2_mx = arith.mulf(cm2_f, mean_x)
                m2_my = arith.mulf(cm2_f, mean_y)
                vM20 = math_d.fma(
                    inv_d,
                    math_d.fma(
                        vmx,
                        math_d.fma(m2_mx, M20, M00),
                        arith.mulf(vmy, math_d.fma(m2_my, M20, M10)),
                    ),
                    vM20,
                )
                vM21 = math_d.fma(
                    inv_d,
                    math_d.fma(
                        vmx,
                        math_d.fma(m2_mx, M21, M01),
                        arith.mulf(vmy, math_d.fma(m2_my, M21, M11)),
                    ),
                    vM21,
                )
                vM22 = math_d.fma(
                    ninv_d,
                    math_d.fma(
                        vmx,
                        math_d.fma(m2_mx, M22, M02),
                        arith.mulf(vmy, math_d.fma(m2_my, M22, M12)),
                    ),
                    vM22,
                )

                vu0 = _dot3(k00, k10, k20, vM00, vM10, vM20)
                vu1 = _dot3(k01, k11, k21, vM00, vM10, vM20)
                vu2 = _dot3(k02, k12, k22, vM00, vM10, vM20)
                vv0 = _dot3(k00, k10, k20, vM01, vM11, vM21)
                vv1 = _dot3(k01, k11, k21, vM01, vM11, vM21)
                vv2 = _dot3(k02, k12, k22, vM01, vM11, vM21)
                vmc0 = _dot3(k00, k10, k20, vM02, vM12, vM22)
                vmc1 = _dot3(k01, k11, k21, vM02, vM12, vM22)
                vmc2 = (
                    arith.addf(_dot3(k02, k12, k22, vM02, vM12, vM22), vdep_in)
                    if has_dep_grad
                    else _dot3(k02, k12, k22, vM02, vM12, vM22)
                )

                vn0 = arith.mulf(sgn, vn0_in) if has_nor_grad else c0_f
                vn1 = arith.mulf(sgn, vn1_in) if has_nor_grad else c0_f
                vn2 = arith.mulf(sgn, vn2_in) if has_nor_grad else c0_f

                gmx = _dot3(R00, R10, R20, vmc0, vmc1, vmc2)
                gmy = _dot3(R01, R11, R21, vmc0, vmc1, vmc2)
                gmz = _dot3(R02, R12, R22, vmc0, vmc1, vmc2)

                vw00 = _dot3(R00, R10, R20, vu0, vu1, vu2)
                vw10 = _dot3(R01, R11, R21, vu0, vu1, vu2)
                vw20 = _dot3(R02, R12, R22, vu0, vu1, vu2)
                vw01 = _dot3(R00, R10, R20, vv0, vv1, vv2)
                vw11 = _dot3(R01, R11, R21, vv0, vv1, vv2)
                vw21 = _dot3(R02, R12, R22, vv0, vv1, vv2)
                vw02 = _dot3(R00, R10, R20, vn0, vn1, vn2)
                vw12 = _dot3(R01, R11, R21, vn0, vn1, vn2)
                vw22 = _dot3(R02, R12, R22, vn0, vn1, vn2)

                gsx = _dot3(vw00, vw10, vw20, rq00, rq10, rq20)
                gsy = _dot3(vw01, vw11, vw21, rq01, rq11, rq21)

                vr00, vr01, vr02 = arith.mulf(vw00, sx), arith.mulf(vw01, sy), vw02
                vr10, vr11, vr12 = arith.mulf(vw10, sx), arith.mulf(vw11, sy), vw12
                vr20, vr21, vr22 = arith.mulf(vw20, sx), arith.mulf(vw21, sy), vw22
                vw_q = arith.mulf(
                    c2_f,
                    arith.subf(_dot3(y, z, x, vr02, vr10, vr21), _dot3(z, x, y, vr01, vr12, vr20)),
                )
                vx_q = arith.mulf(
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
                vy_q = arith.mulf(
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
                vz_q = arith.mulf(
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
                q_dot = arith.negf(
                    math_d.fma(
                        vw_q, w, math_d.fma(vx_q, x, math_d.fma(vy_q, y, arith.mulf(vz_q, z)))
                    )
                )
                gqw = arith.mulf(math_d.fma(q_dot, w, vw_q), q_inv)
                gqx = arith.mulf(math_d.fma(q_dot, x, vx_q), q_inv)
                gqy = arith.mulf(math_d.fma(q_dot, y, vy_q), q_inv)
                gqz = arith.mulf(math_d.fma(q_dot, z, vz_q), q_inv)

                if single_cam and not fuse_adam:
                    memref_d.store(gmx, gm_ir, [bn3])
                    memref_d.store(gmy, gm_ir, [arith.addi(bn3, c1_idx)])
                    memref_d.store(gmz, gm_ir, [arith.addi(bn3, c2_idx)])
                    _ptx_st_global_v4_f32(gqw, gqx, gqy, gqz, gq_ir, q_off_i64)
                    memref_d.store(gsx, gs_ir, [bn3])
                    memref_d.store(gsy, gs_ir, [arith.addi(bn3, c1_idx)])
                    memref_d.store(c0_f, gs_ir, [arith.addi(bn3, c2_idx)])
                elif not single_cam:
                    bn4_i32 = arith.shli(bn_i32, arith.constant(i32, 2))
                    _emit_atomic_add_elem(gm_ir, bn3_i32, gmx, True)
                    _emit_atomic_add_elem(gm_ir, arith.addi(bn3_i32, c1_i32), gmy, True)
                    _emit_atomic_add_elem(
                        gm_ir, arith.addi(bn3_i32, arith.constant(i32, 2)), gmz, True
                    )
                    _emit_atomic_add_elem(gq_ir, bn4_i32, gqw, True)
                    _emit_atomic_add_elem(gq_ir, arith.addi(bn4_i32, c1_i32), gqx, True)
                    _emit_atomic_add_elem(
                        gq_ir, arith.addi(bn4_i32, arith.constant(i32, 2)), gqy, True
                    )
                    _emit_atomic_add_elem(gq_ir, arith.addi(bn4_i32, c3_i32), gqz, True)
                    _emit_atomic_add_elem(gs_ir, bn3_i32, gsx, True)
                    _emit_atomic_add_elem(gs_ir, arith.addi(bn3_i32, c1_i32), gsy, True)

                if compute_cam_grad:
                    w00, w01 = arith.mulf(rq00, sx), arith.mulf(rq01, sy)
                    w10, w11 = arith.mulf(rq10, sx), arith.mulf(rq11, sy)
                    w20, w21 = arith.mulf(rq20, sx), arith.mulf(rq21, sy)

                    def _cam_r(vmc_c, vu_c, vv_c, vn_c, m_c, w_c0, w_c1, w_c2):
                        return math_d.fma(
                            vmc_c,
                            m_c,
                            math_d.fma(vu_c, w_c0, math_d.fma(vv_c, w_c1, arith.mulf(vn_c, w_c2))),
                        )

                    vr_vals = [
                        _cam_r(vmc0, vu0, vv0, vn0, mx, w00, w01, rq02),
                        _cam_r(vmc0, vu0, vv0, vn0, my, w10, w11, rq12),
                        _cam_r(vmc0, vu0, vv0, vn0, mz, w20, w21, rq22),
                        vmc0,
                        _cam_r(vmc1, vu1, vv1, vn1, mx, w00, w01, rq02),
                        _cam_r(vmc1, vu1, vv1, vn1, my, w10, w11, rq12),
                        _cam_r(vmc1, vu1, vv1, vn1, mz, w20, w21, rq22),
                        vmc1,
                        _cam_r(vmc2, vu2, vv2, vn2, mx, w00, w01, rq02),
                        _cam_r(vmc2, vu2, vv2, vn2, my, w10, w11, rq12),
                        _cam_r(vmc2, vu2, vv2, vn2, mz, w20, w21, rq22),
                        vmc2,
                    ]
                    scf.yield_(vr_vals)
                elif fuse_adam:
                    if scale_reg == 0.0:
                        gsx, gsy = arith.mulf(gsx, sx), arith.mulf(gsy, sy)  # of the logarithms
                    scf.yield_([gqw, gqx, gqy, gqz, gsx, gsy, c0_f, gmx, gmy, gmz])
                else:
                    scf.yield_([])

            if single_cam or compute_cam_grad:
                with ir.InsertionPoint(if_act.else_block):
                    if single_cam and (needs_screen_grad or not fuse_adam):
                        # Visible rows without cotangents still need zeros: SelectiveAdam can
                        # update them from historical moments.
                        if_zst = scf.IfOp(vis_row if visible_only else in_b)
                        with ir.InsertionPoint(if_zst.then_block):
                            if fuse_adam:
                                at_z = arith.shli(arith.extsi(i64, n_i32), arith.constant(i64, 1))
                                _ptx_st_global_v2_f32(c0_f, c0_f, out_map["screen"], at_z)
                            else:
                                bn3_z = arith.index_cast(idx_ty, arith.muli(bn_i32, c3_i32))
                                memref_d.store(c0_f, gm_ir, [bn3_z])
                                memref_d.store(c0_f, gm_ir, [arith.addi(bn3_z, c1_idx)])
                                memref_d.store(c0_f, gm_ir, [arith.addi(bn3_z, c2_idx)])
                                q_z_i64 = arith.shli(
                                    arith.extsi(i64, bn_i32), arith.constant(i64, 2)
                                )
                                _ptx_st_global_v4_f32(c0_f, c0_f, c0_f, c0_f, gq_ir, q_z_i64)
                                memref_d.store(c0_f, gs_ir, [bn3_z])
                                memref_d.store(c0_f, gs_ir, [arith.addi(bn3_z, c1_idx)])
                                memref_d.store(c0_f, gs_ir, [arith.addi(bn3_z, c2_idx)])
                            scf.yield_([])
                    scf.yield_([c0_f] * len(act_tys))

            if fuse_adam:
                if_row = scf.IfOp(in_b)
                with ir.InsertionPoint(if_row.then_block):
                    _mlir_update_gaussian(
                        {
                            "quats": (q_ir, out_map["mq"], out_map["vq"]),
                            "scales": (s_ir, out_map["ms"], out_map["vs"]),
                            "means": (m_ir, out_map["mm"], out_map["vm"]),
                        },
                        n_i32,
                        tuple(if_act.results),
                        vis_row,
                        lr_ir,
                        *(arith.constant(f32, x) for x in (b1, 1.0 - b1, b2, 1.0 - b2, eps)),
                        seed=seed,
                        scale_reg=s_reg_c,
                    )
                    scf.yield_([])

            if compute_cam_grad:
                assert scam_ir is not None and gvm_ir is not None
                warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
                lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
                level: list[ir.Value] = list(if_act.results) + [c0_f] * 4
                for step in range(5):
                    bit = 4 - step
                    delta = 1 << bit
                    if step < 4:
                        half = len(level) // 2
                        sh_l = (
                            lane_i32
                            if bit == 0
                            else arith.shrui(lane_i32, arith.constant(i32, bit))
                        )
                        upper = arith.cmpi(arith.CmpIPredicate.ne, arith.andi(sh_l, c1_i32), c0_i32)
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
                if_st_c = scf.IfOp(do_st)
                with ir.InsertionPoint(if_st_c.then_block):
                    s_off = arith.addi(
                        arith.muli(arith.index_cast(idx_ty, warp_i32), arith.constant(idx_ty, 12)),
                        arith.index_cast(idx_ty, k_i32),
                    )
                    memref_d.store(level[0], scam_ir, [s_off])
                    scf.yield_([])
                gpu_d.barrier()
                if_fl = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, 12))
                )
                with ir.InsertionPoint(if_fl.then_block):
                    acc = memref_d.load(scam_ir, [tid])
                    for w_i in range(1, 4):
                        acc = arith.addf(
                            acc,
                            memref_d.load(
                                scam_ir, [arith.addi(arith.constant(idx_ty, w_i * 12), tid)]
                            ),
                        )
                    if_nz = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, acc, c0_f))
                    with ir.InsertionPoint(if_nz.then_block):
                        _emit_atomic_add_elem(
                            gvm_ir, arith.addi(arith.shli(bc_blk, c4_i32), tid_i32), acc, True
                        )
                        scf.yield_([])
                    scf.yield_([])

        _run_bwd_2dgs_proj(*ro_refs, *out_refs, *s_cam_refs, bc_arg, nb_arg)

    res = mgpu_call(
        kernel,
        out_shape=tuple(
            jax.ShapeDtypeStruct((sz,), moment_types.get(name, jnp.float32))
            for name, sz in out_specs
        ),
        grid=(B * C, cdiv(N, block)),
        input_output_aliases=aliases,
        scratch_types=(plgpu.SMEM((4 * 12,), jnp.float32),) if compute_cam_grad else (),
        uninit_outputs=True,
        pdl_wait=True,
        pdl_launch=True,
    )(*ro_args, *state_inputs)
    res_t = tuple(res) if isinstance(res, (tuple, list)) else (res,)
    if fuse_adam:
        return res_t
    out_vals = {name: arr for (name, _), arr in zip(out_specs, res_t, strict=True)}
    return (
        out_vals["gm"],
        out_vals["gq"],
        out_vals["gs"],
        out_vals.get("gvm", jnp.zeros((1,), dtype=jnp.float32)),
    )
