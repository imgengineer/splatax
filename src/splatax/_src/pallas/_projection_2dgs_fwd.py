# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU 2DGS forward projection kernel."""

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

from ..constants import ALPHA_THRESHOLD, FILTER_INV_SQUARE_2DGS, GAUSSIAN_EXTEND
from ._conics import _mlir_2dgs_ellipse
from ._mgpu import mgpu_call, mgpu_program_id
from ._mgpu_mem import _REF_RO, _REF_WO, _check_i32_offsets, _extract_splat, inline_mgpu
from ._projection_common import _mlir_rot_spec2_bound, _mlir_row_words
from ._ptx import (
    _mlir_sigmoid,
    _ptx_abs,
    _ptx_ld_global_v4_f32,
    _ptx_rcp_rn,
    _ptx_rsqrt_approx,
    _ptx_sqrt_approx,
    _ptx_st_global_v2_f32,
    _ptx_st_global_v2_i32,
    _ptx_st_global_v4_f32,
    _ptx_vote_ballot_masked,
)
from ._rasterize_2dgs_aux import _aos_stride_2dgs, _mlir_row_2dgs, _mlir_row_end_2dgs
from ._sh_common import _mlir_sh_color, _mlir_view_sh_bases


def _proj_2dgs_fwd_pallas(
    m_f: Array,
    q_f: Array,
    s_f: Array,
    vm_f: Array,
    k_f: Array,
    *,
    B: int,
    C: int,
    N: int,
    width: int,
    height: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    ell_opa_1d: Array | None = None,
    ell_include_lp_pad: bool = True,
    visible_only: bool = False,
    emit_words: bool = False,
    fuse_activations: bool = False,
    tile_count_spec: tuple[int, int, int] | tuple[int, int, int, bool] | None = None,
    row_inputs: tuple[Array, Array, Array, Array] | None = None,
    row_has_depth: bool = False,
):
    """2DGS projection.

    ``visible_only`` leaves culled rows unwritten except for radii (and fused tile counts),
    ``emit_words`` appends one visibility word per 32 rows of each camera as the last output,
    ``fuse_activations`` activates raw log-scales and logit-opacities inline and emits the
    activated opacities, and ``tile_count_spec = (tile_size, tile_width, tile_height)`` fuses
    2DGS AccuTile + low-pass disk tile counting.

    With ``row_inputs``, it also evaluates the colors, as
    :func:`.projection_2dgs.project_rows_2dgs_pallas` describes. They are the number of surfels, the
    coefficients of degree 0 and those of the higher degrees, and the degree in use.
    """
    n_total = B * C * N
    block = 128
    has_ell_opa = ell_opa_1d is not None
    assert has_ell_opa or not (fuse_activations or tile_count_spec)
    has_tc = tile_count_spec is not None
    has_rows = row_inputs is not None
    assert not has_rows or (visible_only and emit_words and has_tc and B * C == 1)
    assert not has_rows or fuse_activations
    eopa_arg = ell_opa_1d if has_ell_opa else jnp.zeros((1,), dtype=jnp.float32)
    count_spec = None
    if tile_count_spec is not None:
        is_inline = bool(tile_count_spec[3]) if len(tile_count_spec) > 3 else False
        count_spec = (*tile_count_spec[:3], float(FILTER_INV_SQUARE_2DGS), is_inline)
    inputs = (m_f, q_f, s_f, vm_f, k_f, eopa_arg, *(row_inputs or ()))
    n_in = len(inputs)
    row_size = _aos_stride_2dgs(3 + row_has_depth)

    words = jax.ShapeDtypeStruct((B * C * cdiv(N, 32),), jnp.int32)
    counts = jax.ShapeDtypeStruct((n_total,), jnp.int32)
    depths = jax.ShapeDtypeStruct((n_total,), jnp.float32)

    def floats(size: int) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct((n_total * size,), jnp.float32)

    out_shape: tuple[jax.ShapeDtypeStruct, ...]
    if has_rows:
        out_shape = (floats(row_size), depths, counts, floats(8), words, words)
    else:
        out_shape = (
            jax.ShapeDtypeStruct((n_total * 2,), jnp.int32),
            floats(2),
            depths,
            floats(9),
            floats(3),
            *((floats(2), floats(3)) if has_ell_opa else ()),
            *((floats(1),) if fuse_activations else ()),
            *((counts,) if has_tc else ()),
            *((words,) if emit_words else ()),
        )

    def kernel(*k_args):
        bc_arg = mgpu_program_id(0)
        nb_arg = mgpu_program_id(1)

        @inline_mgpu(
            arg_types=(
                *((_REF_RO,) * n_in),
                *((_REF_WO,) * len(out_shape)),
                plgpu.Layout.WG_SPLAT,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run_fwd_2dgs_proj(ctx, *ir_args):
            del ctx
            m_ir, q_ir, s_ir, vm_ir, k_ir, eop_ir, *row_irs = ir_args[:n_in]
            o_irs = ir_args[n_in:-2]
            if has_rows:
                num_ir, sh0_ir, shn_ir, degree_ir = row_irs
                o_rows, o_dep, o_cnt, o_ell, o_words, o_tile_words = o_irs
            elif emit_words:
                *o_irs, o_words = o_irs
            bc = _extract_splat(ir_args[-2])
            nb = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            n_i32 = arith.addi(arith.muli(nb, arith.constant(i32, block)), tid_i32)
            c0_i1 = arith.constant(i1, 0)
            c0_i32 = arith.constant(i32, 0)
            c3_i32 = arith.constant(i32, 3)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c0_f = arith.constant(f32, 0.0)
            c1_f = arith.constant(f32, 1.0)
            cm1_f = arith.constant(f32, -1.0)
            c2_f = arith.constant(f32, 2.0)

            def _dot3(a0, a1, a2, b0, b1, b2):
                return math_d.fma(a0, b0, math_d.fma(a1, b1, arith.mulf(a2, b2)))

            if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, n_i32, arith.constant(i32, N)))
            with contextlib.ExitStack() as in_stack:
                in_stack.enter_context(ir.InsertionPoint(if_in.then_block))
                in_stack.callback(scf.yield_, [])
                c_C = arith.constant(i32, C)
                c_N = arith.constant(i32, N)
                idx_i32 = arith.addi(arith.muli(bc, c_N), n_i32)
                idx_v = arith.index_cast(idx_ty, idx_i32)
                b_idx = c0_i32 if B == 1 else arith.divui(bc, c_C)
                bn_i32 = n_i32 if B == 1 else arith.addi(arith.muli(b_idx, c_N), n_i32)

                if emit_words:
                    w_row0, member, store_word = _mlir_row_words(n_i32, N, bc)
                if has_rows:
                    num = memref_d.load(num_ir, [arith.constant(idx_ty, 0)])
                    if_used = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.slt, w_row0, num), has_else=True
                    )
                    with ir.InsertionPoint(if_used.else_block):
                        store_word(c0_i32, o_words)
                        store_word(c0_i32, o_tile_words)
                        scf.yield_([])
                    in_stack.enter_context(ir.InsertionPoint(if_used.then_block))
                    in_stack.callback(scf.yield_, [])

                vb = arith.index_cast(idx_ty, arith.shli(bc, arith.constant(i32, 4)))

                def _lvm(j: int) -> ir.Value:
                    return memref_d.load(
                        vm_ir, [vb if j == 0 else arith.addi(vb, arith.constant(idx_ty, j))]
                    )

                R20, R21, R22, t2 = _lvm(8), _lvm(9), _lvm(10), _lvm(11)

                m_b = arith.index_cast(idx_ty, arith.muli(bn_i32, c3_i32))
                mx = memref_d.load(m_ir, [m_b])
                my = memref_d.load(m_ir, [arith.addi(m_b, c1_idx)])
                mz = memref_d.load(m_ir, [arith.addi(m_b, c2_idx)])
                mc2 = math_d.fma(R20, mx, math_d.fma(R21, my, math_d.fma(R22, mz, t2)))
                in_z = arith.andi(
                    arith.cmpf(arith.CmpFPredicate.OGT, mc2, arith.constant(f32, near_plane)),
                    arith.cmpf(arith.CmpFPredicate.OLT, mc2, arith.constant(f32, far_plane)),
                )

                res_tys = [i1, i32, i32, f32, f32, *([f32] * 9), f32, f32, f32, f32]
                if_z = scf.IfOp(in_z, res_tys, has_else=True)
                with ir.InsertionPoint(if_z.then_block):
                    R00, R01, R02, t0 = _lvm(0), _lvm(1), _lvm(2), _lvm(3)
                    R10, R11, R12, t1 = _lvm(4), _lvm(5), _lvm(6), _lvm(7)
                    mc0 = math_d.fma(R00, mx, math_d.fma(R01, my, math_d.fma(R02, mz, t0)))
                    mc1 = math_d.fma(R10, mx, math_d.fma(R11, my, math_d.fma(R12, mz, t1)))

                    kb = arith.index_cast(idx_ty, arith.muli(bc, arith.constant(i32, 9)))

                    def _lk(j: int) -> ir.Value:
                        return memref_d.load(
                            k_ir, [kb if j == 0 else arith.addi(kb, arith.constant(idx_ty, j))]
                        )

                    k00, k01, k02 = _lk(0), _lk(1), _lk(2)
                    k10, k11, k12 = _lk(3), _lk(4), _lk(5)
                    k20, k21, k22 = _lk(6), _lk(7), _lk(8)
                    sx = memref_d.load(s_ir, [m_b])
                    sy = memref_d.load(s_ir, [arith.addi(m_b, c1_idx)])
                    if fuse_activations:
                        sx = math_d.exp(sx)
                        sy = math_d.exp(sy)
                        s_max = arith.select(arith.cmpf(arith.CmpFPredicate.OGT, sx, sy), sx, sy)
                    else:
                        asx, asy = _ptx_abs(sx), _ptx_abs(sy)
                        s_max = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, asx, asy), asx, asy
                        )
                    spec2 = _mlir_rot_spec2_bound(R00, R01, R02, R10, R11, R12, R20, R21, R22, c1_f)
                    rs2 = arith.mulf(arith.mulf(s_max, s_max), spec2)
                    mc2_2 = arith.mulf(mc2, mc2)
                    is_pinhole_k = arith.andi(
                        arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OEQ, k01, c0_f),
                            arith.cmpf(arith.CmpFPredicate.OEQ, k10, c0_f),
                        ),
                        arith.andi(
                            arith.andi(
                                arith.cmpf(arith.CmpFPredicate.OEQ, k20, c0_f),
                                arith.cmpf(arith.CmpFPredicate.OEQ, k21, c0_f),
                            ),
                            arith.cmpf(arith.CmpFPredicate.OEQ, k22, c1_f),
                        ),
                    )
                    can_sphere_cull = arith.andi(
                        is_pinhole_k,
                        arith.cmpf(
                            arith.CmpFPredicate.OLT,
                            arith.mulf(rs2, arith.constant(f32, 4.0)),
                            mc2_2,
                        ),
                    )
                    c_hmin = arith.constant(f32, 1e-4)
                    c_ext = arith.constant(f32, float(GAUSSIAN_EXTEND))
                    c_rc = arith.constant(f32, float(radius_clip))
                    if_sc = scf.IfOp(can_sphere_cull, [i1], has_else=True)
                    with ir.InsertionPoint(if_sc.then_block):
                        inv_z = _ptx_rcp_rn(mc2)
                        denom_d = arith.subf(mc2_2, rs2)
                        inv_dd = _ptx_rcp_rn(denom_d)
                        inv_dd2 = arith.mulf(inv_dd, inv_dd)
                        ak00, ak11 = _ptx_abs(k00), _ptx_abs(k11)
                        u0_p = math_d.fma(k00, arith.mulf(mc0, inv_z), k02)
                        v0_p = math_d.fma(k11, arith.mulf(mc1, inv_z), k12)
                        rs2_inv = arith.mulf(rs2, inv_dd)
                        sh_x = arith.mulf(
                            ak00,
                            arith.mulf(rs2_inv, arith.addf(c1_f, arith.mulf(_ptx_abs(mc0), inv_z))),
                        )
                        sh_y = arith.mulf(
                            ak11,
                            arith.mulf(rs2_inv, arith.addf(c1_f, arith.mulf(_ptx_abs(mc1), inv_z))),
                        )
                        hx_ub = arith.mulf(
                            arith.mulf(arith.mulf(k00, k00), rs2),
                            arith.mulf(math_d.fma(mc0, mc0, mc2_2), inv_dd2),
                        )
                        hy_ub = arith.mulf(
                            arith.mulf(arith.mulf(k11, k11), rs2),
                            arith.mulf(math_d.fma(mc1, mc1, mc2_2), inv_dd2),
                        )
                        c_ext_hi = arith.constant(f32, float(GAUSSIAN_EXTEND * 1.005))
                        rx_rad = math_d.fma(
                            c_ext_hi,
                            _ptx_sqrt_approx(
                                arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, hx_ub, c_hmin),
                                    hx_ub,
                                    c_hmin,
                                )
                            ),
                            c1_f,
                        )
                        ry_rad = math_d.fma(
                            c_ext_hi,
                            _ptx_sqrt_approx(
                                arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, hy_ub, c_hmin),
                                    hy_ub,
                                    c_hmin,
                                )
                            ),
                            c1_f,
                        )
                        rx_ub = arith.addf(sh_x, rx_rad)
                        ry_ub = arith.addf(sh_y, ry_rad)
                        keep = arith.andi(
                            arith.ori(
                                arith.cmpf(arith.CmpFPredicate.OGT, rx_rad, c_rc),
                                arith.cmpf(arith.CmpFPredicate.OGT, ry_rad, c_rc),
                            ),
                            arith.andi(
                                arith.andi(
                                    arith.cmpf(
                                        arith.CmpFPredicate.OGT, arith.addf(u0_p, rx_ub), c0_f
                                    ),
                                    arith.cmpf(
                                        arith.CmpFPredicate.OLT,
                                        arith.subf(u0_p, rx_ub),
                                        arith.constant(f32, float(width)),
                                    ),
                                ),
                                arith.andi(
                                    arith.cmpf(
                                        arith.CmpFPredicate.OGT, arith.addf(v0_p, ry_ub), c0_f
                                    ),
                                    arith.cmpf(
                                        arith.CmpFPredicate.OLT,
                                        arith.subf(v0_p, ry_ub),
                                        arith.constant(f32, float(height)),
                                    ),
                                ),
                            ),
                        )
                        scf.yield_([keep])
                    with ir.InsertionPoint(if_sc.else_block):
                        scf.yield_([arith.constant(i1, 1)])

                    keep_fr = if_sc.results[0]
                    if has_ell_opa:
                        if_op_chk = scf.IfOp(keep_fr, [i1, f32], has_else=True)
                        with ir.InsertionPoint(if_op_chk.then_block):
                            opa_loaded = memref_d.load(eop_ir, [arith.index_cast(idx_ty, bn_i32)])
                            if fuse_activations:
                                opa_loaded = _mlir_sigmoid(opa_loaded)
                            opa_ok = arith.cmpf(
                                arith.CmpFPredicate.OGE,
                                opa_loaded,
                                arith.constant(f32, float(ALPHA_THRESHOLD)),
                            )
                            scf.yield_([opa_ok, opa_loaded])
                        with ir.InsertionPoint(if_op_chk.else_block):
                            scf.yield_([c0_i1, c0_f])
                        keep_fr, opa_fr = if_op_chk.results[0], if_op_chk.results[1]
                    else:
                        opa_fr = c0_f
                    if_fr2 = scf.IfOp(keep_fr, res_tys, has_else=True)
                    with ir.InsertionPoint(if_fr2.then_block):
                        q_off_i64 = arith.shli(arith.extsi(i64, bn_i32), arith.constant(i64, 2))
                        qw, qx, qy, qz = _ptx_ld_global_v4_f32(q_ir, q_off_i64)
                        qn2 = math_d.fma(
                            qw, qw, math_d.fma(qx, qx, math_d.fma(qy, qy, arith.mulf(qz, qz)))
                        )
                        c_qeps = arith.constant(f32, 1e-12)
                        q_inv = _ptx_rsqrt_approx(
                            arith.select(
                                arith.cmpf(arith.CmpFPredicate.OGT, qn2, c_qeps), qn2, c_qeps
                            )
                        )
                        w = arith.mulf(qw, q_inv)
                        x = arith.mulf(qx, q_inv)
                        y = arith.mulf(qy, q_inv)
                        z = arith.mulf(qz, q_inv)
                        cm2_f = arith.constant(f32, -2.0)
                        r00 = math_d.fma(cm2_f, math_d.fma(y, y, arith.mulf(z, z)), c1_f)
                        r01 = arith.mulf(c2_f, math_d.fma(x, y, arith.negf(arith.mulf(w, z))))
                        r02 = arith.mulf(c2_f, math_d.fma(x, z, arith.mulf(w, y)))
                        r10 = arith.mulf(c2_f, math_d.fma(x, y, arith.mulf(w, z)))
                        r11 = math_d.fma(cm2_f, math_d.fma(x, x, arith.mulf(z, z)), c1_f)
                        r12 = arith.mulf(c2_f, math_d.fma(y, z, arith.negf(arith.mulf(w, x))))
                        r20 = arith.mulf(c2_f, math_d.fma(x, z, arith.negf(arith.mulf(w, y))))
                        r21 = arith.mulf(c2_f, math_d.fma(y, z, arith.mulf(w, x)))
                        r22 = math_d.fma(cm2_f, math_d.fma(x, x, arith.mulf(y, y)), c1_f)

                        w00, w01 = arith.mulf(r00, sx), arith.mulf(r01, sy)
                        w10, w11 = arith.mulf(r10, sx), arith.mulf(r11, sy)
                        w20, w21 = arith.mulf(r20, sx), arith.mulf(r21, sy)

                        u0 = _dot3(R00, R01, R02, w00, w10, w20)
                        u1 = _dot3(R10, R11, R12, w00, w10, w20)
                        u2 = _dot3(R20, R21, R22, w00, w10, w20)
                        v0 = _dot3(R00, R01, R02, w01, w11, w21)
                        v1 = _dot3(R10, R11, R12, w01, w11, w21)
                        v2 = _dot3(R20, R21, R22, w01, w11, w21)
                        n0 = _dot3(R00, R01, R02, r02, r12, r22)
                        n1 = _dot3(R10, R11, R12, r02, r12, r22)
                        n2 = _dot3(R20, R21, R22, r02, r12, r22)

                        dot_view = arith.negf(_dot3(n0, n1, n2, mc0, mc1, mc2))
                        sgn = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLE, dot_view, c0_f), cm1_f, c1_f
                        )
                        nor0, nor1, nor2 = (
                            arith.mulf(sgn, n0),
                            arith.mulf(sgn, n1),
                            arith.mulf(sgn, n2),
                        )

                        if_pk_k = scf.IfOp(is_pinhole_k, [f32] * 9, has_else=True)
                        with ir.InsertionPoint(if_pk_k.then_block):
                            scf.yield_(
                                [
                                    math_d.fma(k00, u0, arith.mulf(k02, u2)),
                                    math_d.fma(k00, v0, arith.mulf(k02, v2)),
                                    math_d.fma(k00, mc0, arith.mulf(k02, mc2)),
                                    math_d.fma(k11, u1, arith.mulf(k12, u2)),
                                    math_d.fma(k11, v1, arith.mulf(k12, v2)),
                                    math_d.fma(k11, mc1, arith.mulf(k12, mc2)),
                                    u2,
                                    v2,
                                    mc2,
                                ]
                            )
                        with ir.InsertionPoint(if_pk_k.else_block):
                            scf.yield_(
                                [
                                    _dot3(k00, k01, k02, u0, u1, u2),
                                    _dot3(k00, k01, k02, v0, v1, v2),
                                    _dot3(k00, k01, k02, mc0, mc1, mc2),
                                    _dot3(k10, k11, k12, u0, u1, u2),
                                    _dot3(k10, k11, k12, v0, v1, v2),
                                    _dot3(k10, k11, k12, mc0, mc1, mc2),
                                    _dot3(k20, k21, k22, u0, u1, u2),
                                    _dot3(k20, k21, k22, v0, v1, v2),
                                    _dot3(k20, k21, k22, mc0, mc1, mc2),
                                ]
                            )
                        M00, M01, M02, M10, M11, M12, M20, M21, M22 = list(if_pk_k.results)

                        d = math_d.fma(
                            M20, M20, math_d.fma(M21, M21, arith.negf(arith.mulf(M22, M22)))
                        )
                        d_ok = arith.cmpf(arith.CmpFPredicate.OGT, _ptx_abs(d), c_qeps)
                        inv_d = arith.select(d_ok, _ptx_rcp_rn(arith.select(d_ok, d, c1_f)), c0_f)
                        mean_x = arith.mulf(
                            inv_d,
                            math_d.fma(
                                M00, M20, math_d.fma(M01, M21, arith.negf(arith.mulf(M02, M22)))
                            ),
                        )
                        mean_y = arith.mulf(
                            inv_d,
                            math_d.fma(
                                M10, M20, math_d.fma(M11, M21, arith.negf(arith.mulf(M12, M22)))
                            ),
                        )
                        qx_v = math_d.fma(
                            M00, M00, math_d.fma(M01, M01, arith.negf(arith.mulf(M02, M02)))
                        )
                        qy_v = math_d.fma(
                            M10, M10, math_d.fma(M11, M11, arith.negf(arith.mulf(M12, M12)))
                        )
                        hx = math_d.fma(mean_x, mean_x, arith.negf(arith.mulf(inv_d, qx_v)))
                        hy = math_d.fma(mean_y, mean_y, arith.negf(arith.mulf(inv_d, qy_v)))
                        rxf = math_d.ceil(
                            arith.mulf(
                                c_ext,
                                math_d.sqrt(
                                    arith.select(
                                        arith.cmpf(arith.CmpFPredicate.OGT, hx, c_hmin), hx, c_hmin
                                    )
                                ),
                            )
                        )
                        ryf = math_d.ceil(
                            arith.mulf(
                                c_ext,
                                math_d.sqrt(
                                    arith.select(
                                        arith.cmpf(arith.CmpFPredicate.OGT, hy, c_hmin), hy, c_hmin
                                    )
                                ),
                            )
                        )
                        valid_z = arith.andi(
                            d_ok,
                            arith.andi(
                                arith.ori(
                                    arith.cmpf(arith.CmpFPredicate.OGT, rxf, c_rc),
                                    arith.cmpf(arith.CmpFPredicate.OGT, ryf, c_rc),
                                ),
                                arith.andi(
                                    arith.andi(
                                        arith.cmpf(
                                            arith.CmpFPredicate.OGT, arith.addf(mean_x, rxf), c0_f
                                        ),
                                        arith.cmpf(
                                            arith.CmpFPredicate.OLT,
                                            arith.subf(mean_x, rxf),
                                            arith.constant(f32, float(width)),
                                        ),
                                    ),
                                    arith.andi(
                                        arith.cmpf(
                                            arith.CmpFPredicate.OGT, arith.addf(mean_y, ryf), c0_f
                                        ),
                                        arith.cmpf(
                                            arith.CmpFPredicate.OLT,
                                            arith.subf(mean_y, ryf),
                                            arith.constant(f32, float(height)),
                                        ),
                                    ),
                                ),
                            ),
                        )
                        scf.yield_(
                            [
                                valid_z,
                                arith.fptosi(i32, rxf),
                                arith.fptosi(i32, ryf),
                                mean_x,
                                mean_y,
                                M00,
                                M01,
                                M02,
                                M10,
                                M11,
                                M12,
                                M20,
                                M21,
                                M22,
                                nor0,
                                nor1,
                                nor2,
                                opa_fr,
                            ]
                        )
                    with ir.InsertionPoint(if_fr2.else_block):
                        scf.yield_([c0_i1, c0_i32, c0_i32, *([c0_f] * 15)])
                    scf.yield_(list(if_fr2.results))
                with ir.InsertionPoint(if_z.else_block):
                    scf.yield_([c0_i1, c0_i32, c0_i32, *([c0_f] * 15)])

                r_vals = list(if_z.results)
                valid_v, rx_i, ry_i, mean_x_v, mean_y_v = r_vals[:5]
                ms_v = r_vals[5:14]
                nor0_v, nor1_v, nor2_v, opa_v = r_vals[14:18]

                if has_rows:
                    assert count_spec is not None
                    store_word(_ptx_vote_ballot_masked(valid_v, member), o_words)
                    if_count = scf.IfOp(valid_v, [*([f32] * 5), i32], has_else=True)
                    with ir.InsertionPoint(if_count.then_block):
                        ellipse, count = _mlir_2dgs_ellipse(
                            mean_x_v,
                            mean_y_v,
                            rx_i,
                            ry_i,
                            ms_v,
                            opa_v,
                            image_size=(width, height),
                            include_lp_pad=ell_include_lp_pad,
                            tile_count_spec=count_spec,
                        )
                        assert count is not None
                        scf.yield_([*ellipse, count])
                    with ir.InsertionPoint(if_count.else_block):
                        scf.yield_([*([c0_f] * 5), c0_i32])
                    *ellipse, count = if_count.results
                    has_tiles = arith.cmpi(arith.CmpIPredicate.ne, count, c0_i32)
                    word = _ptx_vote_ballot_masked(has_tiles, member)
                    store_word(word, o_tile_words)
                    if_any = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, word, c0_i32))
                    with ir.InsertionPoint(if_any.then_block):
                        # Writing the other rows of a word as well fills the sectors of the memory.
                        memref_d.store(arith.select(valid_v, mc2, c0_f), o_dep, [idx_v])
                        memref_d.store(count, o_cnt, [idx_v])
                        if_row = scf.IfOp(has_tiles)
                        with ir.InsertionPoint(if_row.then_block):
                            radii = [arith.bitcast(f32, x) for x in (rx_i, ry_i)]

                            def _store(values: list[ir.Value], ref: ir.Value, first: int) -> None:
                                """Store numbers of this surfel in an array of rows of numbers."""
                                size = 8 if ref is o_ell else row_size
                                at = arith.muli(
                                    arith.extsi(i64, idx_i32), arith.constant(i64, size)
                                )
                                for i in range(0, len(values), 4):
                                    _ptx_st_global_v4_f32(
                                        *values[i : i + 4],
                                        ref,
                                        arith.addi(at, arith.constant(i64, first + i)),
                                    )

                            _store([*ellipse, *radii, c0_f], o_ell, 0)
                            # These numbers do not have to stay in registers while the basis
                            # functions of the spherical harmonics are evaluated.
                            _store(_mlir_row_2dgs(ms_v, (mean_x_v, mean_y_v), opa_v), o_rows, 0)
                            sh0 = [
                                memref_d.load(sh0_ir, [arith.addi(m_b, arith.constant(idx_ty, c))])
                                for c in range(3)
                            ]
                            colors = _mlir_sh_color(
                                sh0,
                                shn_ir,
                                idx_v,
                                lambda: _mlir_view_sh_bases(m_ir, m_b, vm_ir, c0_i32, True, 3),
                                bands=15,
                                degree=memref_d.load(degree_ir, [arith.constant(idx_ty, 0)]),
                            )
                            features = [*colors, mc2] if row_has_depth else colors
                            end = _mlir_row_end_2dgs((nor0_v, nor1_v, nor2_v), features)
                            _store(end, o_rows, 12)
                            scf.yield_([])
                        scf.yield_([])
                    return

                o_rad, o_m2d, o_dep, o_rt, o_nor = o_irs[:5]
                o_idx = 5
                if has_ell_opa:
                    o_em2, o_econ = o_irs[o_idx], o_irs[o_idx + 1]
                    o_idx += 2
                else:
                    o_em2 = o_econ = None
                if fuse_activations:
                    o_opa = o_irs[o_idx]
                    o_idx += 1
                else:
                    o_opa = None
                if has_tc:
                    o_cnt = o_irs[o_idx]
                else:
                    o_cnt = None
                if emit_words:
                    # Valid rows have rx, ry >= 1, so the bit is the consumers' radii test.
                    # Every lane with n < N gets here (block % 32 == 0: warps hold one camera).
                    store_word(_ptx_vote_ballot_masked(valid_v, member), o_words)
                i2_i64 = arith.shli(arith.extsi(i64, idx_i32), arith.constant(i64, 1))
                i9 = arith.index_cast(idx_ty, arith.muli(idx_i32, arith.constant(i32, 9)))
                i3 = arith.index_cast(idx_ty, arith.muli(idx_i32, c3_i32))
                if_st = scf.IfOp(valid_v, has_else=True)
                with ir.InsertionPoint(if_st.then_block):
                    _ptx_st_global_v2_i32(rx_i, ry_i, o_rad, i2_i64)
                    _ptx_st_global_v2_f32(mean_x_v, mean_y_v, o_m2d, i2_i64)
                    memref_d.store(mc2, o_dep, [idx_v])
                    for j in range(9):
                        memref_d.store(
                            ms_v[j],
                            o_rt,
                            [i9 if j == 0 else arith.addi(i9, arith.constant(idx_ty, j))],
                        )
                    memref_d.store(nor0_v, o_nor, [i3])
                    memref_d.store(nor1_v, o_nor, [arith.addi(i3, c1_idx)])
                    memref_d.store(nor2_v, o_nor, [arith.addi(i3, c2_idx)])
                    if fuse_activations:
                        assert o_opa is not None
                        memref_d.store(opa_v, o_opa, [idx_v])
                    if has_ell_opa:
                        assert o_em2 is not None and o_econ is not None
                        ellipse, count = _mlir_2dgs_ellipse(
                            mean_x_v,
                            mean_y_v,
                            rx_i,
                            ry_i,
                            ms_v,
                            opa_v,
                            image_size=(width, height),
                            include_lp_pad=ell_include_lp_pad,
                            tile_count_spec=count_spec,
                        )
                        _ptx_st_global_v2_f32(ellipse[0], ellipse[1], o_em2, i2_i64)
                        for j in range(3):
                            at = arith.addi(i3, arith.constant(idx_ty, j))
                            memref_d.store(ellipse[2 + j], o_econ, [at])
                        if has_tc:
                            assert o_cnt is not None and count is not None
                            memref_d.store(count, o_cnt, [idx_v])
                    scf.yield_([])
                with ir.InsertionPoint(if_st.else_block):
                    _ptx_st_global_v2_i32(c0_i32, c0_i32, o_rad, i2_i64)
                    if has_tc:
                        assert o_cnt is not None
                        memref_d.store(c0_i32, o_cnt, [idx_v])
                    if not visible_only:
                        _ptx_st_global_v2_f32(c0_f, c0_f, o_m2d, i2_i64)
                        memref_d.store(c0_f, o_dep, [idx_v])
                        for j in range(9):
                            memref_d.store(
                                c0_f,
                                o_rt,
                                [i9 if j == 0 else arith.addi(i9, arith.constant(idx_ty, j))],
                            )
                        memref_d.store(c0_f, o_nor, [i3])
                        memref_d.store(c0_f, o_nor, [arith.addi(i3, c1_idx)])
                        memref_d.store(c0_f, o_nor, [arith.addi(i3, c2_idx)])
                        if fuse_activations:
                            assert o_opa is not None
                            memref_d.store(c0_f, o_opa, [idx_v])
                        if has_ell_opa:
                            assert o_em2 is not None and o_econ is not None
                            _ptx_st_global_v2_f32(c0_f, c0_f, o_em2, i2_i64)
                            memref_d.store(c0_f, o_econ, [i3])
                            memref_d.store(c0_f, o_econ, [arith.addi(i3, c1_idx)])
                            memref_d.store(c0_f, o_econ, [arith.addi(i3, c2_idx)])
                    scf.yield_([])

        _run_fwd_2dgs_proj(*k_args, bc_arg, nb_arg)

    _check_i32_offsets(*(spec.size for spec in jax.tree.leaves(out_shape)))
    return mgpu_call(
        kernel,
        out_shape=out_shape,
        grid=(B * C, cdiv(N, block)),
        pdl_wait=True,
        pdl_launch=True,
    )(*inputs)
