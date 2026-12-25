# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU MCMC noise-injection kernel."""

from __future__ import annotations

import math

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

from ._mgpu import mgpu_call
from ._mgpu_mem import _REF_RO, _REF_RW
from ._ptx import (
    _inline_ptx,
    _ptx_ex2_approx,
    _ptx_ld_global_v4_f32,
    _ptx_lg2_approx,
    _ptx_rcp_approx,
    _ptx_rsqrt_approx,
    _ptx_sqrt_approx,
)


def mcmc_inject_noise_pallas(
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
    """Fused in-place MCMC SGLD Gaussian perturbation using Philox4x32-10 + Box-Muller.

    Matches the exact per-Gaussian covariance ``w^2 * Sigma^2`` of ``_inject_noise_means``
    (exploiting rotational invariance ``R^T z ~ N(0, I)``) in a single aliased launch while
    skipping opaque entries whose logistic weight underflows.
    """
    n_rows = int(means.shape[0])
    if n_rows == 0:
        return means
    has_n_act = n_active is not None
    n_act_1d = (
        jnp.asarray(n_active, dtype=jnp.int32).reshape(1)
        if n_active is not None
        else jnp.asarray([n_rows], dtype=jnp.int32)
    )
    seed_1d = jnp.asarray(seed_u32, dtype=jnp.uint32).reshape(2)
    ns_1d = jnp.asarray(noise_scale, dtype=jnp.float32).reshape(1)
    m_1d = means.reshape(-1)
    s_1d = log_scales.reshape(-1)
    q_1d = quats.reshape(-1)
    o_1d = opacities_logit.reshape(-1)
    t_py = float(t)
    k_py = float(k)

    def kernel(m_in, s_in, q_in, o_in, sd_in, ns_in, na_in, m_out):
        del m_in

        @plgpu.inline_mgpu(
            arg_types=(_REF_RO,) * 6 + (_REF_RW,),
            return_type=(),
        )
        def _run(ctx, s_ir, q_ir, o_ir, sd_ir, ns_ir, na_ir, mo_ir):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            cta_base = arith.muli(bid_i32, arith.constant(i32, 256))
            c0_idx = arith.constant(idx_ty, 0)
            ns_v = memref_d.load(ns_ir, [c0_idx])
            n_lim = (
                arith.minsi(memref_d.load(na_ir, [c0_idx]), arith.constant(i32, n_rows))
                if has_n_act
                else arith.constant(i32, n_rows)
            )
            cta_ok = arith.andi(
                arith.cmpf(arith.CmpFPredicate.OGT, ns_v, arith.constant(f32, 0.0)),
                arith.cmpi(arith.CmpIPredicate.slt, cta_base, n_lim),
            )
            if_cta = scf.IfOp(cta_ok)
            with ir.InsertionPoint(if_cta.then_block):
                gid_i32 = arith.addi(cta_base, tid_i32)
                if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, gid_i32, n_lim))
                with ir.InsertionPoint(if_in.then_block):
                    c1_idx = arith.constant(idx_ty, 1)
                    c3_idx = arith.constant(idx_ty, 3)
                    c1_f = arith.constant(f32, 1.0)
                    c2_f = arith.constant(f32, 2.0)
                    c_log2e = arith.constant(f32, 1.4426950408889634)
                    gid_idx = arith.index_cast(idx_ty, gid_i32)
                    ol = memref_d.load(o_ir, [gid_idx])

                    # Logit-space early skip: sigmoid(ol) < t + 80/k iff ol < logit(t + 80/k).
                    p_cut = t_py + (80.0 / k_py) if k_py > 0.0 else 1.0
                    use_ol_skip = k_py > 0.0 and 0.0 < p_cut < 1.0
                    if use_ol_skip:
                        ol_cut = math.log(p_cut / (1.0 - p_cut)) + 1e-4
                        if_ol = scf.IfOp(
                            arith.cmpf(arith.CmpFPredicate.OLT, ol, arith.constant(f32, ol_cut))
                        )
                        ol_ip = ir.InsertionPoint(if_ol.then_block)
                    else:
                        if_ol = None
                        ol_ip = None

                    def _emit_body() -> None:
                        ol_c = arith.minimumf(
                            arith.maximumf(arith.negf(ol), arith.constant(f32, -80.0)),
                            arith.constant(f32, 80.0),
                        )
                        opa = _ptx_rcp_approx(
                            arith.addf(c1_f, _ptx_ex2_approx(arith.mulf(ol_c, c_log2e)))
                        )
                        k_arg = arith.mulf(
                            arith.constant(f32, k_py), arith.subf(opa, arith.constant(f32, t_py))
                        )
                        if_live = scf.IfOp(
                            arith.cmpf(arith.CmpFPredicate.OLT, k_arg, arith.constant(f32, 80.0))
                        )
                        with ir.InsertionPoint(if_live.then_block):
                            k_cl = arith.maximumf(k_arg, arith.constant(f32, -80.0))
                            w = arith.mulf(
                                ns_v,
                                _ptx_rcp_approx(
                                    arith.addf(c1_f, _ptx_ex2_approx(arith.mulf(k_cl, c_log2e)))
                                ),
                            )
                            # Philox4x32-10
                            c0 = gid_i32
                            c1 = arith.constant(i32, 0)
                            c2 = c1
                            c3 = c1
                            k0 = memref_d.load(sd_ir, [c0_idx])
                            k1 = memref_d.load(sd_ir, [c1_idx])
                            m0 = arith.constant(i64, 0xD2511F53)
                            m1 = arith.constant(i64, 0xCD9E8D57)
                            w0 = arith.constant(i32, -0x61C88647)  # 0x9E3779B9
                            w1 = arith.constant(i32, -0x4498517B)  # 0xBB67AE85
                            c32_64 = arith.constant(i64, 32)
                            for rnd in range(10):
                                p0 = arith.muli(arith.extui(i64, c0), m0)
                                p1 = arith.muli(arith.extui(i64, c2), m1)
                                lo0 = arith.trunci(i32, p0)
                                hi0 = arith.trunci(i32, arith.shrui(p0, c32_64))
                                lo1 = arith.trunci(i32, p1)
                                hi1 = arith.trunci(i32, arith.shrui(p1, c32_64))
                                c0 = arith.xori(arith.xori(hi1, c1), k0)
                                c1 = lo1
                                c2 = arith.xori(arith.xori(hi0, c3), k1)
                                c3 = lo0
                                if rnd < 9:
                                    k0 = arith.addi(k0, w0)
                                    k1 = arith.addi(k1, w1)
                            inv_u32 = arith.constant(f32, 2.3283064365386963e-10)
                            c_half = arith.constant(f32, 0.5)
                            c_u_min = arith.constant(f32, 1e-12)
                            c_neg2ln2 = arith.constant(f32, -1.3862943611198906)
                            c_twopi = arith.constant(f32, 6.283185307179586)

                            def _u01(u_i32: ir.Value) -> ir.Value:
                                return arith.mulf(
                                    arith.addf(arith.uitofp(f32, u_i32), c_half), inv_u32
                                )

                            def _cos_approx(v: ir.Value) -> ir.Value:
                                return _inline_ptx(
                                    "cos.approx.ftz.f32 $0, $1;", v, result_types=f32
                                )

                            def _sin_approx(v: ir.Value) -> ir.Value:
                                return _inline_ptx(
                                    "sin.approx.ftz.f32 $0, $1;", v, result_types=f32
                                )

                            u0 = arith.maximumf(_u01(c0), c_u_min)
                            u1 = _u01(c1)
                            u2 = arith.maximumf(_u01(c2), c_u_min)
                            u3 = _u01(c3)
                            r01 = _ptx_sqrt_approx(
                                arith.maximumf(
                                    arith.mulf(c_neg2ln2, _ptx_lg2_approx(u0)),
                                    arith.constant(f32, 0.0),
                                )
                            )
                            a01 = arith.mulf(c_twopi, u1)
                            z0 = arith.mulf(r01, _cos_approx(a01))
                            z1 = arith.mulf(r01, _sin_approx(a01))
                            r23 = _ptx_sqrt_approx(
                                arith.maximumf(
                                    arith.mulf(c_neg2ln2, _ptx_lg2_approx(u2)),
                                    arith.constant(f32, 0.0),
                                )
                            )
                            z2 = arith.mulf(r23, _cos_approx(arith.mulf(c_twopi, u3)))

                            g3 = arith.muli(gid_idx, c3_idx)
                            c_s_lo = arith.constant(f32, -80.0)
                            c_s_hi = arith.constant(f32, 40.0)
                            c_2log2e = arith.constant(f32, 2.8853900817779268)
                            sz = []
                            for d_i, z_v in enumerate((z0, z1, z2)):
                                off_d = (
                                    g3 if d_i == 0 else arith.addi(g3, arith.constant(idx_ty, d_i))
                                )
                                ls = arith.minimumf(
                                    arith.maximumf(memref_d.load(s_ir, [off_d]), c_s_lo), c_s_hi
                                )
                                s2 = _ptx_ex2_approx(arith.mulf(ls, c_2log2e))
                                sz.append(arith.mulf(arith.mulf(s2, w), z_v))
                            sz0, sz1, sz2 = sz

                            g4_i64 = arith.shli(arith.extsi(i64, gid_i32), arith.constant(i64, 2))
                            qw, qx, qy, qz = _ptx_ld_global_v4_f32(q_ir, g4_i64)
                            qn2 = math_d.fma(
                                qw,
                                qw,
                                math_d.fma(qx, qx, math_d.fma(qy, qy, arith.mulf(qz, qz))),
                            )
                            inv_q = _ptx_rsqrt_approx(
                                arith.maximumf(qn2, arith.constant(f32, 1e-24))
                            )
                            qw = arith.mulf(qw, inv_q)
                            qx = arith.mulf(qx, inv_q)
                            qy = arith.mulf(qy, inv_q)
                            qz = arith.mulf(qz, inv_q)
                            xx = arith.mulf(c2_f, arith.mulf(qx, qx))
                            yy = arith.mulf(c2_f, arith.mulf(qy, qy))
                            zz = arith.mulf(c2_f, arith.mulf(qz, qz))
                            xy = arith.mulf(c2_f, arith.mulf(qx, qy))
                            xz = arith.mulf(c2_f, arith.mulf(qx, qz))
                            yz = arith.mulf(c2_f, arith.mulf(qy, qz))
                            wx = arith.mulf(c2_f, arith.mulf(qw, qx))
                            wy = arith.mulf(c2_f, arith.mulf(qw, qy))
                            wz = arith.mulf(c2_f, arith.mulf(qw, qz))
                            d0 = math_d.fma(
                                arith.subf(c1_f, arith.addf(yy, zz)),
                                sz0,
                                math_d.fma(
                                    arith.subf(xy, wz), sz1, arith.mulf(arith.addf(xz, wy), sz2)
                                ),
                            )
                            d1 = math_d.fma(
                                arith.addf(xy, wz),
                                sz0,
                                math_d.fma(
                                    arith.subf(c1_f, arith.addf(xx, zz)),
                                    sz1,
                                    arith.mulf(arith.subf(yz, wx), sz2),
                                ),
                            )
                            d2 = math_d.fma(
                                arith.subf(xz, wy),
                                sz0,
                                math_d.fma(
                                    arith.addf(yz, wx),
                                    sz1,
                                    arith.mulf(arith.subf(c1_f, arith.addf(xx, yy)), sz2),
                                ),
                            )
                            for d_i, dv in enumerate((d0, d1, d2)):
                                off_d = (
                                    g3 if d_i == 0 else arith.addi(g3, arith.constant(idx_ty, d_i))
                                )
                                memref_d.store(
                                    arith.addf(memref_d.load(mo_ir, [off_d]), dv), mo_ir, [off_d]
                                )
                            scf.yield_([])

                    if ol_ip is not None:
                        with ol_ip:
                            _emit_body()
                            scf.yield_([])
                    else:
                        _emit_body()
                    scf.yield_([])
                scf.yield_([])

        _run(s_in, q_in, o_in, sd_in, ns_in, na_in, m_out)

    out = mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_rows * 3,), jnp.float32),
        grid=(cdiv(n_rows, 256),),
        input_output_aliases={0: 0},
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(m_1d, s_1d, q_1d, o_1d, seed_1d, ns_1d, n_act_1d)
    return out.reshape(means.shape)
