"""Pallas Mosaic GPU SelectiveAdam (single-tensor and fused 6-tensor + trainer tail) kernels."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.experimental import pallas as pl
from jax.experimental.mosaic import gpu as mgpu
from jax.experimental.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, scf
from jaxlib.mlir.dialects import gpu as gpu_d
from jaxlib.mlir.dialects import math as math_d
from jaxlib.mlir.dialects import memref as memref_d

from .._constants import SH_C0
from ._mgpu import (
    _extract_splat,
    mgpu_any_cta,
    mgpu_arange,
    mgpu_call,
    mgpu_load,
    mgpu_program_id,
    mgpu_store,
)
from .sh import (
    _C1,
    _C2_0,
    _C2_2,
    _C2_2B,
    _C2_4,
    _C3_0,
    _C3_1,
    _C3_2A,
    _C3_2B,
    _C3_3A,
    _C3_3B,
    _C4_0,
    _C4_1,
    _C4_2A,
    _C4_2B,
    _C4_3A,
    _C4_3B,
    _C4_4A,
    _C4_4B,
)

_INV_SH_C0 = 1.0 / SH_C0


def selective_adam_pallas(
    param: Array,
    param_grad: Array,
    exp_avg: Array,
    exp_avg_sq: Array,
    valid: Array | None,
    lr: float | Array,
    b1: float,
    b2: float,
    eps: float,
) -> tuple[Array, Array, Array]:
    """Run in-place aliased Mosaic GPU selective Adam update on a float32 tensor."""
    n_rows = int(param.shape[0])
    n_elems = int(param.size)
    if n_elems == 0:
        return param, exp_avg, exp_avg_sq
    row_dim = n_elems // max(n_rows, 1)
    has_valid = valid is not None
    valid_arg = (
        jnp.zeros((1,), dtype=jnp.int8) if not has_valid else valid.astype(jnp.int8).reshape(-1)
    )
    lr_arr = jnp.asarray(lr, dtype=jnp.float32).reshape(1)
    b1_py = float(b1)
    b2_py = float(b2)
    om_b1_py = float(1.0 - b1)
    om_b2_py = float(1.0 - b2)
    eps_py = float(eps)
    block = 128

    def kernel(p_ref, g_ref, m_ref, v_ref, val_ref, lr_ref, op_ref, om_ref, ov_ref):
        pid = mgpu_program_id(0)
        offs = pid * jnp.int32(block) + mgpu_arange(block, dtype=jnp.int32)
        in_b = offs < jnp.int32(n_elems)
        if has_valid:
            row = offs if row_dim == 1 else (offs // jnp.int32(row_dim))
            act = in_b & (mgpu_load(val_ref, row, mask=in_b, other=0, upcast_i8_to_i32=True) != 0)
            any_act = mgpu_any_cta(act)
        else:
            act = in_b
            any_act = jnp.bool_(True)

        def _do_update(_):
            # Read & write aliased tensors solely via op_ref/om_ref/ov_ref to avoid noalias hazards.
            p = mgpu_load(op_ref, offs, mask=act, other=0.0)
            m = mgpu_load(om_ref, offs, mask=act, other=0.0)
            v = mgpu_load(ov_ref, offs, mask=act, other=0.0)
            g = mgpu_load(g_ref, offs, mask=act, other=0.0)
            lr_s = lr_ref[0]
            m_new = jnp.float32(b1_py) * m + jnp.float32(om_b1_py) * g
            v_new = jnp.float32(b2_py) * v + jnp.float32(om_b2_py) * g * g
            p_new = p - lr_s * m_new / (jnp.sqrt(v_new) + jnp.float32(eps_py))
            mgpu_store(op_ref, offs, p_new, mask=act)
            mgpu_store(om_ref, offs, m_new, mask=act)
            mgpu_store(ov_ref, offs, v_new, mask=act)
            return None

        if has_valid:
            lax.cond(any_act, _do_update, lambda _: None, None)
        else:
            _do_update(None)

    op, om, ov = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_elems,), jnp.float32),
            jax.ShapeDtypeStruct((n_elems,), jnp.float32),
            jax.ShapeDtypeStruct((n_elems,), jnp.float32),
        ),
        grid=(pl.cdiv(n_elems, block),),
        input_output_aliases={0: 0, 2: 1, 3: 2},
    )(
        param.astype(jnp.float32).reshape(-1),
        param_grad.astype(jnp.float32).reshape(-1),
        exp_avg.astype(jnp.float32).reshape(-1),
        exp_avg_sq.astype(jnp.float32).reshape(-1),
        valid_arg,
        lr_arr,
    )
    return op.reshape(param.shape), om.reshape(exp_avg.shape), ov.reshape(exp_avg_sq.shape)


def selective_adam_fused6_pallas(
    params: tuple[Array, Array, Array, Array, Array, Array],
    grads: tuple[Array, Array, Array, Array, Array, Array],
    exp_avgs: tuple[Array, Array, Array, Array, Array, Array],
    exp_avg_sqs: tuple[Array, Array, Array, Array, Array, Array],
    valid: Array | None,
    lrs: Array,
    b1: float,
    b2: float,
    eps: float,
) -> tuple[
    tuple[Array, Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array, Array],
]:
    """Fused 6-tensor Mosaic GPU SelectiveAdam with flat coalesced CTAs & in-place aliasing."""
    n_rows = int(params[0].shape[0])
    if n_rows == 0:
        return params, exp_avgs, exp_avg_sqs

    active_ids = [i for i in range(6) if int(params[i].size) > 0]
    if not active_ids:
        return params, exp_avgs, exp_avg_sqs

    k_act = len(active_ids)
    shapes = tuple(p.shape for p in params)
    elems_act = tuple(int(params[i].size) for i in active_ids)
    cols_act = tuple(elems_act[s] // n_rows for s in range(k_act))
    block = 128
    blks_act = tuple(pl.cdiv(e, block) for e in elems_act)
    blk_starts: list[int] = [0]
    for b_cnt in blks_act:
        blk_starts.append(blk_starts[-1] + b_cnt)
    total_blks = blk_starts[-1]

    has_valid = valid is not None
    valid_arg = (
        jnp.zeros((1,), dtype=jnp.int8) if not has_valid else valid.astype(jnp.int8).reshape(-1)
    )
    lrs_arr = jnp.asarray(lrs, dtype=jnp.float32).reshape(6)
    b1_py = float(b1)
    b2_py = float(b2)
    om_b1_py = float(1.0 - b1)
    om_b2_py = float(1.0 - b2)
    eps_py = float(eps)

    def kernel(*refs):
        gs = refs[k_act : 2 * k_act]
        val_ref = refs[4 * k_act]
        lrs_ref = refs[4 * k_act + 1]
        out_base = 4 * k_act + 2
        ops = refs[out_base : out_base + k_act]
        oms = refs[out_base + k_act : out_base + 2 * k_act]
        ovs = refs[out_base + 2 * k_act : out_base + 3 * k_act]

        pid = mgpu_program_id(0)

        def _update_slot(slot: int):
            local_pid = pid - jnp.int32(blk_starts[slot])
            e_dim = elems_act[slot]
            c_dim = cols_act[slot]
            orig_i = active_ids[slot]
            offs = local_pid * jnp.int32(block) + mgpu_arange(block, dtype=jnp.int32)
            in_b = offs < jnp.int32(e_dim)
            if has_valid:
                row = offs if c_dim == 1 else (offs // jnp.int32(c_dim))
                act = in_b & (
                    mgpu_load(val_ref, row, mask=in_b, other=0, upcast_i8_to_i32=True) != 0
                )
                any_act = mgpu_any_cta(act)
            else:
                act = in_b
                any_act = jnp.bool_(True)

            def _do_update(_):
                # Read & write aliased tensors solely via ops/oms/ovs to avoid noalias hazards.
                pv = mgpu_load(ops[slot], offs, mask=act, other=0.0)
                mv = mgpu_load(oms[slot], offs, mask=act, other=0.0)
                vv = mgpu_load(ovs[slot], offs, mask=act, other=0.0)
                gv = mgpu_load(gs[slot], offs, mask=act, other=0.0)
                lr_i = lrs_ref[orig_i]
                m_new = jnp.float32(b1_py) * mv + jnp.float32(om_b1_py) * gv
                v_new = jnp.float32(b2_py) * vv + jnp.float32(om_b2_py) * gv * gv
                p_new = pv - lr_i * m_new / (jnp.sqrt(v_new) + jnp.float32(eps_py))
                mgpu_store(ops[slot], offs, p_new, mask=act)
                mgpu_store(oms[slot], offs, m_new, mask=act)
                mgpu_store(ovs[slot], offs, v_new, mask=act)
                return None

            if has_valid:
                lax.cond(any_act, _do_update, lambda _: None, None)
            else:
                _do_update(None)
            return None

        def _dispatch(lo: int, hi: int):
            if lo + 1 == hi:
                return _update_slot(lo)
            mid = (lo + hi) // 2
            return lax.cond(
                pid < jnp.int32(blk_starts[mid]),
                lambda _: _dispatch(lo, mid),
                lambda _: _dispatch(mid, hi),
                None,
            )

        _dispatch(0, k_act)

    out_specs = tuple(
        jax.ShapeDtypeStruct((elems_act[s],), jnp.float32) for _ in range(3) for s in range(k_act)
    )
    aliases: dict[int, int] = {}
    for s in range(k_act):
        aliases[s] = s
        aliases[2 * k_act + s] = k_act + s
        aliases[3 * k_act + s] = 2 * k_act + s

    outs = mgpu_call(
        kernel,
        out_shape=out_specs,
        grid=(total_blks,),
        input_output_aliases=aliases,
    )(
        *(params[i].astype(jnp.float32).reshape(-1) for i in active_ids),
        *(grads[i].astype(jnp.float32).reshape(-1) for i in active_ids),
        *(exp_avgs[i].astype(jnp.float32).reshape(-1) for i in active_ids),
        *(exp_avg_sqs[i].astype(jnp.float32).reshape(-1) for i in active_ids),
        valid_arg,
        lrs_arr,
    )
    new_p = list(params)
    new_m = list(exp_avgs)
    new_v = list(exp_avg_sqs)
    for s, orig_i in enumerate(active_ids):
        new_p[orig_i] = outs[s].reshape(shapes[orig_i])
        new_m[orig_i] = outs[k_act + s].reshape(shapes[orig_i])
        new_v[orig_i] = outs[2 * k_act + s].reshape(shapes[orig_i])
    return (
        tuple(new_p),  # type: ignore[return-value]
        tuple(new_m),  # type: ignore[return-value]
        tuple(new_v),  # type: ignore[return-value]
    )


def prep_scales_opacities_pallas(scales_raw: Array, opacities_raw: Array) -> tuple[Array, Array]:
    """Compute ``(exp(scales_raw), sigmoid(opacities_raw))`` in a single Mosaic GPU kernel."""
    n_rows = int(opacities_raw.size)
    if n_rows == 0:
        return jnp.exp(scales_raw), jax.nn.sigmoid(opacities_raw)

    sc_flat = (
        scales_raw if scales_raw.dtype == jnp.float32 else scales_raw.astype(jnp.float32)
    ).reshape(-1)
    op_flat = (
        opacities_raw if opacities_raw.dtype == jnp.float32 else opacities_raw.astype(jnp.float32)
    ).reshape(-1)
    block = 128

    def kernel(sc_ref, op_ref, osc_ref, oop_ref):
        pid = mgpu_program_id(0)
        rows = pid * jnp.int32(block) + mgpu_arange(block, dtype=jnp.int32)
        in_r = rows < jnp.int32(n_rows)
        op = mgpu_load(op_ref, rows, mask=in_r, other=0.0)
        op_pos = op >= jnp.float32(0.0)
        e_m = jnp.exp(jnp.where(op_pos, -op, op))
        sig = jnp.where(
            op_pos, jnp.float32(1.0) / (jnp.float32(1.0) + e_m), e_m / (jnp.float32(1.0) + e_m)
        )
        mgpu_store(oop_ref, rows, sig, mask=in_r)
        for c in range(3):
            sc_c = mgpu_load(sc_ref, rows * jnp.int32(3) + jnp.int32(c), mask=in_r, other=0.0)
            mgpu_store(osc_ref, rows * jnp.int32(3) + jnp.int32(c), jnp.exp(sc_c), mask=in_r)

    osc, oop = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_rows * 3,), jnp.float32),
            jax.ShapeDtypeStruct((n_rows,), jnp.float32),
        ),
        grid=(pl.cdiv(n_rows, block),),
    )(sc_flat, op_flat)
    return osc.reshape(scales_raw.shape), oop.reshape(opacities_raw.shape)


def _mlir_sh_bases(dx: ir.Value, dy: ir.Value, dz: ir.Value, degree: int) -> list[ir.Value]:
    """Compute real SH bases ``bv[0..(degree+1)^2-1]`` in MLIR from an unnormalized direction."""
    f32 = ir.F32Type.get()
    c0 = arith.constant(f32, 0.0)
    c2 = arith.constant(f32, 2.0)
    n2 = arith.addf(
        arith.addf(arith.mulf(dx, dx), arith.mulf(dy, dy)),
        arith.mulf(dz, dz),
    )
    if_n = scf.IfOp(
        arith.cmpf(arith.CmpFPredicate.OGT, n2, arith.constant(f32, 1e-24)),
        [f32],
        has_else=True,
    )
    with ir.InsertionPoint(if_n.then_block):
        scf.yield_([math_d.rsqrt(n2)])
    with ir.InsertionPoint(if_n.else_block):
        scf.yield_([c0])
    inv_n = if_n.results[0]
    x = arith.mulf(dx, inv_n)
    y = arith.mulf(dy, inv_n)
    z = arith.mulf(dz, inv_n)

    bv: list[ir.Value] = [c0] * ((degree + 1) ** 2)
    bv[0] = arith.constant(f32, float(SH_C0))
    if degree >= 1:
        k_c1 = arith.constant(f32, float(_C1))
        k_mc1 = arith.constant(f32, float(-_C1))
        bv[1] = arith.mulf(k_mc1, y)
        bv[2] = arith.mulf(k_c1, z)
        bv[3] = arith.mulf(k_mc1, x)
    if degree >= 2:
        xx = arith.mulf(x, x)
        yy = arith.mulf(y, y)
        zz = arith.mulf(z, z)
        xy = arith.mulf(x, y)
        yz = arith.mulf(y, z)
        xz = arith.mulf(x, z)
        p1 = arith.subf(xx, yy)
        s1 = arith.mulf(c2, xy)
        k_c20 = arith.constant(f32, float(_C2_0))
        k_mc20 = arith.constant(f32, float(-_C2_0))
        z_c2 = arith.subf(
            arith.mulf(arith.constant(f32, float(_C2_2)), zz),
            arith.constant(f32, float(_C2_2B)),
        )
        bv[4] = arith.mulf(k_c20, xy)
        bv[5] = arith.mulf(k_mc20, yz)
        bv[6] = z_c2
        bv[7] = arith.mulf(k_mc20, xz)
        bv[8] = arith.mulf(arith.constant(f32, float(_C2_4)), p1)
        if degree >= 3:
            p2 = arith.subf(arith.mulf(x, p1), arith.mulf(y, s1))
            s2 = arith.addf(arith.mulf(x, s1), arith.mulf(y, p1))
            k_c30 = arith.constant(f32, float(_C3_0))
            k_c31 = arith.constant(f32, float(_C3_1))
            q32 = arith.addf(
                arith.mulf(arith.constant(f32, float(_C3_2A)), zz),
                arith.constant(f32, float(_C3_2B)),
            )
            q33 = arith.subf(
                arith.mulf(arith.constant(f32, float(_C3_3A)), zz),
                arith.constant(f32, float(_C3_3B)),
            )
            bv[9] = arith.mulf(k_c30, s2)
            bv[10] = arith.mulf(k_c31, arith.mulf(z, s1))
            bv[11] = arith.mulf(q32, y)
            bv[12] = arith.mulf(z, q33)
            bv[13] = arith.mulf(q32, x)
            bv[14] = arith.mulf(k_c31, arith.mulf(z, p1))
            bv[15] = arith.mulf(k_c30, p2)
            if degree >= 4:
                p3 = arith.subf(arith.mulf(x, p2), arith.mulf(y, s2))
                s3 = arith.addf(arith.mulf(x, s2), arith.mulf(y, p2))
                k_c40 = arith.constant(f32, float(_C4_0))
                k_c41 = arith.constant(f32, float(_C4_1))
                q42 = arith.subf(
                    arith.mulf(arith.constant(f32, float(_C4_2A)), zz),
                    arith.constant(f32, float(_C4_2B)),
                )
                q43 = arith.mulf(
                    z,
                    arith.addf(
                        arith.mulf(arith.constant(f32, float(_C4_3A)), zz),
                        arith.constant(f32, float(_C4_3B)),
                    ),
                )
                bv[16] = arith.mulf(k_c40, s3)
                bv[17] = arith.mulf(k_c41, arith.mulf(z, s2))
                bv[18] = arith.mulf(q42, s1)
                bv[19] = arith.mulf(q43, y)
                bv[20] = arith.subf(
                    arith.mulf(arith.constant(f32, float(_C4_4A)), arith.mulf(zz, q33)),
                    arith.mulf(arith.constant(f32, float(_C4_4B)), z_c2),
                )
                bv[21] = arith.mulf(q43, x)
                bv[22] = arith.mulf(q42, p1)
                bv[23] = arith.mulf(k_c41, arith.mulf(z, p2))
                bv[24] = arith.mulf(k_c40, p3)
    return bv


def _mlir_adam_elem(
    op_r: ir.Value,
    om_r: ir.Value,
    ov_r: ir.Value,
    idx_v: ir.Value,
    gv: ir.Value,
    lr_val: ir.Value,
    b1_c: ir.Value,
    omb1_c: ir.Value,
    b2_c: ir.Value,
    omb2_c: ir.Value,
    eps_c: ir.Value,
) -> ir.Value:
    pv = memref_d.load(op_r, [idx_v])
    mv_old = memref_d.load(om_r, [idx_v])
    vv_old = memref_d.load(ov_r, [idx_v])
    m_new = arith.addf(arith.mulf(b1_c, mv_old), arith.mulf(omb1_c, gv))
    v_new = arith.addf(arith.mulf(b2_c, vv_old), arith.mulf(omb2_c, arith.mulf(gv, gv)))
    p_new = arith.subf(
        pv, arith.divf(arith.mulf(lr_val, m_new), arith.addf(math_d.sqrt(v_new), eps_c))
    )
    memref_d.store(p_new, op_r, [idx_v])
    memref_d.store(m_new, om_r, [idx_v])
    memref_d.store(v_new, ov_r, [idx_v])
    return pv


def selective_adam_trainer_tail_pallas(
    params: tuple[Array, Array, Array, Array, Array, Array],
    grads: tuple[Array, Array, Array, Array, Array, Array],
    exp_avgs: tuple[Array, Array, Array, Array, Array, Array],
    exp_avg_sqs: tuple[Array, Array, Array, Array, Array, Array],
    *,
    scales_act: Array,
    opacities_act: Array,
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
) -> tuple[
    tuple[Array, Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array, Array],
    Array,
    Array,
    Array,
]:
    """Single-launch Mosaic GPU trainer tail: 32-row coalesced vis + stats + SH-N bwd + Adam."""
    n_rows = int(params[0].shape[0])
    if n_rows == 0:
        return params, exp_avgs, exp_avg_sqs, grad2d, count, radii_stat

    shapes = tuple(p.shape for p in params)
    d_shN = int(params[5].size) // max(n_rows, 1)
    has_shN = d_shN > 0
    num_shn_bands = d_shN // 3
    active_bands = min((sh_degree + 1) ** 2 - 1, num_shn_bands)
    active_elems = active_bands * 3
    need_shn_recon = bool(fuse_shN and has_shN and active_bands > 0)
    has_means_extra = g_means_extra is not None
    rows_per_cta = 32

    b1_py = float(b1)
    b2_py = float(b2)
    om_b1_py = float(1.0 - b1)
    om_b2_py = float(1.0 - b2)
    eps_py = float(eps)

    def kernel(*refs):
        # Inputs: 0..23=(p,g,m,v)*6, 24=sa, 25=oa, 26=rad, 27=ocp, 28=raw2d,
        #         29=g2d, 30=cnt, 31=rstat, 32=n_act, 33=lrs, 34=gm_extra
        gs = [refs[4 * k + 1] for k in range(6)]
        sa_ref, oa_ref, rad_ref, ocp_ref, raw2d_ref = (
            refs[24],
            refs[25],
            refs[26],
            refs[27],
            refs[28],
        )
        n_act_ref, lrs_ref, gm_extra_ref = refs[32], refs[33], refs[34]
        out_base = 35
        ops = [refs[out_base + 3 * k] for k in range(5)]
        oms = [refs[out_base + 3 * k + 1] for k in range(5)]
        ovs = [refs[out_base + 3 * k + 2] for k in range(5)]
        cur = out_base + 15
        if has_shN:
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
        s_vis_ref = refs[cur]
        cur += 1
        if need_shn_recon:
            s_has_vo_ref, s_means_ref, s_vo_ref, s_gshn_ref = refs[cur : cur + 4]
        else:
            s_has_vo_ref = s_means_ref = s_vo_ref = s_gshn_ref = None

        pid = mgpu_program_id(0)

        active_refs: list[Any] = []
        active_ref_types: list[Any] = []
        ridx: dict[str, int] = {}

        def _add_ref(name: str, ref: Any, *, writable: bool = False) -> None:
            ridx[name] = len(active_refs)
            active_refs.append(ref)
            active_ref_types.append(plgpu.RefType() if writable else plgpu.RefType(write=False))

        for k in range(5):
            _add_ref(f"g{k}", gs[k], writable=False)
            _add_ref(f"op{k}", ops[k], writable=True)
            _add_ref(f"om{k}", oms[k], writable=True)
            _add_ref(f"ov{k}", ovs[k], writable=True)
        _add_ref("rad", rad_ref, writable=False)
        _add_ref("lrs", lrs_ref, writable=False)
        _add_ref("s_vis", s_vis_ref, writable=True)
        if apply_exp_sigmoid:
            _add_ref("sa", sa_ref, writable=False)
            _add_ref("oa", oa_ref, writable=False)
        if fuse_stats:
            _add_ref("raw2d", raw2d_ref, writable=False)
            _add_ref("og2d", og2d_ref, writable=True)
            _add_ref("ocnt", ocnt_ref, writable=True)
            if need_radii_stat:
                _add_ref("orstat", orstat_ref, writable=True)
        if is_bucketed:
            _add_ref("n_act", n_act_ref, writable=False)
        if has_means_extra:
            _add_ref("gm_ex", gm_extra_ref, writable=False)
        if has_shN:
            _add_ref("op5", op_shn, writable=True)
            _add_ref("om5", om_shn, writable=True)
            _add_ref("ov5", ov_shn, writable=True)
            if not fuse_shN:
                _add_ref("g5", gs[5], writable=False)
            if need_shn_recon:
                _add_ref("ocp", ocp_ref, writable=False)
                _add_ref("s_has_vo", s_has_vo_ref, writable=True)
                _add_ref("s_means", s_means_ref, writable=True)
                _add_ref("s_vo", s_vo_ref, writable=True)
                _add_ref("s_gshn", s_gshn_ref, writable=True)

        @plgpu.inline_mgpu(
            arg_types=(*active_ref_types, plgpu.Layout.WG_SPLAT),
            return_type=(),
        )
        def _tail_mgpu(ctx, *ir_args):
            del ctx
            refs_ir = ir_args[:-1]
            pid_i32 = _extract_splat(ir_args[-1])

            def ir_r(name: str) -> ir.Value:
                return refs_ir[ridx[name]]

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            c0_i1 = arith.constant(i1, 0)
            c0_i32 = arith.constant(i32, 0)
            c3_i32 = arith.constant(i32, 3)
            c32_i32 = arith.constant(i32, 32)
            c96_i32 = arith.constant(i32, 96)
            c0_idx = arith.constant(idx_ty, 0)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c3_idx = arith.constant(idx_ty, 3)
            c4_idx = arith.constant(idx_ty, 4)
            c5_idx = arith.constant(idx_ty, 5)
            c0_f32 = arith.constant(f32, 0.0)
            c1_f32 = arith.constant(f32, 1.0)

            b1_c = arith.constant(f32, b1_py)
            omb1_c = arith.constant(f32, om_b1_py)
            b2_c = arith.constant(f32, b2_py)
            omb2_c = arith.constant(f32, om_b2_py)
            eps_c = arith.constant(f32, eps_py)
            k_sx = arith.constant(f32, float(scale_x))
            k_sy = arith.constant(f32, float(scale_y))
            k_inv_max_wh = arith.constant(f32, float(inv_max_wh))
            k_inv_sh_c0 = arith.constant(f32, float(_INV_SH_C0))

            g_base_i32 = arith.muli(pid_i32, c32_i32)
            g_base_idx = arith.index_cast(idx_ty, g_base_i32)
            c_n_rows_i32 = arith.constant(i32, n_rows)

            # 1. Visibility + DefaultStrategy stats (warp 0 handles all 32 rows coalesced)
            if_t32 = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32), [i1], has_else=True
            )
            with ir.InsertionPoint(if_t32.then_block):
                g_i32 = arith.addi(g_base_i32, tid_i32)
                in_act = arith.cmpi(arith.CmpIPredicate.slt, g_i32, c_n_rows_i32)
                if is_bucketed:
                    n_act_v = memref_d.load(ir_r("n_act"), [c0_idx])
                    in_act = arith.andi(in_act, arith.cmpi(arith.CmpIPredicate.slt, g_i32, n_act_v))
                if_in = scf.IfOp(in_act, [i1], has_else=True)
                with ir.InsertionPoint(if_in.then_block):
                    g_idx = arith.index_cast(idx_ty, g_i32)
                    g2_idx = arith.muli(g_idx, c2_idx)
                    rx = memref_d.load(ir_r("rad"), [g2_idx])
                    ry = memref_d.load(ir_r("rad"), [arith.addi(g2_idx, c1_idx)])
                    vis_row = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                    )
                    if fuse_stats:
                        if_vs = scf.IfOp(vis_row)
                        with ir.InsertionPoint(if_vs.then_block):
                            r2_r = ir_r("raw2d")
                            g2d_r = ir_r("og2d")
                            cnt_r = ir_r("ocnt")
                            gx = arith.mulf(memref_d.load(r2_r, [g2_idx]), k_sx)
                            gy = arith.mulf(memref_d.load(r2_r, [arith.addi(g2_idx, c1_idx)]), k_sy)
                            gnorm = math_d.sqrt(arith.addf(arith.mulf(gx, gx), arith.mulf(gy, gy)))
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
                                rmax_f = arith.mulf(
                                    arith.sitofp(f32, arith.maxsi(rx, ry)), k_inv_max_wh
                                )
                                memref_d.store(
                                    arith.maximumf(memref_d.load(rst_r, [g_idx]), rmax_f),
                                    rst_r,
                                    [g_idx],
                                )
                            scf.yield_([])
                    scf.yield_([vis_row])
                with ir.InsertionPoint(if_in.else_block):
                    scf.yield_([c0_i1])
                v_out = if_in.results[0]
                memref_d.store(arith.extui(i32, v_out), ir_r("s_vis"), [tid])
                scf.yield_([v_out])
            with ir.InsertionPoint(if_t32.else_block):
                scf.yield_([c0_i1])

            any_vis = mgpu.utils.inline_ptx(
                f"bar.red.or.pred $0, $1, {mgpu.utils.WARPGROUP_SIZE}, $2;",
                mgpu.utils.warpgroup_barrier_idx(sync=False),
                if_t32.results[0],
                result_types=i1,
                has_side_effects=True,
                convergent=True,
            )

            s_vis_r = ir_r("s_vis")
            lrs_r = ir_r("lrs")

            def _row_visible(row_i32: ir.Value) -> ir.Value:
                return arith.cmpi(
                    arith.CmpIPredicate.ne,
                    memref_d.load(s_vis_r, [arith.index_cast(idx_ty, row_i32)]),
                    c0_i32,
                )

            # 2. All-CTA coalesced linear passes
            if_any = scf.IfOp(any_vis)
            with ir.InsertionPoint(if_any.then_block):
                lr0 = memref_d.load(lrs_r, [c0_idx])
                lr1 = memref_d.load(lrs_r, [c1_idx])
                lr2 = memref_d.load(lrs_r, [c2_idx])
                lr3 = memref_d.load(lrs_r, [c3_idx])
                lr4 = memref_d.load(lrs_r, [c4_idx])

                base_3 = arith.muli(g_base_idx, c3_idx)
                base_4 = arith.muli(g_base_idx, c4_idx)

                # Pass A: means (tid 0..95) + opacities (tid 96..127)
                if_pa = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c96_i32), has_else=True
                )
                with ir.InsertionPoint(if_pa.then_block):
                    r_m = arith.divui(tid_i32, c3_i32)
                    if_vm = scf.IfOp(_row_visible(r_m))
                    with ir.InsertionPoint(if_vm.then_block):
                        idx_m = arith.addi(base_3, tid)
                        gv_m = memref_d.load(ir_r("g0"), [idx_m])
                        if has_means_extra:
                            gv_m = arith.addf(gv_m, memref_d.load(ir_r("gm_ex"), [idx_m]))
                        pv_m = _mlir_adam_elem(
                            ir_r("op0"),
                            ir_r("om0"),
                            ir_r("ov0"),
                            idx_m,
                            gv_m,
                            lr0,
                            b1_c,
                            omb1_c,
                            b2_c,
                            omb2_c,
                            eps_c,
                        )
                        if need_shn_recon:
                            memref_d.store(pv_m, ir_r("s_means"), [tid])
                        scf.yield_([])
                    scf.yield_([])
                with ir.InsertionPoint(if_pa.else_block):
                    r_o = arith.subi(tid_i32, c96_i32)
                    if_vo = scf.IfOp(_row_visible(r_o))
                    with ir.InsertionPoint(if_vo.then_block):
                        idx_o = arith.addi(g_base_idx, arith.index_cast(idx_ty, r_o))
                        gv_o = memref_d.load(ir_r("g3"), [idx_o])
                        if apply_exp_sigmoid:
                            oa_v = memref_d.load(ir_r("oa"), [idx_o])
                            gv_o = arith.mulf(gv_o, arith.mulf(oa_v, arith.subf(c1_f32, oa_v)))
                        _mlir_adam_elem(
                            ir_r("op3"),
                            ir_r("om3"),
                            ir_r("ov3"),
                            idx_o,
                            gv_o,
                            lr3,
                            b1_c,
                            omb1_c,
                            b2_c,
                            omb2_c,
                            eps_c,
                        )
                        scf.yield_([])
                    scf.yield_([])

                # Pass B: scales (tid 0..95)
                if_pb = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c96_i32))
                with ir.InsertionPoint(if_pb.then_block):
                    r_s = arith.divui(tid_i32, c3_i32)
                    if_vs_p = scf.IfOp(_row_visible(r_s))
                    with ir.InsertionPoint(if_vs_p.then_block):
                        idx_s = arith.addi(base_3, tid)
                        gv_s = memref_d.load(ir_r("g1"), [idx_s])
                        if apply_exp_sigmoid:
                            gv_s = arith.mulf(gv_s, memref_d.load(ir_r("sa"), [idx_s]))
                        _mlir_adam_elem(
                            ir_r("op1"),
                            ir_r("om1"),
                            ir_r("ov1"),
                            idx_s,
                            gv_s,
                            lr1,
                            b1_c,
                            omb1_c,
                            b2_c,
                            omb2_c,
                            eps_c,
                        )
                        scf.yield_([])
                    scf.yield_([])

                # Pass C: quats (all 128 threads)
                r_q = arith.shrui(tid_i32, arith.constant(i32, 2))
                if_vq = scf.IfOp(_row_visible(r_q))
                with ir.InsertionPoint(if_vq.then_block):
                    idx_q = arith.addi(base_4, tid)
                    _mlir_adam_elem(
                        ir_r("op2"),
                        ir_r("om2"),
                        ir_r("ov2"),
                        idx_q,
                        memref_d.load(ir_r("g2"), [idx_q]),
                        lr2,
                        b1_c,
                        omb1_c,
                        b2_c,
                        omb2_c,
                        eps_c,
                    )
                    scf.yield_([])

                # Pass D: sh0 (tid 0..95)
                if_pd = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c96_i32))
                with ir.InsertionPoint(if_pd.then_block):
                    r_0 = arith.divui(tid_i32, c3_i32)
                    if_v0 = scf.IfOp(_row_visible(r_0))
                    with ir.InsertionPoint(if_v0.then_block):
                        idx_0 = arith.addi(base_3, tid)
                        gv_0 = memref_d.load(ir_r("g4"), [idx_0])
                        if need_shn_recon:
                            memref_d.store(arith.mulf(gv_0, k_inv_sh_c0), ir_r("s_vo"), [tid])
                        _mlir_adam_elem(
                            ir_r("op4"),
                            ir_r("om4"),
                            ir_r("ov4"),
                            idx_0,
                            gv_0,
                            lr4,
                            b1_c,
                            omb1_c,
                            b2_c,
                            omb2_c,
                            eps_c,
                        )
                        scf.yield_([])
                    scf.yield_([])

                # 3. Pass E: coalesced linear shN update (with optional SH-N reconstruction)
                if has_shN:
                    if need_shn_recon:
                        gpu_d.barrier()
                        s_hvo_r = ir_r("s_has_vo")
                        s_mn_r = ir_r("s_means")
                        s_vo_r = ir_r("s_vo")
                        s_gshn_r = ir_r("s_gshn")
                        ocp_r = ir_r("ocp")
                        ocx = memref_d.load(ocp_r, [c0_idx])
                        ocy = memref_d.load(ocp_r, [c1_idx])
                        ocz = memref_d.load(ocp_r, [c2_idx])

                        if_sh_w = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32))
                        with ir.InsertionPoint(if_sh_w.then_block):
                            memref_d.store(c0_i32, s_hvo_r, [tid])
                            if_vsh = scf.IfOp(_row_visible(tid_i32))
                            with ir.InsertionPoint(if_vsh.then_block):
                                row3_idx = arith.muli(tid, c3_idx)
                                vo0 = memref_d.load(s_vo_r, [row3_idx])
                                vo1 = memref_d.load(s_vo_r, [arith.addi(row3_idx, c1_idx)])
                                vo2 = memref_d.load(s_vo_r, [arith.addi(row3_idx, c2_idx)])
                                nz_vo = arith.ori(
                                    arith.ori(
                                        arith.cmpf(arith.CmpFPredicate.UNE, vo0, c0_f32),
                                        arith.cmpf(arith.CmpFPredicate.UNE, vo1, c0_f32),
                                    ),
                                    arith.cmpf(arith.CmpFPredicate.UNE, vo2, c0_f32),
                                )
                                if_nz = scf.IfOp(nz_vo)
                                with ir.InsertionPoint(if_nz.then_block):
                                    memref_d.store(arith.constant(i32, 1), s_hvo_r, [tid])
                                    m0 = memref_d.load(s_mn_r, [row3_idx])
                                    m1 = memref_d.load(s_mn_r, [arith.addi(row3_idx, c1_idx)])
                                    m2 = memref_d.load(s_mn_r, [arith.addi(row3_idx, c2_idx)])
                                    bv = _mlir_sh_bases(
                                        arith.addf(m0, ocx),
                                        arith.addf(m1, ocy),
                                        arith.addf(m2, ocz),
                                        sh_degree,
                                    )
                                    sm_row_base = arith.muli(
                                        tid, arith.constant(idx_ty, active_elems)
                                    )
                                    for k_b in range(1, active_bands + 1):
                                        bvk = bv[k_b]
                                        sm_off = (
                                            sm_row_base
                                            if k_b == 1
                                            else arith.addi(
                                                sm_row_base,
                                                arith.constant(idx_ty, (k_b - 1) * 3),
                                            )
                                        )
                                        memref_d.store(arith.mulf(bvk, vo0), s_gshn_r, [sm_off])
                                        memref_d.store(
                                            arith.mulf(bvk, vo1),
                                            s_gshn_r,
                                            [arith.addi(sm_off, c1_idx)],
                                        )
                                        memref_d.store(
                                            arith.mulf(bvk, vo2),
                                            s_gshn_r,
                                            [arith.addi(sm_off, c2_idx)],
                                        )
                                    scf.yield_([])
                                scf.yield_([])
                            scf.yield_([])
                        gpu_d.barrier()

                    lr_shn = memref_d.load(lrs_r, [c5_idx])
                    block_rows = arith.minsi(c32_i32, arith.subi(c_n_rows_i32, g_base_i32))
                    c_d_shn_i32 = arith.constant(i32, d_shN)
                    block_elems = arith.muli(block_rows, c_d_shn_i32)
                    base_off = arith.muli(g_base_idx, arith.constant(idx_ty, d_shN))
                    op5_r, om5_r, ov5_r = ir_r("op5"), ir_r("om5"), ir_r("ov5")

                    while_op = scf.WhileOp([i32], [tid_i32])
                    before_b = while_op.before.blocks.append(i32)
                    after_b = while_op.after.blocks.append(i32)
                    with ir.InsertionPoint(before_b):
                        k_b = before_b.arguments[0]
                        scf.ConditionOp(
                            arith.cmpi(arith.CmpIPredicate.slt, k_b, block_elems), [k_b]
                        )
                    with ir.InsertionPoint(after_b):
                        k_val = after_b.arguments[0]
                        r_n = arith.divui(k_val, c_d_shn_i32)
                        if_vn = scf.IfOp(_row_visible(r_n))
                        with ir.InsertionPoint(if_vn.then_block):
                            g_idx_n = arith.addi(base_off, arith.index_cast(idx_ty, k_val))
                            if need_shn_recon:
                                col_n = arith.subi(k_val, arith.muli(r_n, c_d_shn_i32))
                                has_v = arith.cmpi(
                                    arith.CmpIPredicate.ne,
                                    memref_d.load(
                                        ir_r("s_has_vo"), [arith.index_cast(idx_ty, r_n)]
                                    ),
                                    c0_i32,
                                )
                                in_e = arith.cmpi(
                                    arith.CmpIPredicate.slt,
                                    col_n,
                                    arith.constant(i32, active_elems),
                                )
                                if_gv = scf.IfOp(arith.andi(has_v, in_e), [f32], has_else=True)
                                with ir.InsertionPoint(if_gv.then_block):
                                    sm_idx = arith.addi(
                                        arith.muli(
                                            arith.index_cast(idx_ty, r_n),
                                            arith.constant(idx_ty, active_elems),
                                        ),
                                        arith.index_cast(idx_ty, col_n),
                                    )
                                    scf.yield_([memref_d.load(ir_r("s_gshn"), [sm_idx])])
                                with ir.InsertionPoint(if_gv.else_block):
                                    scf.yield_([c0_f32])
                                gv_n = if_gv.results[0]
                            elif fuse_shN:
                                gv_n = c0_f32
                            else:
                                gv_n = memref_d.load(ir_r("g5"), [g_idx_n])
                            _mlir_adam_elem(
                                op5_r,
                                om5_r,
                                ov5_r,
                                g_idx_n,
                                gv_n,
                                lr_shn,
                                b1_c,
                                omb1_c,
                                b2_c,
                                omb2_c,
                                eps_c,
                            )
                            scf.yield_([])
                        scf.yield_([arith.addi(k_val, arith.constant(i32, 128))])
                scf.yield_([])

        _tail_mgpu(*active_refs, pid)

    scratch_list: list[Any] = [plgpu.SMEM((rows_per_cta,), jnp.int32)]
    if need_shn_recon:
        scratch_list.extend(
            (
                plgpu.SMEM((rows_per_cta,), jnp.int32),
                plgpu.SMEM((rows_per_cta * 3,), jnp.float32),
                plgpu.SMEM((rows_per_cta * 3,), jnp.float32),
                plgpu.SMEM((rows_per_cta * max(active_elems, 1),), jnp.float32),
            )
        )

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
        out_specs_list.extend(jax.ShapeDtypeStruct((n_el,), jnp.float32) for _ in range(3))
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
    for k, (p, g, m, v) in enumerate(zip(params, grads, exp_avgs, exp_avg_sqs)):
        if k == 5 and not has_shN:
            flat_args.extend((dummy1, dummy1, dummy1, dummy1))
        else:
            g_arg = (
                dummy1
                if (k == 5 and fuse_shN)
                else (g if g.dtype == jnp.float32 else g.astype(jnp.float32)).reshape(-1)
            )
            flat_args.extend(
                (
                    (p if p.dtype == jnp.float32 else p.astype(jnp.float32)).reshape(-1),
                    g_arg,
                    (m if m.dtype == jnp.float32 else m.astype(jnp.float32)).reshape(-1),
                    (v if v.dtype == jnp.float32 else v.astype(jnp.float32)).reshape(-1),
                )
            )
    flat_args.append(
        (scales_act if scales_act.dtype == jnp.float32 else scales_act.astype(jnp.float32)).reshape(
            -1
        )
        if apply_exp_sigmoid
        else dummy1
    )
    flat_args.append(
        (
            opacities_act
            if opacities_act.dtype == jnp.float32
            else opacities_act.astype(jnp.float32)
        ).reshape(-1)
        if apply_exp_sigmoid
        else dummy1
    )
    flat_args.append((radii if radii.dtype == jnp.int32 else radii.astype(jnp.int32)).reshape(-1))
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
    flat_args.append(jnp.asarray(n_active, dtype=jnp.int32).reshape(1))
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

    outs = mgpu_call(
        kernel,
        out_shape=tuple(out_specs_list),
        grid=(pl.cdiv(n_rows, rows_per_cta),),
        input_output_aliases=aliases,
        scratch_types=tuple(scratch_list),
    )(*flat_args)

    p_outs, m_outs, v_outs = [], [], []
    out_idx = 0
    for k in range(6):
        if k == 5 and not has_shN:
            p_outs.append(params[5])
            m_outs.append(exp_avgs[5])
            v_outs.append(exp_avg_sqs[5])
        else:
            p_outs.append(outs[out_idx].reshape(shapes[k]))
            m_outs.append(outs[out_idx + 1].reshape(shapes[k]))
            v_outs.append(outs[out_idx + 2].reshape(shapes[k]))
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


__all__ = [
    "prep_scales_opacities_pallas",
    "selective_adam_fused6_pallas",
    "selective_adam_pallas",
    "selective_adam_trainer_tail_pallas",
]
