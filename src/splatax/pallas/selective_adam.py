"""Pallas-Triton GPU SelectiveAdam (single-tensor and fused 6-tensor) kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu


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
    """Run in-place aliased Pallas-Triton selective Adam update on a float32 tensor."""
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
    block = 256

    def kernel(p_ref, g_ref, m_ref, v_ref, val_ref, lr_ref, op_ref, om_ref, ov_ref):
        pid = pl.program_id(0)
        offs = pid * jnp.int32(block) + jnp.arange(block, dtype=jnp.int32)
        in_b = offs < jnp.int32(n_elems)
        if has_valid:
            row = offs if row_dim == 1 else (offs // jnp.int32(row_dim))
            act = in_b & (plgpu.load(val_ref.at[row], mask=in_b, other=jnp.int8(0)) != 0)
            any_act = jnp.max(act.astype(jnp.int32)) > jnp.int32(0)
        else:
            act = in_b
            any_act = jnp.bool_(True)

        def _do_update(_):
            p = plgpu.load(p_ref.at[offs], mask=act, other=jnp.float32(0.0))
            m = plgpu.load(m_ref.at[offs], mask=act, other=jnp.float32(0.0))
            v = plgpu.load(v_ref.at[offs], mask=act, other=jnp.float32(0.0))
            g = plgpu.load(g_ref.at[offs], mask=act, other=jnp.float32(0.0))
            lr_s = lr_ref[0]
            m_new = jnp.float32(b1_py) * m + jnp.float32(om_b1_py) * g
            v_new = jnp.float32(b2_py) * v + jnp.float32(om_b2_py) * g * g
            p_new = p - lr_s * m_new / (jnp.sqrt(v_new) + jnp.float32(eps_py))
            plgpu.store(op_ref.at[offs], p_new, mask=act)
            plgpu.store(om_ref.at[offs], m_new, mask=act)
            plgpu.store(ov_ref.at[offs], v_new, mask=act)
            return None

        if has_valid:
            lax.cond(any_act, _do_update, lambda _: None, None)
        else:
            _do_update(None)

    op, om, ov = pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_elems,), jnp.float32),
            jax.ShapeDtypeStruct((n_elems,), jnp.float32),
            jax.ShapeDtypeStruct((n_elems,), jnp.float32),
        ),
        grid=(pl.cdiv(n_elems, block),),
        input_output_aliases={0: 0, 2: 1, 3: 2},
        compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=2),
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
    """Fused 6-tensor Pallas-Triton SelectiveAdam with flat coalesced CTAs & in-place aliasing."""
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
    block = 256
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
        ps = refs[0:k_act]
        gs = refs[k_act : 2 * k_act]
        ms = refs[2 * k_act : 3 * k_act]
        vs = refs[3 * k_act : 4 * k_act]
        val_ref = refs[4 * k_act]
        lrs_ref = refs[4 * k_act + 1]
        out_base = 4 * k_act + 2
        ops = refs[out_base : out_base + k_act]
        oms = refs[out_base + k_act : out_base + 2 * k_act]
        ovs = refs[out_base + 2 * k_act : out_base + 3 * k_act]

        pid = pl.program_id(0)

        def _update_slot(slot: int):
            local_pid = pid - jnp.int32(blk_starts[slot])
            e_dim = elems_act[slot]
            c_dim = cols_act[slot]
            orig_i = active_ids[slot]
            offs = local_pid * jnp.int32(block) + jnp.arange(block, dtype=jnp.int32)
            in_b = offs < jnp.int32(e_dim)
            if has_valid:
                row = offs if c_dim == 1 else (offs // jnp.int32(c_dim))
                act = in_b & (plgpu.load(val_ref.at[row], mask=in_b, other=jnp.int8(0)) != 0)
                any_act = jnp.max(act.astype(jnp.int32)) > jnp.int32(0)
            else:
                act = in_b
                any_act = jnp.bool_(True)

            def _do_update(_):
                pv = plgpu.load(ps[slot].at[offs], mask=act, other=jnp.float32(0.0))
                mv = plgpu.load(ms[slot].at[offs], mask=act, other=jnp.float32(0.0))
                vv = plgpu.load(vs[slot].at[offs], mask=act, other=jnp.float32(0.0))
                gv = plgpu.load(gs[slot].at[offs], mask=act, other=jnp.float32(0.0))
                lr_i = lrs_ref[orig_i]
                m_new = jnp.float32(b1_py) * mv + jnp.float32(om_b1_py) * gv
                v_new = jnp.float32(b2_py) * vv + jnp.float32(om_b2_py) * gv * gv
                p_new = pv - lr_i * m_new / (jnp.sqrt(v_new) + jnp.float32(eps_py))
                plgpu.store(ops[slot].at[offs], p_new, mask=act)
                plgpu.store(oms[slot].at[offs], m_new, mask=act)
                plgpu.store(ovs[slot].at[offs], v_new, mask=act)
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

    outs = pl.pallas_call(
        kernel,
        out_shape=out_specs,
        grid=(total_blks,),
        input_output_aliases=aliases,
        compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=2),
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


__all__ = ["selective_adam_fused6_pallas", "selective_adam_pallas"]
