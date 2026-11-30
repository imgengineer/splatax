"""CuTe DSL selective Adam kernel matching gsplat's AdamCUDA.cu."""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from jax import Array


@cute.kernel
def _selective_adam_kernel(
    param: cute.Tensor,
    grad: cute.Tensor,
    exp_avg: cute.Tensor,
    exp_avg_sq: cute.Tensor,
    valid: cute.Tensor,
    lr_t: cute.Tensor,
    n_elems: int,
    row_dim: int,
    b1: float,
    b2: float,
    eps: float,
    has_valid: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    idx = bidx * 256 + tid
    if idx < n_elems:
        active = True
        if cutlass.const_expr(has_valid):
            active = valid[idx // row_dim] != 0
        if active:
            g = grad[idx]
            m = b1 * exp_avg[idx] + (1.0 - b1) * g
            v = b2 * exp_avg_sq[idx] + (1.0 - b2) * g * g
            param[idx] = param[idx] - lr_t[0] * m / (cute.sqrt(v) + eps)
            exp_avg[idx] = m
            exp_avg_sq[idx] = v


@cute.jit
def launch_selective_adam(
    stream: cuda.CUstream,
    param: cute.Tensor,
    grad: cute.Tensor,
    exp_avg: cute.Tensor,
    exp_avg_sq: cute.Tensor,
    valid: cute.Tensor,
    lr_t: cute.Tensor,
    *,
    n_elems: int,
    row_dim: int,
    b1: float,
    b2: float,
    eps: float,
    has_valid: cutlass.Constexpr,
):
    _selective_adam_kernel(
        param, grad, exp_avg, exp_avg_sq, valid, lr_t, n_elems, row_dim, b1, b2, eps, has_valid
    ).launch(grid=[(n_elems + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_selective_adam_call(
    n_elems: int,
    row_dim: int,
    b1: float,
    b2: float,
    eps: float,
    has_valid: bool,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_selective_adam,
        compile_key=launch_selective_adam,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((n_elems,), jnp.float32),
            jax.ShapeDtypeStruct((n_elems,), jnp.float32),
            jax.ShapeDtypeStruct((n_elems,), jnp.float32),
        ),
        input_output_aliases={0: 0, 2: 1, 3: 2},
        use_static_tensors=True,
        n_elems=n_elems,
        row_dim=row_dim,
        b1=b1,
        b2=b2,
        eps=eps,
        has_valid=has_valid,
    )


def selective_adam_cute(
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
    """Run CuTe selective Adam update on flat float32 buffers with in-place buffer aliasing."""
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
    call = _get_selective_adam_call(n_elems, row_dim, float(b1), float(b2), float(eps), has_valid)
    p_out, m_out, v_out = call(
        param.astype(jnp.float32).reshape(-1),
        param_grad.astype(jnp.float32).reshape(-1),
        exp_avg.astype(jnp.float32).reshape(-1),
        exp_avg_sq.astype(jnp.float32).reshape(-1),
        valid_arg,
        lr_arr,
    )
    return p_out.reshape(param.shape), m_out.reshape(exp_avg.shape), v_out.reshape(exp_avg_sq.shape)


@cute.kernel
def _selective_adam_fused6_kernel(
    p0: cute.Tensor,
    g0: cute.Tensor,
    m0: cute.Tensor,
    v0: cute.Tensor,
    p1: cute.Tensor,
    g1: cute.Tensor,
    m1: cute.Tensor,
    v1: cute.Tensor,
    p2: cute.Tensor,
    g2: cute.Tensor,
    m2: cute.Tensor,
    v2: cute.Tensor,
    p3: cute.Tensor,
    g3: cute.Tensor,
    m3: cute.Tensor,
    v3: cute.Tensor,
    p4: cute.Tensor,
    g4: cute.Tensor,
    m4: cute.Tensor,
    v4: cute.Tensor,
    p5: cute.Tensor,
    g5: cute.Tensor,
    m5: cute.Tensor,
    v5: cute.Tensor,
    valid: cute.Tensor,
    lrs: cute.Tensor,  # [6] f32
    op0: cute.Tensor,
    om0: cute.Tensor,
    ov0: cute.Tensor,
    op1: cute.Tensor,
    om1: cute.Tensor,
    ov1: cute.Tensor,
    op2: cute.Tensor,
    om2: cute.Tensor,
    ov2: cute.Tensor,
    op3: cute.Tensor,
    om3: cute.Tensor,
    ov3: cute.Tensor,
    op4: cute.Tensor,
    om4: cute.Tensor,
    ov4: cute.Tensor,
    op5: cute.Tensor,
    om5: cute.Tensor,
    ov5: cute.Tensor,
    e0: int,
    e1: int,
    e2: int,
    e3: int,
    e4: int,
    e5: int,
    d0: cutlass.Constexpr,
    d1: cutlass.Constexpr,
    d2: cutlass.Constexpr,
    d3: cutlass.Constexpr,
    d4: cutlass.Constexpr,
    d5: cutlass.Constexpr,
    b1: float,
    b2: float,
    eps: float,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    idx = bidx * 256 + tid
    o1 = e0
    o2 = o1 + e1
    o3 = o2 + e2
    o4 = o3 + e3
    o5 = o4 + e4
    total = o5 + e5
    if idx < total:
        one_m_b1 = cute.Float32(1.0) - b1
        one_m_b2 = cute.Float32(1.0) - b2
        if idx < o1:
            pv = p0[idx]
            mv_old = m0[idx]
            vv_old = v0[idx]
            if valid[idx // d0] != 0:
                gv = g0[idx]
                mv = b1 * mv_old + one_m_b1 * gv
                vv = b2 * vv_old + one_m_b2 * gv * gv
                op0[idx] = pv - lrs[0] * mv * cute.arch.rcp_approx(cute.sqrt(vv) + eps)
                om0[idx] = mv
                ov0[idx] = vv
            else:
                op0[idx] = pv
                om0[idx] = mv_old
                ov0[idx] = vv_old
        elif idx < o2:
            j = idx - o1
            pv = p1[j]
            mv_old = m1[j]
            vv_old = v1[j]
            if valid[j // d1] != 0:
                gv = g1[j]
                mv = b1 * mv_old + one_m_b1 * gv
                vv = b2 * vv_old + one_m_b2 * gv * gv
                op1[j] = pv - lrs[1] * mv * cute.arch.rcp_approx(cute.sqrt(vv) + eps)
                om1[j] = mv
                ov1[j] = vv
            else:
                op1[j] = pv
                om1[j] = mv_old
                ov1[j] = vv_old
        elif idx < o3:
            j = idx - o2
            pv = p2[j]
            mv_old = m2[j]
            vv_old = v2[j]
            if valid[j // d2] != 0:
                gv = g2[j]
                mv = b1 * mv_old + one_m_b1 * gv
                vv = b2 * vv_old + one_m_b2 * gv * gv
                op2[j] = pv - lrs[2] * mv * cute.arch.rcp_approx(cute.sqrt(vv) + eps)
                om2[j] = mv
                ov2[j] = vv
            else:
                op2[j] = pv
                om2[j] = mv_old
                ov2[j] = vv_old
        elif idx < o4:
            j = idx - o3
            pv = p3[j]
            mv_old = m3[j]
            vv_old = v3[j]
            if valid[j // d3] != 0:
                gv = g3[j]
                mv = b1 * mv_old + one_m_b1 * gv
                vv = b2 * vv_old + one_m_b2 * gv * gv
                op3[j] = pv - lrs[3] * mv * cute.arch.rcp_approx(cute.sqrt(vv) + eps)
                om3[j] = mv
                ov3[j] = vv
            else:
                op3[j] = pv
                om3[j] = mv_old
                ov3[j] = vv_old
        elif idx < o5:
            j = idx - o4
            pv = p4[j]
            mv_old = m4[j]
            vv_old = v4[j]
            if valid[j // d4] != 0:
                gv = g4[j]
                mv = b1 * mv_old + one_m_b1 * gv
                vv = b2 * vv_old + one_m_b2 * gv * gv
                op4[j] = pv - lrs[4] * mv * cute.arch.rcp_approx(cute.sqrt(vv) + eps)
                om4[j] = mv
                ov4[j] = vv
            else:
                op4[j] = pv
                om4[j] = mv_old
                ov4[j] = vv_old
        else:
            j = idx - o5
            pv = p5[j]
            mv_old = m5[j]
            vv_old = v5[j]
            if valid[j // d5] != 0:
                gv = g5[j]
                mv = b1 * mv_old + one_m_b1 * gv
                vv = b2 * vv_old + one_m_b2 * gv * gv
                op5[j] = pv - lrs[5] * mv * cute.arch.rcp_approx(cute.sqrt(vv) + eps)
                om5[j] = mv
                ov5[j] = vv
            else:
                op5[j] = pv
                om5[j] = mv_old
                ov5[j] = vv_old


@cute.jit
def launch_selective_adam_fused6(
    stream: cuda.CUstream,
    p0: cute.Tensor,
    g0: cute.Tensor,
    m0: cute.Tensor,
    v0: cute.Tensor,
    p1: cute.Tensor,
    g1: cute.Tensor,
    m1: cute.Tensor,
    v1: cute.Tensor,
    p2: cute.Tensor,
    g2: cute.Tensor,
    m2: cute.Tensor,
    v2: cute.Tensor,
    p3: cute.Tensor,
    g3: cute.Tensor,
    m3: cute.Tensor,
    v3: cute.Tensor,
    p4: cute.Tensor,
    g4: cute.Tensor,
    m4: cute.Tensor,
    v4: cute.Tensor,
    p5: cute.Tensor,
    g5: cute.Tensor,
    m5: cute.Tensor,
    v5: cute.Tensor,
    valid: cute.Tensor,
    lrs: cute.Tensor,
    op0: cute.Tensor,
    om0: cute.Tensor,
    ov0: cute.Tensor,
    op1: cute.Tensor,
    om1: cute.Tensor,
    ov1: cute.Tensor,
    op2: cute.Tensor,
    om2: cute.Tensor,
    ov2: cute.Tensor,
    op3: cute.Tensor,
    om3: cute.Tensor,
    ov3: cute.Tensor,
    op4: cute.Tensor,
    om4: cute.Tensor,
    ov4: cute.Tensor,
    op5: cute.Tensor,
    om5: cute.Tensor,
    ov5: cute.Tensor,
    *,
    e0: int,
    e1: int,
    e2: int,
    e3: int,
    e4: int,
    e5: int,
    d0: cutlass.Constexpr,
    d1: cutlass.Constexpr,
    d2: cutlass.Constexpr,
    d3: cutlass.Constexpr,
    d4: cutlass.Constexpr,
    d5: cutlass.Constexpr,
    b1: float,
    b2: float,
    eps: float,
):
    total = e0 + e1 + e2 + e3 + e4 + e5
    if total > 0:
        l0 = cute.make_layout(e0)
        l1 = cute.make_layout(e1)
        l2 = cute.make_layout(e2)
        l3 = cute.make_layout(e3)
        l4 = cute.make_layout(e4)
        l5 = cute.make_layout(e5)
        _selective_adam_fused6_kernel(
            cute.make_tensor(p0.iterator, l0),
            cute.make_tensor(g0.iterator, l0),
            cute.make_tensor(m0.iterator, l0),
            cute.make_tensor(v0.iterator, l0),
            cute.make_tensor(p1.iterator, l1),
            cute.make_tensor(g1.iterator, l1),
            cute.make_tensor(m1.iterator, l1),
            cute.make_tensor(v1.iterator, l1),
            cute.make_tensor(p2.iterator, l2),
            cute.make_tensor(g2.iterator, l2),
            cute.make_tensor(m2.iterator, l2),
            cute.make_tensor(v2.iterator, l2),
            cute.make_tensor(p3.iterator, l3),
            cute.make_tensor(g3.iterator, l3),
            cute.make_tensor(m3.iterator, l3),
            cute.make_tensor(v3.iterator, l3),
            cute.make_tensor(p4.iterator, l4),
            cute.make_tensor(g4.iterator, l4),
            cute.make_tensor(m4.iterator, l4),
            cute.make_tensor(v4.iterator, l4),
            cute.make_tensor(p5.iterator, l5),
            cute.make_tensor(g5.iterator, l5),
            cute.make_tensor(m5.iterator, l5),
            cute.make_tensor(v5.iterator, l5),
            valid,
            lrs,
            cute.make_tensor(op0.iterator, l0),
            cute.make_tensor(om0.iterator, l0),
            cute.make_tensor(ov0.iterator, l0),
            cute.make_tensor(op1.iterator, l1),
            cute.make_tensor(om1.iterator, l1),
            cute.make_tensor(ov1.iterator, l1),
            cute.make_tensor(op2.iterator, l2),
            cute.make_tensor(om2.iterator, l2),
            cute.make_tensor(ov2.iterator, l2),
            cute.make_tensor(op3.iterator, l3),
            cute.make_tensor(om3.iterator, l3),
            cute.make_tensor(ov3.iterator, l3),
            cute.make_tensor(op4.iterator, l4),
            cute.make_tensor(om4.iterator, l4),
            cute.make_tensor(ov4.iterator, l4),
            cute.make_tensor(op5.iterator, l5),
            cute.make_tensor(om5.iterator, l5),
            cute.make_tensor(ov5.iterator, l5),
            e0,
            e1,
            e2,
            e3,
            e4,
            e5,
            d0,
            d1,
            d2,
            d3,
            d4,
            d5,
            b1,
            b2,
            eps,
        ).launch(grid=[(total + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_selective_adam_fused6_call(
    shapes: tuple[tuple[int, ...], ...],
    es: tuple[int, ...],
    ds: tuple[int, ...],
    b1: float,
    b2: float,
    eps: float,
):
    from cutlass.jax import cutlass_call

    out_specs = tuple(
        jax.ShapeDtypeStruct(sh if e > 0 else (1,), jnp.float32)
        for sh, e in zip(shapes, es)
        for _ in range(3)
    )
    # Out-of-place outputs avoid XLA CopyInsertion inserting 24+ full-tensor
    # memcpy128 kernels around aliased FFI custom-calls on donated inputs.
    return cutlass_call(
        launch_selective_adam_fused6,
        compile_key=launch_selective_adam_fused6,
        output_shape_dtype=out_specs,
        use_static_tensors=True,
        e0=es[0],
        e1=es[1],
        e2=es[2],
        e3=es[3],
        e4=es[4],
        e5=es[5],
        d0=ds[0],
        d1=ds[1],
        d2=ds[2],
        d3=ds[3],
        d4=ds[4],
        d5=ds[5],
        b1=b1,
        b2=b2,
        eps=eps,
    )


def selective_adam_fused6_cute(
    params: tuple[Array, Array, Array, Array, Array, Array],
    grads: tuple[Array, Array, Array, Array, Array, Array],
    exp_avgs: tuple[Array, Array, Array, Array, Array, Array],
    exp_avg_sqs: tuple[Array, Array, Array, Array, Array, Array],
    valid: Array,
    lrs: Array,
    b1: float,
    b2: float,
    eps: float,
) -> tuple[
    tuple[Array, ...],
    tuple[Array, ...],
    tuple[Array, ...],
]:
    """Fused single-launch CuTe SelectiveAdam for all 6 splat parameter tensors."""
    n_rows = max(int(params[0].shape[0]), 1)
    shapes = tuple(tuple(int(x) for x in p.shape) for p in params)
    es = tuple(int(p.size) for p in params)
    ds = tuple(max(e // n_rows, 1) for e in es)
    call = _get_selective_adam_fused6_call(shapes, es, ds, float(b1), float(b2), float(eps))
    flat_args = []
    for p, g, m, v in zip(params, grads, exp_avgs, exp_avg_sqs):
        if p.size == 0:
            z = jnp.zeros((1,), dtype=jnp.float32)
            flat_args.extend((z, z, z, z))
        else:
            flat_args.extend(
                (
                    p if p.dtype == jnp.float32 else p.astype(jnp.float32),
                    g if g.dtype == jnp.float32 else g.astype(jnp.float32),
                    m if m.dtype == jnp.float32 else m.astype(jnp.float32),
                    v if v.dtype == jnp.float32 else v.astype(jnp.float32),
                )
            )
    flat_args.append(valid.astype(jnp.int8).reshape(-1))
    flat_args.append(jnp.asarray(lrs, dtype=jnp.float32).reshape(6))
    outs = call(*flat_args)
    p_outs, m_outs, v_outs = [], [], []
    for k, (p, m, v) in enumerate(zip(params, exp_avgs, exp_avg_sqs)):
        if p.size == 0:
            p_outs.append(p)
            m_outs.append(m)
            v_outs.append(v)
        else:
            p_outs.append(outs[3 * k])
            m_outs.append(outs[3 * k + 1])
            v_outs.append(outs[3 * k + 2])
    return tuple(p_outs), tuple(m_outs), tuple(v_outs)
