# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL selective Adam kernels (single-tensor, fused-6, forward prep, and trainer tail)."""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from cutlass.memory import SmemAllocator
from jax import Array

from ._adam_common import (
    _INV_SH_C0 as _INV_SH_C0,
    _SHN_CS_MAX_ROWS_BLACKWELL as _SHN_CS_MAX_ROWS_BLACKWELL,
    _adam_update_elem as _adam_update_elem,
    _adam_update_elem_cs as _adam_update_elem_cs,
    _adam_update_elem_pmv as _adam_update_elem_pmv,
    _adam_update_elem_pv as _adam_update_elem_pv,
    _compute_sh_bases_from_unit_dir as _compute_sh_bases_from_unit_dir,
    _finish_shn_wave as _finish_shn_wave,
    _is_blackwell as _is_blackwell,
    _load_f32_opt_cs as _load_f32_opt_cs,
    _sh_dir_grad_from_vb as _sh_dir_grad_from_vb,
)
from ._adam_tail import (
    _get_mcmc_inject_noise_call as _get_mcmc_inject_noise_call,
    _get_trainer_tail_call as _get_trainer_tail_call,
    _mcmc_inject_noise_kernel as _mcmc_inject_noise_kernel,
    _selective_adam_trainer_tail_kernel as _selective_adam_trainer_tail_kernel,
    launch_mcmc_inject_noise as launch_mcmc_inject_noise,
    launch_selective_adam_trainer_tail as launch_selective_adam_trainer_tail,
    mcmc_inject_noise_cute as mcmc_inject_noise_cute,
    selective_adam_trainer_tail_cute as selective_adam_trainer_tail_cute,
)


@cute.kernel
def _selective_adam_kernel(
    param: cute.Tensor,
    grad: cute.Tensor,
    exp_avg: cute.Tensor,
    exp_avg_sq: cute.Tensor,
    valid: cute.Tensor,
    lr_t: cute.Tensor,
    n_elems: int,
    row_dim: cutlass.Constexpr,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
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
            m = b1 * exp_avg[idx] + one_m_b1 * g
            v = b2 * exp_avg_sq[idx] + one_m_b2 * g * g
            param[idx] = param[idx] - lr_t[0] * m / (cute.sqrt(v) + eps)
            exp_avg[idx] = m
            exp_avg_sq[idx] = v


@cute.kernel
def _selective_adam_warprow_kernel(
    param: cute.Tensor,
    grad: cute.Tensor,
    exp_avg: cute.Tensor,
    exp_avg_sq: cute.Tensor,
    valid: cute.Tensor,
    lr_t: cute.Tensor,
    n_rows: int,
    row_dim: cutlass.Constexpr,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
    has_valid: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5
    g_row = bidx * 8 + warp
    if g_row < n_rows:
        active = True
        if cutlass.const_expr(has_valid):
            active = valid[g_row] != 0
        if active:
            lr_val = lr_t[0]
            row_off = g_row * row_dim
            j = lane
            while j < row_dim:
                idx = row_off + j
                gv = cute.arch.load(grad.iterator + idx, cutlass.Float32, cop="cs")
                _adam_update_elem_cs(
                    param, exp_avg, exp_avg_sq, idx, gv, lr_val, b1, b2, one_m_b1, one_m_b2, eps
                )
                j += 32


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
    n_rows: int,
    row_dim: cutlass.Constexpr,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
    has_valid: cutlass.Constexpr,
):
    if cutlass.const_expr(row_dim >= 16):
        _selective_adam_warprow_kernel(
            param,
            grad,
            exp_avg,
            exp_avg_sq,
            valid,
            lr_t,
            n_rows,
            row_dim,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
            has_valid,
        ).launch(grid=[(n_rows + 7) // 8, 1, 1], block=[256, 1, 1], stream=stream)
    else:
        _selective_adam_kernel(
            param,
            grad,
            exp_avg,
            exp_avg_sq,
            valid,
            lr_t,
            n_elems,
            row_dim,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
            has_valid,
        ).launch(grid=[(n_elems + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_selective_adam_call(
    n_elems: int,
    n_rows: int,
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
        vmap_method="sequential",
        n_elems=n_elems,
        n_rows=n_rows,
        row_dim=row_dim,
        b1=b1,
        b2=b2,
        one_m_b1=float(1.0 - b1),
        one_m_b2=float(1.0 - b2),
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
    call = _get_selective_adam_call(
        n_elems, n_rows, row_dim, float(b1), float(b2), float(eps), has_valid
    )
    p_out, m_out, v_out = call(
        param.astype(jnp.float32).reshape(-1),
        param_grad.astype(jnp.float32).reshape(-1),
        exp_avg.astype(jnp.float32).reshape(-1),
        exp_avg_sq.astype(jnp.float32).reshape(-1),
        valid_arg,
        lr_arr,
    )
    return (
        p_out.reshape(param.shape).astype(param.dtype),
        m_out.reshape(exp_avg.shape).astype(exp_avg.dtype),
        v_out.reshape(exp_avg_sq.shape).astype(exp_avg_sq.dtype),
    )


@cute.jit
def _fused6_update_tensor(
    p: cute.Tensor,
    g: cute.Tensor,
    m: cute.Tensor,
    v: cute.Tensor,
    s_vis: cute.Tensor,
    lr_val: cute.Float32,
    g_base,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
    e_val: cutlass.Constexpr,
    d_val: cutlass.Constexpr,
    tid,
    lane,
    warp,
):
    if cutlass.const_expr(e_val > 0):
        if cutlass.const_expr(d_val <= 8):
            total_t = 32 * d_val
            if tid < total_t:
                r = tid // d_val
                if s_vis[r] != 0:
                    idx = g_base * d_val + tid
                    _adam_update_elem(p, m, v, idx, g[idx], lr_val, b1, b2, one_m_b1, one_m_b2, eps)
        else:
            for step in cutlass.range_constexpr(4):
                r = warp + step * 8
                if s_vis[r] != 0:
                    row_off = (g_base + r) * d_val
                    j = lane
                    while j < d_val:
                        idx = row_off + j
                        _adam_update_elem_cs(
                            p, m, v, idx, g[idx], lr_val, b1, b2, one_m_b1, one_m_b2, eps
                        )
                        j += 32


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
    n_rows: int,
    e0: cutlass.Constexpr,
    e1: cutlass.Constexpr,
    e2: cutlass.Constexpr,
    e3: cutlass.Constexpr,
    e4: cutlass.Constexpr,
    e5: cutlass.Constexpr,
    d0: cutlass.Constexpr,
    d1: cutlass.Constexpr,
    d2: cutlass.Constexpr,
    d3: cutlass.Constexpr,
    d4: cutlass.Constexpr,
    d5: cutlass.Constexpr,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5
    g_base = bidx * 32

    smem = SmemAllocator()
    s_vis = smem.allocate_tensor(cutlass.Int32, cute.make_layout(32))
    s_any = smem.allocate_tensor(cutlass.Int32, cute.make_layout(1))

    if tid < 32:
        g = g_base + tid
        vis_i = cutlass.Int32(1) if (g < n_rows and valid[g] != 0) else cutlass.Int32(0)
        s_vis[tid] = vis_i
        any_v = cute.arch.vote_any_sync(vis_i != 0)
        if tid == 0:
            s_any[0] = cutlass.Int32(1) if any_v else cutlass.Int32(0)
    cute.arch.sync_threads()

    if s_any[0] != 0:
        _fused6_update_tensor(
            p0,
            g0,
            m0,
            v0,
            s_vis,
            lrs[0],
            g_base,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
            e0,
            d0,
            tid,
            lane,
            warp,
        )
        _fused6_update_tensor(
            p1,
            g1,
            m1,
            v1,
            s_vis,
            lrs[1],
            g_base,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
            e1,
            d1,
            tid,
            lane,
            warp,
        )
        _fused6_update_tensor(
            p2,
            g2,
            m2,
            v2,
            s_vis,
            lrs[2],
            g_base,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
            e2,
            d2,
            tid,
            lane,
            warp,
        )
        _fused6_update_tensor(
            p3,
            g3,
            m3,
            v3,
            s_vis,
            lrs[3],
            g_base,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
            e3,
            d3,
            tid,
            lane,
            warp,
        )
        _fused6_update_tensor(
            p4,
            g4,
            m4,
            v4,
            s_vis,
            lrs[4],
            g_base,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
            e4,
            d4,
            tid,
            lane,
            warp,
        )
        _fused6_update_tensor(
            p5,
            g5,
            m5,
            v5,
            s_vis,
            lrs[5],
            g_base,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
            e5,
            d5,
            tid,
            lane,
            warp,
        )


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
    *,
    n_rows: int,
    e0: cutlass.Constexpr,
    e1: cutlass.Constexpr,
    e2: cutlass.Constexpr,
    e3: cutlass.Constexpr,
    e4: cutlass.Constexpr,
    e5: cutlass.Constexpr,
    d0: cutlass.Constexpr,
    d1: cutlass.Constexpr,
    d2: cutlass.Constexpr,
    d3: cutlass.Constexpr,
    d4: cutlass.Constexpr,
    d5: cutlass.Constexpr,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
):
    total = e0 + e1 + e2 + e3 + e4 + e5
    if total > 0 and n_rows > 0:
        l0 = cute.make_layout(max(e0, 1))
        l1 = cute.make_layout(max(e1, 1))
        l2 = cute.make_layout(max(e2, 1))
        l3 = cute.make_layout(max(e3, 1))
        l4 = cute.make_layout(max(e4, 1))
        l5 = cute.make_layout(max(e5, 1))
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
            n_rows,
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
            one_m_b1,
            one_m_b2,
            eps,
        ).launch(grid=[(n_rows + 31) // 32, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_selective_adam_fused6_call(
    shapes: tuple[tuple[int, ...], ...],
    n_rows: int,
    es: tuple[int, ...],
    ds: tuple[int, ...],
    b1: float,
    b2: float,
    eps: float,
):
    from cutlass.jax import cutlass_call

    out_specs_list = []
    aliases: dict[int, int] = {}
    out_idx = 0
    for k, (sh, e) in enumerate(zip(shapes, es, strict=True)):
        if e > 0:
            out_specs_list.extend(jax.ShapeDtypeStruct(sh, jnp.float32) for _ in range(3))
            aliases[4 * k] = out_idx
            aliases[4 * k + 2] = out_idx + 1
            aliases[4 * k + 3] = out_idx + 2
            out_idx += 3
    return cutlass_call(
        launch_selective_adam_fused6,
        compile_key=launch_selective_adam_fused6,
        output_shape_dtype=tuple(out_specs_list),
        input_output_aliases=aliases,
        use_static_tensors=True,
        vmap_method="sequential",
        n_rows=n_rows,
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
        one_m_b1=float(1.0 - b1),
        one_m_b2=float(1.0 - b2),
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
    """Fused single-launch in-place CuTe SelectiveAdam for all 6 splat parameter tensors."""
    n_rows = int(params[0].shape[0])
    es = tuple(int(p.size) for p in params)
    if n_rows == 0 or sum(es) == 0:
        return params, exp_avgs, exp_avg_sqs
    shapes = tuple(tuple(int(x) for x in p.shape) for p in params)
    ds = tuple(max(e // max(n_rows, 1), 1) for e in es)
    call = _get_selective_adam_fused6_call(shapes, n_rows, es, ds, float(b1), float(b2), float(eps))
    flat_args = []
    for p, g, m, v in zip(params, grads, exp_avgs, exp_avg_sqs, strict=True):
        if p.size == 0:
            flat_args.extend(
                (
                    jnp.zeros((1,), dtype=jnp.float32),
                    jnp.zeros((1,), dtype=jnp.float32),
                    jnp.zeros((1,), dtype=jnp.float32),
                    jnp.zeros((1,), dtype=jnp.float32),
                )
            )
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
    out_idx = 0
    for p, m, v in zip(params, exp_avgs, exp_avg_sqs, strict=True):
        if p.size == 0:
            p_outs.append(p)
            m_outs.append(m)
            v_outs.append(v)
        else:
            p_outs.append(outs[out_idx].astype(p.dtype))
            m_outs.append(outs[out_idx + 1].astype(m.dtype))
            v_outs.append(outs[out_idx + 2].astype(v.dtype))
            out_idx += 3
    return tuple(p_outs), tuple(m_outs), tuple(v_outs)


@cute.kernel
def _prep_scales_opacities_kernel(
    scales_raw: cute.Tensor,
    opacities_raw: cute.Tensor,
    scales_act: cute.Tensor,
    opacities_act: cute.Tensor,
    n_rows: int,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    if i < n_rows:
        b3 = i * 3
        scales_act[b3] = cute.exp(scales_raw[b3])
        scales_act[b3 + 1] = cute.exp(scales_raw[b3 + 1])
        scales_act[b3 + 2] = cute.exp(scales_raw[b3 + 2])
        op = opacities_raw[i]
        if op >= cute.Float32(0.0):
            opacities_act[i] = cute.Float32(1.0) / (cute.Float32(1.0) + cute.exp(-op))
        else:
            ex = cute.exp(op)
            opacities_act[i] = ex / (cute.Float32(1.0) + ex)


@cute.jit
def launch_prep_scales_opacities(
    stream: cuda.CUstream,
    scales_raw: cute.Tensor,
    opacities_raw: cute.Tensor,
    scales_act: cute.Tensor,
    opacities_act: cute.Tensor,
    *,
    n_rows: int,
):
    if n_rows > 0:
        l_s = cute.make_layout(n_rows * 3)
        l_o = cute.make_layout(n_rows)
        _prep_scales_opacities_kernel(
            cute.make_tensor(scales_raw.iterator, l_s),
            cute.make_tensor(opacities_raw.iterator, l_o),
            cute.make_tensor(scales_act.iterator, l_s),
            cute.make_tensor(opacities_act.iterator, l_o),
            n_rows,
        ).launch(grid=[(n_rows + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_prep_scales_opacities_call(
    scales_shape: tuple[int, ...],
    opacities_shape: tuple[int, ...],
    n_rows: int,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_prep_scales_opacities,
        compile_key=launch_prep_scales_opacities,
        output_shape_dtype=(
            jax.ShapeDtypeStruct(scales_shape, jnp.float32),
            jax.ShapeDtypeStruct(opacities_shape, jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_rows=n_rows,
    )


def prep_scales_opacities_cute(scales_raw: Array, opacities_raw: Array) -> tuple[Array, Array]:
    """Compute ``(exp(scales_raw), sigmoid(opacities_raw))`` in a single CuTe kernel launch."""
    n_rows = int(opacities_raw.size)
    if n_rows == 0:
        return jnp.exp(scales_raw), jax.nn.sigmoid(opacities_raw)
    sc = scales_raw if scales_raw.dtype == jnp.float32 else scales_raw.astype(jnp.float32)
    op = opacities_raw if opacities_raw.dtype == jnp.float32 else opacities_raw.astype(jnp.float32)
    call = _get_prep_scales_opacities_call(
        tuple(int(x) for x in sc.shape),
        tuple(int(x) for x in op.shape),
        n_rows,
    )
    return call(sc, op)
