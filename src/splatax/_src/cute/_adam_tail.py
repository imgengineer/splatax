# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL kernels for the last part of a training step: Adam and the MCMC noise."""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from jax import Array

from ..constants import SH_C0
from ._adam_common import _adam_update_loaded, _has
from ._common import _ld_global_v4_f32, _load_as_f32, _sigmoid, _store_f32

#: A block updates this many times 32 rows. With one, most of the time would be waiting for the memory.
_WORDS = 4


@cute.jit
def _update_rows(
    p: cute.Tensor,
    m: cute.Tensor,
    v: cute.Tensor,
    g: cute.Tensor,
    other: cute.Tensor,
    color_grads: cute.Tensor,
    first_color: cutlass.Int32,
    rows: cute.Tensor,
    first_row: cutlass.Int32,
    element: cutlass.Int32,
    added: cute.Float32,
    lr: cute.Float32,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
    seed: cutlass.Int32,
    columns: cutlass.Constexpr,
    kind: cutlass.Constexpr,
    has_other: cutlass.Constexpr,
    has_pending: cutlass.Constexpr,
    has_color_grad: cutlass.Constexpr,
):
    """Adam for one element of 32 rows of an array, for each word of ``rows``.

    It loads the values for all words before it waits for those of the first one. ``kind`` tells
    how to get the gradient from ``g`` and ``other``.
    """
    row = element // columns
    old_p = cute.make_rmem_tensor(_WORDS, cutlass.Float32)
    old_m = cute.make_rmem_tensor(_WORDS, cutlass.Float32)
    old_v = cute.make_rmem_tensor(_WORDS, cutlass.Float32)
    grad = cute.make_rmem_tensor(_WORDS, cutlass.Float32)
    others = cute.make_rmem_tensor(_WORDS, cutlass.Float32)
    zero = cute.Float32(0.0)
    for w in cutlass.range_constexpr(_WORDS):
        old_p[w] = zero
        old_m[w] = zero
        old_v[w] = zero
        grad[w] = zero
        others[w] = zero
        if _has(rows[w], row):
            i = (first_row + 32 * w) * columns + element
            old_p[w] = p[i]
            old_m[w] = _load_as_f32(m, i)
            old_v[w] = _load_as_f32(v, i)
            grad[w] = g[i]
            if cutlass.const_expr(has_other):
                others[w] = other[i]
    for w in cutlass.range_constexpr(_WORDS):
        if _has(rows[w], row):
            i = (first_row + 32 * w) * columns + element
            pv = old_p[w]
            gv = grad[w]
            if cutlass.const_expr(kind == "opacity"):
                a = others[w] if cutlass.const_expr(has_other) else _sigmoid(pv)
                gv = (gv + added) * a * (cute.Float32(1.0) - a)
            elif cutlass.const_expr(kind == "scale"):
                a = others[w] if cutlass.const_expr(has_other) else cute.exp(pv)
                gv = (gv + added) * a
            elif cutlass.const_expr(kind == "color"):
                if cutlass.const_expr(has_other):
                    if others[w] <= zero:
                        gv = zero
                if cutlass.const_expr(has_pending):
                    _store_f32(color_grads, first_color + i, gv, seed, False)
                if cutlass.const_expr(has_color_grad):
                    gv = gv * cute.Float32(SH_C0)
            _adam_update_loaded(
                p, m, v, i, pv, old_m[w], old_v[w], gv, lr, b1, b2, one_m_b1, one_m_b2, eps, seed
            )


@cute.kernel
def _selective_adam_trainer_tail_kernel(
    p_means: cute.Tensor,
    m_means: cute.Tensor,
    v_means: cute.Tensor,
    p_scales: cute.Tensor,
    m_scales: cute.Tensor,
    v_scales: cute.Tensor,
    p_quats: cute.Tensor,
    m_quats: cute.Tensor,
    v_quats: cute.Tensor,
    p_opa: cute.Tensor,
    m_opa: cute.Tensor,
    v_opa: cute.Tensor,
    p_sh0: cute.Tensor,
    m_sh0: cute.Tensor,
    v_sh0: cute.Tensor,
    grad2d: cute.Tensor,
    count: cute.Tensor,
    radii_stat: cute.Tensor,
    color_grads: cute.Tensor,
    visible: cute.Tensor,
    g_means: cute.Tensor,
    g_scales: cute.Tensor,
    g_quats: cute.Tensor,
    g_opa: cute.Tensor,
    g_sh0: cute.Tensor,
    scales_act: cute.Tensor,
    opa_act: cute.Tensor,
    radii: cute.Tensor,
    raw_2d: cute.Tensor,
    sh_colors: cute.Tensor,
    n_active: cute.Tensor,
    slot: cute.Tensor,
    rounding_seed: cute.Tensor,
    lrs: cute.Tensor,
    n_rows: int,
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
    has_scale_reg: cutlass.Constexpr,
    has_opacity_reg: cutlass.Constexpr,
    load_scales_act: cutlass.Constexpr,
    load_opa_act: cutlass.Constexpr,
    load_sh_colors: cutlass.Constexpr,
    has_color_grad: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
    has_pending: cutlass.Constexpr,
    fuse_stats: cutlass.Constexpr,
    need_radii_stat: cutlass.Constexpr,
    is_bucketed: cutlass.Constexpr,
    projection_updated: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tid & 31
    first_word = bidx * _WORDS
    first_row = first_word * 32
    num_words = (n_rows + 31) // 32
    seed = rounding_seed[0]
    zero = cute.Float32(0.0)

    # Bits of the rows of this block that hold Gaussians, and of the visible ones.
    num_rows = cutlass.Int32(n_rows)
    if cutlass.const_expr(is_bucketed):
        num_rows = cute.min(num_rows, n_active[0])
    active = cute.make_rmem_tensor(_WORDS, cutlass.Uint32)
    seen = cute.make_rmem_tensor(_WORDS, cutlass.Uint32)
    is_seen = cute.make_rmem_tensor(_WORDS, cutlass.Boolean)
    for w in cutlass.range_constexpr(_WORDS):
        left = cute.max(num_rows - (first_row + 32 * w), cutlass.Int32(0))
        active[w] = cutlass.Uint32(0xFFFFFFFF)
        if left < 32:
            active[w] = (cutlass.Uint32(1) << cutlass.Uint32(left)) - cutlass.Uint32(1)
        is_seen[w] = False
        if cutlass.const_expr(has_vis_words):
            # The last block can have less words, whose rows are not active.
            seen[w] = cutlass.Uint32(radii[cute.min(first_word + w, num_words - 1)])
        elif _has(active[w], lane):
            i = first_row + 32 * w + lane
            is_seen[w] = radii[i * 2] > 0 and radii[i * 2 + 1] > 0
    any_row = cutlass.Uint32(0)
    for w in cutlass.range_constexpr(_WORDS):
        if cutlass.const_expr(not has_vis_words):
            seen[w] = cutlass.Uint32(cute.arch.vote_ballot_sync(is_seen[w]))
        seen[w] = seen[w] & active[w]
        any_row = any_row | seen[w]
        if cutlass.const_expr(has_scale_reg or has_opacity_reg):
            any_row = any_row | active[w]

    if cutlass.const_expr(has_pending):
        for w in cutlass.range_constexpr(_WORDS):
            if tid == w and first_word + w < num_words:
                visible[slot[0] * num_words + first_word + w] = cutlass.Int32(seen[w])

    # No two threads write to the same element, so there are no barriers.
    if any_row != cutlass.Uint32(0):
        if tid >= 224:
            added = zero
            if cutlass.const_expr(has_opacity_reg):
                added = cute.Float32(opacity_reg) * cute.arch.rcp_approx(
                    cute.max(cute.Float32(num_rows), cute.Float32(1.0))
                )
            _update_rows(
                p_opa,
                m_opa,
                v_opa,
                g_opa,
                opa_act,
                color_grads,
                cutlass.Int32(0),
                active if cutlass.const_expr(has_opacity_reg) else seen,
                first_row,
                tid - 224,
                added,
                lrs[3],
                b1,
                b2,
                one_m_b1,
                one_m_b2,
                eps,
                seed,
                columns=1,
                kind="opacity",
                has_other=load_opa_act,
                has_pending=False,
                has_color_grad=False,
            )
        elif cutlass.const_expr(not projection_updated):
            if tid < 128:
                _update_rows(
                    p_quats,
                    m_quats,
                    v_quats,
                    g_quats,
                    g_quats,
                    color_grads,
                    cutlass.Int32(0),
                    seen,
                    first_row,
                    tid,
                    zero,
                    lrs[2],
                    b1,
                    b2,
                    one_m_b1,
                    one_m_b2,
                    eps,
                    seed,
                    columns=4,
                    kind="",
                    has_other=False,
                    has_pending=False,
                    has_color_grad=False,
                )
            else:
                added = zero
                if cutlass.const_expr(has_scale_reg):
                    added = cute.Float32(scale_reg) * cute.arch.rcp_approx(
                        cute.max(cute.Float32(3.0) * cute.Float32(num_rows), cute.Float32(1.0))
                    )
                _update_rows(
                    p_scales,
                    m_scales,
                    v_scales,
                    g_scales,
                    scales_act,
                    color_grads,
                    cutlass.Int32(0),
                    active if cutlass.const_expr(has_scale_reg) else seen,
                    first_row,
                    tid - 128,
                    added,
                    lrs[1],
                    b1,
                    b2,
                    one_m_b1,
                    one_m_b2,
                    eps,
                    seed,
                    columns=3,
                    kind="scale",
                    has_other=load_scales_act,
                    has_pending=False,
                    has_color_grad=False,
                )

        if tid < 96:
            _update_rows(
                p_sh0,
                m_sh0,
                v_sh0,
                g_sh0,
                sh_colors,
                color_grads,
                slot[0] * (3 * n_rows) if cutlass.const_expr(has_pending) else cutlass.Int32(0),
                seen,
                first_row,
                tid,
                zero,
                lrs[4],
                b1,
                b2,
                one_m_b1,
                one_m_b2,
                eps,
                seed,
                columns=3,
                kind="color",
                has_other=load_sh_colors,
                has_pending=has_pending,
                has_color_grad=has_color_grad,
            )
        elif tid < 128:
            if cutlass.const_expr(fuse_stats):
                for w in cutlass.range_constexpr(_WORDS):
                    if _has(seen[w], lane):
                        i = first_row + 32 * w + lane
                        gx = raw_2d[i * 2] * scale_x
                        gy = raw_2d[i * 2 + 1] * scale_y
                        grad2d[i] = grad2d[i] + cute.sqrt(gx * gx + gy * gy)
                        count[i] = count[i] + cute.Float32(1.0)
                        if cutlass.const_expr(need_radii_stat):
                            radius = cute.max(radii[i * 2], radii[i * 2 + 1])
                            radii_stat[i] = cute.max(
                                radii_stat[i], cute.Float32(radius) * inv_max_wh
                            )
        elif tid < 224:
            _update_rows(
                p_means,
                m_means,
                v_means,
                g_means,
                g_means,
                color_grads,
                cutlass.Int32(0),
                seen,
                first_row,
                tid - 128,
                zero,
                lrs[0],
                b1,
                b2,
                one_m_b1,
                one_m_b2,
                eps,
                seed,
                columns=3,
                kind="",
                has_other=False,
                has_pending=False,
                has_color_grad=False,
            )


@cute.jit
def launch_selective_adam_trainer_tail(
    stream: cuda.CUstream,
    p_means: cute.Tensor,
    m_means: cute.Tensor,
    v_means: cute.Tensor,
    p_scales: cute.Tensor,
    m_scales: cute.Tensor,
    v_scales: cute.Tensor,
    p_quats: cute.Tensor,
    m_quats: cute.Tensor,
    v_quats: cute.Tensor,
    p_opa: cute.Tensor,
    m_opa: cute.Tensor,
    v_opa: cute.Tensor,
    p_sh0: cute.Tensor,
    m_sh0: cute.Tensor,
    v_sh0: cute.Tensor,
    grad2d: cute.Tensor,
    count: cute.Tensor,
    radii_stat: cute.Tensor,
    color_grads: cute.Tensor,
    visible: cute.Tensor,
    g_means: cute.Tensor,
    g_scales: cute.Tensor,
    g_quats: cute.Tensor,
    g_opa: cute.Tensor,
    g_sh0: cute.Tensor,
    scales_act: cute.Tensor,
    opa_act: cute.Tensor,
    radii: cute.Tensor,
    raw_2d: cute.Tensor,
    sh_colors: cute.Tensor,
    n_active: cute.Tensor,
    slot: cute.Tensor,
    rounding_seed: cute.Tensor,
    lrs: cute.Tensor,
    *,
    n_rows: int,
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
    has_scale_reg: cutlass.Constexpr,
    has_opacity_reg: cutlass.Constexpr,
    load_scales_act: cutlass.Constexpr,
    load_opa_act: cutlass.Constexpr,
    load_sh_colors: cutlass.Constexpr,
    has_color_grad: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
    has_pending: cutlass.Constexpr,
    fuse_stats: cutlass.Constexpr,
    need_radii_stat: cutlass.Constexpr,
    is_bucketed: cutlass.Constexpr,
    projection_updated: cutlass.Constexpr,
):
    _selective_adam_trainer_tail_kernel(
        p_means,
        m_means,
        v_means,
        p_scales,
        m_scales,
        v_scales,
        p_quats,
        m_quats,
        v_quats,
        p_opa,
        m_opa,
        v_opa,
        p_sh0,
        m_sh0,
        v_sh0,
        grad2d,
        count,
        radii_stat,
        color_grads,
        visible,
        g_means,
        g_scales,
        g_quats,
        g_opa,
        g_sh0,
        scales_act,
        opa_act,
        radii,
        raw_2d,
        sh_colors,
        n_active,
        slot,
        rounding_seed,
        lrs,
        n_rows,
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
        has_scale_reg,
        has_opacity_reg,
        load_scales_act,
        load_opa_act,
        load_sh_colors,
        has_color_grad,
        has_vis_words,
        has_pending,
        fuse_stats,
        need_radii_stat,
        is_bucketed,
        projection_updated,
    ).launch(
        grid=[(n_rows + 32 * _WORDS - 1) // (32 * _WORDS), 1, 1], block=[256, 1, 1], stream=stream
    )


@functools.lru_cache(maxsize=256)
def _get_trainer_tail_call(outputs: tuple[tuple[int, int, str], ...], **settings):
    """``outputs`` holds the position of the argument, the size and the type of each output."""
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_selective_adam_trainer_tail,
        compile_key=launch_selective_adam_trainer_tail,
        output_shape_dtype=tuple(jax.ShapeDtypeStruct((n,), dtype) for _, n, dtype in outputs),
        input_output_aliases={position: i for i, (position, _, _) in enumerate(outputs)},
        use_static_tensors=True,
        vmap_method="sequential",
        **settings,
    )


def selective_adam_trainer_tail_cute(
    params: tuple[Array, Array, Array, Array, Array],
    grads: tuple[Array, Array, Array, Array, Array],
    exp_avgs: tuple[Array, Array, Array, Array, Array],
    exp_avg_sqs: tuple[Array, Array, Array, Array, Array],
    *,
    scales_act: Array | None,
    opacities_act: Array | None,
    radii: Array,
    raw_2d: Array,
    grad2d: Array,
    count: Array,
    radii_stat: Array,
    n_active: Array,
    lrs: Array,
    b1: float,
    b2: float,
    eps: float,
    scale_x: float,
    scale_y: float,
    inv_max_wh: float,
    fuse_stats: bool = True,
    need_radii_stat: bool = False,
    is_bucketed: bool = False,
    sh_colors: Array | None = None,
    sh_grad_masked: bool = False,
    projection_updated: bool = False,
    scale_reg: float = 0.0,
    opacity_reg: float = 0.0,
    vis_words: Array | None = None,
    pending: tuple[Array, Array, Array] | None = None,
    rounding_seed: Array | None = None,
) -> tuple[
    tuple[Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array],
    Array,
    Array,
    Array,
    tuple[Array, Array] | None,
]:
    """See ``selective_adam_trainer_tail_pallas``, which takes the same arguments."""
    n = params[0].shape[0]
    if n == 0:
        old_pending = None if pending is None else pending[:2]
        return params, exp_avgs, exp_avg_sqs, grad2d, count, radii_stat, old_pending
    unused = jnp.zeros((1,), dtype=jnp.float32)
    has_words = vis_words is not None and not need_radii_stat
    is_updated = [not (projection_updated and i in (1, 2)) for i in range(5)]

    # The kernel overwrites the first 20 arguments, except for those that are not in use.
    updated: list[Array | None] = []
    for i in range(5):
        updated += [x[i] if is_updated[i] else None for x in (params, exp_avgs, exp_avg_sqs)]
    updated += [grad2d, count] if fuse_stats else [None, None]
    updated.append(radii_stat if fuse_stats and need_radii_stat else None)
    updated += [None, None] if pending is None else pending[:2]
    outputs = [(i, x) for i, x in enumerate(updated) if x is not None]
    args = [unused if x is None else x for x in updated]
    args += [g if used else unused for g, used in zip(grads, is_updated, strict=True)]
    load_scales_act = scales_act is not None and not projection_updated
    args += [
        scales_act if load_scales_act and scales_act is not None else unused,
        unused if opacities_act is None else opacities_act,
        (vis_words if has_words and vis_words is not None else radii).astype(jnp.int32),
        raw_2d if fuse_stats else unused,
        unused if sh_colors is None else sh_colors,
        jnp.asarray(n_active, dtype=jnp.int32),
        jnp.asarray(0 if pending is None else pending[2], dtype=jnp.int32),
        jnp.asarray(0 if rounding_seed is None else rounding_seed, dtype=jnp.int32),
        jnp.asarray(lrs, dtype=jnp.float32),
    ]
    call = _get_trainer_tail_call(
        tuple((i, x.size, x.dtype.name) for i, x in outputs),
        n_rows=n,
        b1=b1,
        b2=b2,
        one_m_b1=1.0 - b1,
        one_m_b2=1.0 - b2,
        eps=eps,
        scale_x=scale_x,
        scale_y=scale_y,
        inv_max_wh=inv_max_wh,
        scale_reg=scale_reg,
        opacity_reg=opacity_reg,
        has_scale_reg=scale_reg > 0.0 and not projection_updated,
        has_opacity_reg=opacity_reg > 0.0,
        load_scales_act=load_scales_act,
        load_opa_act=opacities_act is not None,
        load_sh_colors=sh_colors is not None,
        has_color_grad=sh_grad_masked or sh_colors is not None,
        has_vis_words=has_words,
        has_pending=pending is not None,
        fuse_stats=fuse_stats,
        need_radii_stat=need_radii_stat,
        is_bucketed=is_bucketed,
        projection_updated=projection_updated,
    )
    new = {
        i: x.reshape(old.shape)
        for (i, old), x in zip(outputs, call(*(x.reshape(-1) for x in args)), strict=True)
    }

    def group(j: int, old: tuple[Array, ...]) -> tuple[Array, Array, Array, Array, Array]:
        return tuple(new.get(3 * i + j, x) for i, x in enumerate(old))  # type: ignore[return-value]

    return (
        group(0, params),
        group(1, exp_avgs),
        group(2, exp_avg_sqs),
        new.get(15, grad2d),
        new.get(16, count),
        new.get(17, radii_stat),
        None if pending is None else (new[18], new[19]),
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
