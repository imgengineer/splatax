# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL kernel for several Adam updates of the higher SH coefficients at once."""

from __future__ import annotations

import functools
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from cutlass.memory import SmemAllocator
from jax import Array

from ._adam_common import _compute_sh_bases_from_unit_dir, _has
from ._common import _ld_global_bf16, _st_global_bf16, _st_global_bf16_sr

_WAVES = 3  # Elements that a thread loads before it waits for the first of them.


@cute.jit
def _load(x: cute.Tensor, i, is_bf16: cutlass.Constexpr) -> cute.Float32:
    if cutlass.const_expr(is_bf16):
        return _ld_global_bf16(x.iterator + i)
    return x[i]


@cute.jit
def _num_coefficients(degree: cutlass.Int32) -> cutlass.Int32:
    return ((degree + 1) * (degree + 1) - 1) * 3


@cute.jit
def _mean_of_pairs(
    s_bases: cute.Tensor,
    s_colors: cute.Tensor,
    row: cutlass.Int32,
    first: cutlass.Constexpr,
    num_cameras: cutlass.Constexpr,
    bands: cutlass.Constexpr,
) -> cute.Float32:
    """Sum of the squared gradients of a row, which are sums over the cameras from ``first`` on."""
    total = cute.Float32(0.0)
    for a in range(first, first + num_cameras):
        for b in range(a, first + num_cameras):
            bases_ab = cute.Float32(0.0)
            colors_ab = cute.Float32(0.0)
            for j in cutlass.range_constexpr(bands):
                stride: cutlass.Constexpr = bands | 1
                x = s_bases[(a * 32 + row) * stride + j]
                bases_ab = bases_ab + x * s_bases[(b * 32 + row) * stride + j]
            for c in cutlass.range_constexpr(3):
                y = s_colors[(a * 32 + row) * 3 + c]
                colors_ab = colors_ab + y * s_colors[(b * 32 + row) * 3 + c]
            factor = cute.Float32(1.0) if a == b else cute.Float32(2.0)
            total = total + factor * bases_ab * colors_ab
    return total


@cute.kernel
def _merged_sh_adam_kernel(
    params: cute.Tensor,
    exp_avg: cute.Tensor,
    exp_avg_sq: cute.Tensor,
    means: cute.Tensor,
    color_grads: cute.Tensor,
    visible: cute.Tensor,
    offsets: cute.Tensor,
    degrees: cute.Tensor,
    rates: cute.Tensor,
    count: cute.Tensor,
    rounding_seed: cute.Tensor,
    threshold: cute.Tensor,
    n: int,
    num_steps: cutlass.Constexpr,
    num_cameras: cutlass.Constexpr,
    bands: cutlass.Constexpr,
    b1: float,
    b2: float,
    rest_b1: float,
    rest_b2: float,
    eps: float,
    has_m: cutlass.Constexpr,
    has_row_v: cutlass.Constexpr,
    has_threshold: cutlass.Constexpr,
    is_m_bf16: cutlass.Constexpr,
    is_v_bf16: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    row = tid & 31
    warp = tid >> 5
    first_row = block * 32
    zero = cute.Float32(0.0)

    k: cutlass.Constexpr = num_steps * num_cameras
    width: cutlass.Constexpr = 3 * bands
    max_degree: cutlass.Constexpr = math.isqrt(bands + 1) - 1
    stride: cutlass.Constexpr = bands | 1  # The rows start in different banks of the memory.
    num_waves: cutlass.Constexpr = (32 * width + 255) // 256
    # The mean squared gradient of a row then needs the products of all pairs of its cameras.
    has_pairs: cutlass.Constexpr = has_row_v and num_cameras > 1

    smem = SmemAllocator()
    s_bases = smem.allocate_tensor(cutlass.Float32, cute.make_layout(k * 32 * stride))
    s_colors = smem.allocate_tensor(cutlass.Float32, cute.make_layout(k * 32 * 3))
    # The mean squared gradient of each row, then its learning rate over the root of the moment.
    s_scales = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(num_steps * 32 if has_row_v else 1)
    )
    s_updated = smem.allocate_tensor(cutlass.Int32, cute.make_layout(1))

    # Bits of the rows that each camera sees. `t` counts the cameras of all steps.
    num_seen = count[0] * num_cameras
    num_words = (n + 31) // 32
    seen = cute.make_rmem_tensor(k, cutlass.Uint32)
    any_seen = cutlass.Uint32(0)
    degree = cutlass.Int32(0)
    for t in cutlass.range_constexpr(k):
        seen[t] = cutlass.Uint32(0)
        if t < num_seen:
            seen[t] = cutlass.Uint32(visible[block + t * num_words])
            degree = cute.max(degree, degrees[t // num_cameras])
        any_seen = any_seen | seen[t]

    if any_seen != cutlass.Uint32(0):
        # Each thread prepares the factors of the gradients for one row and one camera.
        for start in cutlass.range_constexpr(0, k, 8):
            word = cutlass.Uint32(0)
            for t in cutlass.range_constexpr(start, min(start + 8, k)):
                if warp == t - start:
                    word = seen[t]
            camera = warp + start
            cell = camera * 32 + row
            if cutlass.const_expr(has_pairs):
                if camera < k and not _has(word, row):
                    for j in cutlass.range_constexpr(bands):
                        s_bases[cell * stride + j] = zero
                    for c in cutlass.range_constexpr(3):
                        s_colors[cell * 3 + c] = zero
            if _has(word, row):
                xyz = (first_row + row) * 3
                x = means[xyz] + offsets[camera * 3]
                y = means[xyz + 1] + offsets[camera * 3 + 1]
                z = means[xyz + 2] + offsets[camera * 3 + 2]
                r2 = x * x + y * y + z * z
                inverse = cute.rsqrt(r2) if r2 > cute.Float32(1e-24) else zero
                bases = cute.make_rmem_tensor((max_degree + 1) ** 2, cutlass.Float32)
                _compute_sh_bases_from_unit_dir(
                    x * inverse, y * inverse, z * inverse, bases, max_degree
                )
                step_degree = degrees[camera // num_cameras]
                bases_2 = cute.Float32(0.0)
                colors_2 = cute.Float32(0.0)
                for j in cutlass.range_constexpr(1, bands + 1):
                    basis = bases[j] if step_degree >= math.isqrt(j) else zero
                    s_bases[cell * stride + j - 1] = basis
                    bases_2 = bases_2 + basis * basis
                for c in cutlass.range_constexpr(3):
                    color = _ld_global_bf16(color_grads.iterator + (camera * n * 3 + xyz + c))
                    s_colors[cell * 3 + c] = color
                    colors_2 = colors_2 + color * color
                if cutlass.const_expr(has_row_v and not has_pairs):
                    # The mean over the active coefficients of the squared gradient.
                    size = cute.Float32(cute.max(_num_coefficients(step_degree), 1))
                    s_scales[cell] = bases_2 * colors_2 * cute.arch.rcp_approx(size)
        cute.arch.sync_threads()

        updated = any_seen
        if cutlass.const_expr(has_row_v):
            # One thread per row updates its second moment for all steps.
            if tid < 32:
                is_kept = False
                if _has(any_seen, tid):
                    first_v = exp_avg_sq[first_row + tid]
                    v = first_v
                    for s in cutlass.range_constexpr(num_steps):
                        step_seen = seen[s * num_cameras]
                        for c in cutlass.range_constexpr(1, num_cameras):
                            step_seen = step_seen | seen[s * num_cameras + c]
                        if _has(step_seen, tid):
                            if cutlass.const_expr(has_pairs):
                                s_scales[s * 32 + tid] = _mean_of_pairs(
                                    s_bases, s_colors, tid, s * num_cameras, num_cameras, bands
                                ) * cute.arch.rcp_approx(
                                    cute.Float32(cute.max(_num_coefficients(degrees[s]), 1))
                                )
                            v = b2 * v + rest_b2 * s_scales[s * 32 + tid]
                            s_scales[s * 32 + tid] = rates[s] * cute.arch.rcp_approx(
                                cute.sqrt(v) + eps
                            )
                    exp_avg_sq[first_row + tid] = v
                    is_kept = True
                    if cutlass.const_expr(has_threshold):
                        is_kept = first_v > threshold[0]
                word = cutlass.Uint32(cute.arch.vote_ballot_sync(is_kept))
                if tid == 0:
                    s_updated[0] = cutlass.Int32(word)
            cute.arch.sync_threads()
            updated = cutlass.Uint32(s_updated[0])

        # Element `tid + 256 w` of the block is coefficient `column` of row `e_row`. Those above
        # the highest degree of these steps have no moments yet.
        num_active = _num_coefficients(degree)
        for start in cutlass.range_constexpr(0, num_waves, _WAVES):
            waves: cutlass.Constexpr = min(_WAVES, num_waves - start)
            old_p = cute.make_rmem_tensor(waves, cutlass.Float32)
            old_m = cute.make_rmem_tensor(waves, cutlass.Float32)
            old_v = cute.make_rmem_tensor(waves, cutlass.Float32)
            is_mine = cute.make_rmem_tensor(waves, cutlass.Boolean)
            for w in cutlass.range_constexpr(waves):
                e = tid + (start + w) * 256
                e_row = e // width
                is_mine[w] = (
                    e < 32 * width and e - e_row * width < num_active and _has(updated, e_row & 31)
                )
                old_p[w] = zero
                old_m[w] = zero
                old_v[w] = zero
                if is_mine[w]:
                    at = first_row * width + e
                    old_p[w] = params[at]
                    if cutlass.const_expr(has_m):
                        old_m[w] = _load(exp_avg, at, is_m_bf16)
                    if cutlass.const_expr(not has_row_v):
                        old_v[w] = _load(exp_avg_sq, at, is_v_bf16)
            for w in cutlass.range_constexpr(waves):
                if is_mine[w]:
                    e = tid + (start + w) * 256
                    e_row = e // width
                    column = e - e_row * width
                    band = column // 3
                    at = first_row * width + e
                    p = old_p[w]
                    m = old_m[w]
                    v = old_v[w]
                    for s in cutlass.range_constexpr(num_steps):
                        step_seen = seen[s * num_cameras]
                        for c in cutlass.range_constexpr(1, num_cameras):
                            step_seen = step_seen | seen[s * num_cameras + c]
                        if _has(step_seen, e_row):
                            g = zero
                            for c in cutlass.range_constexpr(num_cameras):
                                cell = (s * num_cameras + c) * 32 + e_row
                                if cutlass.const_expr(num_cameras == 1):
                                    g = (
                                        s_bases[cell * stride + band]
                                        * s_colors[cell * 3 + column - band * 3]
                                    )
                                elif _has(seen[s * num_cameras + c], e_row):
                                    g = (
                                        g
                                        + s_bases[cell * stride + band]
                                        * s_colors[cell * 3 + column - band * 3]
                                    )
                            if cutlass.const_expr(has_row_v):
                                scale = s_scales[s * 32 + e_row]
                            else:
                                v = b2 * v + rest_b2 * (g * g)
                                scale = rates[s] * cute.arch.rcp_approx(cute.sqrt(v) + eps)
                            if cutlass.const_expr(has_m):
                                m = b1 * m + rest_b1 * g
                                p = p - scale * m
                            else:
                                p = p - scale * g
                    params[at] = p
                    if cutlass.const_expr(has_m):
                        if cutlass.const_expr(is_m_bf16):
                            _st_global_bf16(exp_avg.iterator + at, m)
                        else:
                            exp_avg[at] = m
                    if cutlass.const_expr(not has_row_v):
                        if cutlass.const_expr(is_v_bf16):
                            # Rounding to the nearest value would stop the decay of the second
                            # moments, which changes them by less than half of a step.
                            _st_global_bf16_sr(exp_avg_sq.iterator + at, v, at, rounding_seed[0])
                        else:
                            exp_avg_sq[at] = v


@cute.jit
def launch_merged_sh_adam(
    stream: cuda.CUstream,
    params: cute.Tensor,
    exp_avg: cute.Tensor,
    exp_avg_sq: cute.Tensor,
    means: cute.Tensor,
    color_grads: cute.Tensor,
    visible: cute.Tensor,
    offsets: cute.Tensor,
    degrees: cute.Tensor,
    rates: cute.Tensor,
    count: cute.Tensor,
    rounding_seed: cute.Tensor,
    threshold: cute.Tensor,
    *,
    n: int,
    num_steps: cutlass.Constexpr,
    num_cameras: cutlass.Constexpr,
    bands: cutlass.Constexpr,
    b1: float,
    b2: float,
    rest_b1: float,
    rest_b2: float,
    eps: float,
    has_m: cutlass.Constexpr,
    has_row_v: cutlass.Constexpr,
    has_threshold: cutlass.Constexpr,
    is_m_bf16: cutlass.Constexpr,
    is_v_bf16: cutlass.Constexpr,
):
    _merged_sh_adam_kernel(
        params,
        exp_avg,
        exp_avg_sq,
        means,
        color_grads,
        visible,
        offsets,
        degrees,
        rates,
        count,
        rounding_seed,
        threshold,
        n,
        num_steps,
        num_cameras,
        bands,
        b1,
        b2,
        rest_b1,
        rest_b2,
        eps,
        has_m,
        has_row_v,
        has_threshold,
        is_m_bf16,
        is_v_bf16,
    ).launch(grid=[(n + 31) // 32, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=64)
def _get_call(outputs: tuple[tuple[int, int, str], ...], **settings):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_merged_sh_adam,
        compile_key=launch_merged_sh_adam,
        output_shape_dtype=tuple(jax.ShapeDtypeStruct((n,), dtype) for _, n, dtype in outputs),
        input_output_aliases={i: j for j, (i, _, _) in enumerate(outputs)},
        use_static_tensors=True,
        vmap_method="sequential",
        **settings,
    )


def merged_sh_adam_cute(
    shN: Array,
    exp_avg: Array,
    exp_avg_sq: Array,
    means: Array,
    color_grads: Array,
    visible: Array,
    offsets: Array,
    degrees: Array,
    rates: Array,
    count: Array,
    rounding_seed: Array,
    threshold: Array | None,
    *,
    b1: float,
    b2: float,
    eps: float,
) -> tuple[Array, Array, Array]:
    """See :func:`splatax._src.ops.adam.merged_sh_adam`.

    A block updates 32 rows. It first prepares the two factors of each gradient, a basis function
    and the gradient of a color, and then loads and stores every coefficient and its moments once.
    """
    num_steps, num_cameras, n = color_grads.shape[:3]
    old = (shN, exp_avg, exp_avg_sq)
    updated = [i for i, x in enumerate(old) if x.size > 0]
    call = _get_call(
        tuple((i, old[i].size, old[i].dtype.name) for i in updated),
        n=n,
        num_steps=num_steps,
        num_cameras=num_cameras,
        bands=shN.shape[1],
        b1=b1,
        b2=b2,
        rest_b1=1.0 - b1,
        rest_b2=1.0 - b2,
        eps=eps,
        has_m=exp_avg.size > 0,
        has_row_v=exp_avg_sq.size != shN.size,
        has_threshold=threshold is not None,
        is_m_bf16=exp_avg.dtype == jnp.bfloat16,
        is_v_bf16=exp_avg_sq.dtype == jnp.bfloat16,
    )
    outputs = call(
        *(x.reshape(-1) if x.size > 0 else jnp.zeros(1, dtype=x.dtype) for x in old),
        *(x.reshape(-1) for x in (means, color_grads, visible)),
        offsets.astype(jnp.float32).reshape(-1),
        degrees.astype(jnp.int32),
        rates.astype(jnp.float32),
        jnp.reshape(count, (1,)).astype(jnp.int32),
        jnp.reshape(rounding_seed, (1,)).astype(jnp.int32),
        jnp.reshape(0.0 if threshold is None else threshold, (1,)).astype(jnp.float32),
    )
    new = dict(zip(updated, outputs, strict=True))
    first, second, third = (new.get(i, x).reshape(x.shape) for i, x in enumerate(old))
    return first, second, third
