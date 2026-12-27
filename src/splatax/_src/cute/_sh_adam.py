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
from ._common import (
    _bits_of,
    _from_bits,
    _load_as_f32,
    _load_four_bits,
    _packed_moments,
    _random_bits,
    _sqrt_approx,
    _store_four_bits,
    _to_bits,
    _unpacked_moments,
)

_THREADS = 128
_WARPS = _THREADS // 32
_LOADED_WORDS = 12  # Registers that a thread fills with coefficients and moments at once.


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


@cute.jit
def _load_groups(
    arrays: tuple,
    bits: cute.Tensor,
    is_mine: cute.Tensor,
    tid: cutlass.Int32,
    first: cutlass.Int32,
    any_seen: cutlass.Uint32,
    s_masks: cute.Tensor,
    wave: cutlass.Constexpr,
    count: cutlass.Constexpr,
    width: cutlass.Constexpr,
    is_first: cutlass.Constexpr,
):
    """Bits of four coefficients and their moments per wave, if a row of them is seen."""
    num_arrays: cutlass.Constexpr = len(arrays)
    for w in cutlass.range_constexpr(count):
        e = (tid + (wave + w) * _THREADS) * 4
        row_a = (e // width) & 31
        row_b = ((e + 3) // width) & 31
        if cutlass.const_expr(is_first):
            is_seen = _has(any_seen, row_a) or _has(any_seen, row_b)
        else:
            is_seen = (s_masks[row_a] | s_masks[row_b]) != cutlass.Uint32(0)
        is_mine[w] = e < 32 * width and is_seen
        for i in cutlass.range_constexpr(4 * num_arrays):
            bits[4 * num_arrays * w + i] = cutlass.Uint32(0)
        if is_mine[w]:
            for i in cutlass.range_constexpr(num_arrays):
                _load_four_bits(arrays[i], first + e, bits, 4 * (num_arrays * w + i))


@cute.jit
def _update_group(
    arrays: tuple,
    bits: cute.Tensor,
    base: cutlass.Constexpr,
    first: cutlass.Int32,
    e: cutlass.Int32,
    num_active: cutlass.Int32,
    s_bases: cute.Tensor,
    s_colors: cute.Tensor,
    s_scales: cute.Tensor,
    s_masks: cute.Tensor,
    seed: cutlass.Int32,
    num_cameras: cutlass.Constexpr,
    bands: cutlass.Constexpr,
    b1: cutlass.Constexpr,
    b2: cutlass.Constexpr,
    rest_b1: cutlass.Constexpr,
    rest_b2: cutlass.Constexpr,
    eps: cutlass.Constexpr,
    is_packed: cutlass.Constexpr,
    has_m: cutlass.Constexpr,
    has_row_v: cutlass.Constexpr,
):
    """Update coefficients ``e`` to ``e + 3`` of the block, for all steps, and store them."""
    num_arrays: cutlass.Constexpr = len(arrays)
    width: cutlass.Constexpr = 3 * bands
    stride: cutlass.Constexpr = bands | 1
    none = cutlass.Uint32(0)
    steps = cute.make_rmem_tensor(4, cutlass.Uint32)
    rows = cute.make_rmem_tensor(4, cutlass.Int32)
    bases_at = cute.make_rmem_tensor(4, cutlass.Int32)
    colors_at = cute.make_rmem_tensor(4, cutlass.Int32)
    p = cute.make_rmem_tensor(4, cutlass.Float32)
    m = cute.make_rmem_tensor(4, cutlass.Float32)
    v = cute.make_rmem_tensor(4, cutlass.Float32)
    for i in cutlass.range_constexpr(4):
        rows[i] = (e + i) // width
        column = e + i - rows[i] * width
        band = column // 3
        # Coefficients above the highest degree of these steps have no moments yet.
        steps[i] = cutlass.select_(column < num_active, s_masks[rows[i]], none)
        bases_at[i] = rows[i] * stride + band
        colors_at[i] = rows[i] * 3 + column - band * 3
        dtype: cutlass.Constexpr = arrays[0].element_type
        p[i] = _from_bits(_bits_of(bits, base, i, dtype), dtype)
        m[i] = cute.Float32(0.0)
        v[i] = cute.Float32(0.0)
        if cutlass.const_expr(is_packed):
            m[i], v[i] = _unpacked_moments(_bits_of(bits, base + 4, i, cutlass.Int16))
        else:
            if cutlass.const_expr(has_m):
                m_type: cutlass.Constexpr = arrays[1].element_type
                m[i] = _from_bits(_bits_of(bits, base + 4, i, m_type), m_type)
            if cutlass.const_expr(not has_row_v):
                v_type: cutlass.Constexpr = arrays[2].element_type
                v[i] = _from_bits(_bits_of(bits, base + 8, i, v_type), v_type)

    rest = steps[0] | steps[3]  # The coefficients belong to at most two rows.
    if rest != none:
        g = cute.make_rmem_tensor(4, cutlass.Float32)
        while rest != none:
            s = cutlass.Int32(cute.arch.clz(cute.arch.brev(rest)))
            lowest = cutlass.Uint32(1) << cutlass.Uint32(s)
            for i in cutlass.range_constexpr(4):
                g[i] = cute.Float32(0.0)
                for c in cutlass.range_constexpr(num_cameras):
                    cell = (s * num_cameras + c) * 32
                    basis = s_bases[cell * stride + bases_at[i]]
                    g[i] = g[i] + basis * s_colors[cell * 3 + colors_at[i]]
            for i in cutlass.range_constexpr(4):
                is_seen = (steps[i] & lowest) != none
                step = g[i]
                if cutlass.const_expr(has_m):
                    step = b1 * m[i] + rest_b1 * g[i]
                    m[i] = cutlass.select_(is_seen, step, m[i])
                if cutlass.const_expr(has_row_v):
                    scale = s_scales[s * 32 + rows[i]]
                else:
                    new_v = b2 * v[i] + rest_b2 * (g[i] * g[i])
                    scale = s_scales[s] * cute.arch.rcp_approx(_sqrt_approx(new_v) + eps)
                    v[i] = cutlass.select_(is_seen, new_v, v[i])
                p[i] = cutlass.select_(is_seen, p[i] - scale * step, p[i])
            rest = rest ^ lowest

        # Rounding to the nearest value would undo small updates, such as the decay of the second
        # moments. The first moments change more.
        new = cute.make_rmem_tensor(4 * num_arrays, cutlass.Uint32)
        for i in cutlass.range_constexpr(4):
            at = first + e + i
            new[i] = _to_bits(p[i], arrays[0].element_type, at, seed, True)
            if cutlass.const_expr(is_packed):
                new[4 + i] = _packed_moments(m[i], v[i], _random_bits(at, seed))
            else:
                if cutlass.const_expr(has_m):
                    new[4 + i] = _to_bits(m[i], arrays[1].element_type, at, seed, False)
                if cutlass.const_expr(not has_row_v):
                    new[8 + i] = _to_bits(v[i], arrays[2].element_type, at, seed, True)
            for j in cutlass.range_constexpr(num_arrays):
                old = _bits_of(bits, base + 4 * j, i, arrays[j].element_type)
                new[4 * j + i] = cutlass.select_(steps[i] != none, new[4 * j + i], old)
        for j in cutlass.range_constexpr(num_arrays):
            _store_four_bits(arrays[j], first + e, new, 4 * j)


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
    b1: cutlass.Constexpr,
    b2: cutlass.Constexpr,
    rest_b1: cutlass.Constexpr,
    rest_b2: cutlass.Constexpr,
    eps: cutlass.Constexpr,
    has_m: cutlass.Constexpr,
    has_row_v: cutlass.Constexpr,
    has_threshold: cutlass.Constexpr,
):
    # An array of uint16, which CuTe takes for int16, holds both moments.
    is_packed: cutlass.Constexpr = exp_avg_sq.element_type == cutlass.Int16
    arrays: cutlass.Constexpr = (
        (params, exp_avg_sq)
        if is_packed
        else (params, exp_avg, exp_avg_sq)[: 1 + has_m + (not has_row_v)]
    )
    tid, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    row = tid & 31
    warp = tid >> 5
    first_row = block * 32
    zero = cute.Float32(0.0)
    none = cutlass.Uint32(0)

    k: cutlass.Constexpr = num_steps * num_cameras
    width: cutlass.Constexpr = 3 * bands
    max_degree: cutlass.Constexpr = math.isqrt(bands + 1) - 1
    stride: cutlass.Constexpr = bands | 1  # The rows start in different banks of the memory.
    num_arrays: cutlass.Constexpr = len(arrays)
    num_waves: cutlass.Constexpr = (32 * width + 4 * _THREADS - 1) // (4 * _THREADS)
    words: cutlass.Constexpr = sum(x.element_type.width // 8 for x in arrays)
    waves_at_once: cutlass.Constexpr = max(_LOADED_WORDS // words, 1)
    rounds: cutlass.Constexpr = (k + _WARPS - 1) // _WARPS
    # The mean squared gradient of a row then needs the products of all pairs of its cameras.
    has_pairs: cutlass.Constexpr = has_row_v and num_cameras > 1

    smem = SmemAllocator()
    s_bases = smem.allocate_tensor(cutlass.Float32, cute.make_layout(k * 32 * stride))
    s_colors = smem.allocate_tensor(cutlass.Float32, cute.make_layout(k * 32 * 3))
    # The learning rates, or for each row its mean squared gradient, and then the learning rate over
    # the root of the second moment.
    s_scales = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(num_steps * (32 if has_row_v else 1))
    )
    s_masks = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(32))  # Steps that see a row.

    # Bits of the rows that each camera sees. `t` counts the cameras of all steps.
    num_seen = count[0] * num_cameras
    num_words = (n + 31) // 32
    seen = cute.make_rmem_tensor(k, cutlass.Uint32)
    seen_in = cute.make_rmem_tensor(num_steps, cutlass.Uint32)
    any_seen = cutlass.Uint32(0)
    degree = cutlass.Int32(0)
    for t in cutlass.range_constexpr(k):
        seen[t] = none
        if t < num_seen:
            seen[t] = cutlass.Uint32(visible[block + t * num_words])
            degree = cute.max(degree, degrees[t // num_cameras])
        any_seen = any_seen | seen[t]
    for s in cutlass.range_constexpr(num_steps):
        seen_in[s] = seen[s * num_cameras]
        for c in cutlass.range_constexpr(1, num_cameras):
            seen_in[s] = seen_in[s] | seen[s * num_cameras + c]

    if any_seen != none:
        first = first_row * width
        bits = cute.make_rmem_tensor(4 * num_arrays * waves_at_once, cutlass.Uint32)
        is_mine = cute.make_rmem_tensor(waves_at_once, cutlass.Boolean)
        if cutlass.const_expr(not has_row_v):
            at_once: cutlass.Constexpr = min(waves_at_once, num_waves)
            _load_groups(
                arrays, bits, is_mine, tid, first, any_seen, s_masks, 0, at_once, width, True
            )

        # Each thread prepares the factors of the gradients for one row and some of the cameras. It
        # loads all numbers before it uses the first ones.
        xyz = (first_row + row) * 3
        sees = cute.make_rmem_tensor(rounds, cutlass.Boolean)
        offset = cute.make_rmem_tensor(3 * rounds, cutlass.Float32)
        color = cute.make_rmem_tensor(3 * rounds, cutlass.Float32)
        position = cute.make_rmem_tensor(3, cutlass.Float32)
        sees_any = cutlass.Boolean(False)
        for r in cutlass.range_constexpr(rounds):
            word = cutlass.Uint32(0)
            for t in cutlass.range_constexpr(r * _WARPS, min((r + 1) * _WARPS, k)):
                word = cutlass.select_(warp == t - r * _WARPS, seen[t], word)
            camera = warp + r * _WARPS
            sees[r] = _has(word, row)
            sees_any = sees_any or sees[r]
            for i in cutlass.range_constexpr(3):
                offset[3 * r + i] = zero
                color[3 * r + i] = zero
            if sees[r]:
                for i in cutlass.range_constexpr(3):
                    offset[3 * r + i] = offsets[camera * 3 + i]
                    color[3 * r + i] = _load_as_f32(color_grads, camera * n * 3 + xyz + i)
        for i in cutlass.range_constexpr(3):
            position[i] = zero
        if sees_any:
            for i in cutlass.range_constexpr(3):
                position[i] = means[xyz + i]
        for r in cutlass.range_constexpr(rounds):
            camera = warp + r * _WARPS
            cell = camera * 32 + row
            if cutlass.const_expr(num_cameras > 1):
                # The gradient of the step is the sum over all of its cameras.
                if camera < k and not sees[r]:
                    for j in cutlass.range_constexpr(bands):
                        s_bases[cell * stride + j] = zero
                    for c in cutlass.range_constexpr(3):
                        s_colors[cell * 3 + c] = zero
            if sees[r]:
                x = position[0] + offset[3 * r]
                y = position[1] + offset[3 * r + 1]
                z = position[2] + offset[3 * r + 2]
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
                    s_colors[cell * 3 + c] = color[3 * r + c]
                    colors_2 = colors_2 + color[3 * r + c] * color[3 * r + c]
                if cutlass.const_expr(has_row_v and not has_pairs):
                    # The mean over the active coefficients of the squared gradient.
                    size = cute.Float32(cute.max(_num_coefficients(step_degree), 1))
                    s_scales[cell] = bases_2 * colors_2 * cute.arch.rcp_approx(size)
        if tid < 32:
            mask = cutlass.Uint32(0)
            for s in cutlass.range_constexpr(num_steps):
                bit = (seen_in[s] >> cutlass.Uint32(row)) & cutlass.Uint32(1)
                mask = mask | (bit << cutlass.Uint32(s))
            s_masks[row] = mask
            if cutlass.const_expr(not has_row_v):
                if tid < num_steps:
                    s_scales[tid] = rates[tid]
        cute.arch.sync_threads()

        if cutlass.const_expr(has_row_v):
            # One thread per row updates its second moment for all steps.
            if tid < 32 and _has(any_seen, row):
                first_v = exp_avg_sq[first_row + row]
                v = first_v
                for s in cutlass.range_constexpr(num_steps):
                    if _has(seen_in[s], row):
                        if cutlass.const_expr(has_pairs):
                            s_scales[s * 32 + row] = _mean_of_pairs(
                                s_bases, s_colors, row, s * num_cameras, num_cameras, bands
                            ) * cute.arch.rcp_approx(
                                cute.Float32(cute.max(_num_coefficients(degrees[s]), 1))
                            )
                        v = b2 * v + rest_b2 * s_scales[s * 32 + row]
                        s_scales[s * 32 + row] = rates[s] * cute.arch.rcp_approx(cute.sqrt(v) + eps)
                exp_avg_sq[first_row + row] = v
                if cutlass.const_expr(has_threshold):
                    if not first_v > threshold[0]:
                        s_masks[row] = none
            cute.arch.sync_threads()

        for start in cutlass.range_constexpr(0, num_waves, waves_at_once):
            at_once: cutlass.Constexpr = min(waves_at_once, num_waves - start)
            if cutlass.const_expr(has_row_v or start > 0):
                _load_groups(
                    arrays,
                    bits,
                    is_mine,
                    tid,
                    first,
                    any_seen,
                    s_masks,
                    start,
                    at_once,
                    width,
                    False,
                )
            for w in cutlass.range_constexpr(at_once):
                if is_mine[w]:
                    _update_group(
                        arrays,
                        bits,
                        4 * num_arrays * w,
                        first,
                        (tid + (start + w) * _THREADS) * 4,
                        _num_coefficients(degree),
                        s_bases,
                        s_colors,
                        s_scales,
                        s_masks,
                        rounding_seed[0],
                        num_cameras,
                        bands,
                        b1,
                        b2,
                        rest_b1,
                        rest_b2,
                        eps,
                        is_packed,
                        has_m,
                        has_row_v,
                    )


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
    b1: cutlass.Constexpr,
    b2: cutlass.Constexpr,
    rest_b1: cutlass.Constexpr,
    rest_b2: cutlass.Constexpr,
    eps: cutlass.Constexpr,
    has_m: cutlass.Constexpr,
    has_row_v: cutlass.Constexpr,
    has_threshold: cutlass.Constexpr,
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
    ).launch(grid=[(n + 31) // 32, 1, 1], block=[_THREADS, 1, 1], stream=stream)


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

    A block updates 32 rows, in the same way as that of ``merged_sh_adam_pallas``.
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
        has_m=exp_avg.size > 0 or exp_avg_sq.dtype == jnp.uint16,
        has_row_v=exp_avg_sq.size != shN.size,
        has_threshold=threshold is not None,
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
