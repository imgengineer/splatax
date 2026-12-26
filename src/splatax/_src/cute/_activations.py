# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL kernel for the activations of scales and opacities."""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from jax import Array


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
