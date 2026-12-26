# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL kernel for the colors of the visible Gaussians in a training step."""

from __future__ import annotations

import functools
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from jax import Array

from ..constants import SH_C0
from ._adam_common import _compute_sh_bases_from_unit_dir
from ._common import _ld_global_v2_i32, _load_as_f32


@cute.jit
def _add_harmonics(
    r: cute.Float32,
    g: cute.Float32,
    b: cute.Float32,
    x: cute.Float32,
    y: cute.Float32,
    z: cute.Float32,
    shN: cute.Tensor,
    row: cutlass.Int32,
    degree: cutlass.Int32,
    max_degree: cutlass.Constexpr,
):
    """A color plus the spherical harmonics of the degrees 1 to ``degree`` in direction ``xyz``.

    The coefficients of Gaussian ``row`` are float32 or float16, and for ``max_degree``. Those above
    ``degree`` are not loaded.
    """
    n2 = x * x + y * y + z * z
    inverse = cute.rsqrt(n2) if n2 > cute.Float32(1e-24) else cute.Float32(0.0)
    bases = cute.make_rmem_tensor((max_degree + 1) ** 2, cutlass.Float32)
    _compute_sh_bases_from_unit_dir(x * inverse, y * inverse, z * inverse, bases, max_degree)
    first = row * (3 * ((max_degree + 1) ** 2 - 1))
    for d in cutlass.range_constexpr(1, max_degree + 1):
        if degree >= d:
            for k in cutlass.range_constexpr(d * d, (d + 1) ** 2):
                at = first + 3 * (k - 1)
                r = r + bases[k] * _load_as_f32(shN, at)
                g = g + bases[k] * _load_as_f32(shN, at + 1)
                b = b + bases[k] * _load_as_f32(shN, at + 2)
    return r, g, b


@cute.kernel
def _sh_colors_kernel(
    means: cute.Tensor,
    centers: cute.Tensor,
    sh0: cute.Tensor,
    shN: cute.Tensor,
    radii: cute.Tensor,
    active_degree: cute.Tensor,
    gate: cute.Tensor,
    limit: cute.Tensor,
    colors: cute.Tensor,
    n: int,
    max_degree: cutlass.Constexpr,
    has_gate: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    block, camera, _ = cute.arch.block_idx()
    row = block * 256 + tid
    zero = cute.Float32(0.0)
    if row < n:
        cell = camera * n + row
        r = zero
        g = zero
        b = zero
        radius_x, radius_y = _ld_global_v2_i32(radii.iterator + cell * 2)
        if radius_x > 0 and radius_y > 0:
            at = row * 3
            r = cute.Float32(SH_C0) * sh0[at]
            g = cute.Float32(SH_C0) * sh0[at + 1]
            b = cute.Float32(SH_C0) * sh0[at + 2]
            degree = active_degree[0]
            if cutlass.const_expr(has_gate):
                if gate[row] <= limit[0]:
                    degree = cutlass.Int32(0)
            if cutlass.const_expr(max_degree >= 1):
                if degree >= 1:
                    r, g, b = _add_harmonics(
                        r,
                        g,
                        b,
                        means[at] - centers[camera * 3],
                        means[at + 1] - centers[camera * 3 + 1],
                        means[at + 2] - centers[camera * 3 + 2],
                        shN,
                        row,
                        degree,
                        max_degree,
                    )
            r = cute.arch.fmax(r + cute.Float32(0.5), zero)
            g = cute.arch.fmax(g + cute.Float32(0.5), zero)
            b = cute.arch.fmax(b + cute.Float32(0.5), zero)
        colors[cell * 3] = r
        colors[cell * 3 + 1] = g
        colors[cell * 3 + 2] = b


@cute.jit
def launch_sh_colors(
    stream: cuda.CUstream,
    means: cute.Tensor,
    centers: cute.Tensor,
    sh0: cute.Tensor,
    shN: cute.Tensor,
    radii: cute.Tensor,
    active_degree: cute.Tensor,
    gate: cute.Tensor,
    limit: cute.Tensor,
    colors: cute.Tensor,
    *,
    n: int,
    num_cameras: int,
    max_degree: cutlass.Constexpr,
    has_gate: cutlass.Constexpr,
):
    _sh_colors_kernel(
        means,
        centers,
        sh0,
        shN,
        radii,
        active_degree,
        gate,
        limit,
        colors,
        n,
        max_degree,
        has_gate,
    ).launch(grid=[(n + 255) // 256, num_cameras, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=64)
def _get_call(n: int, num_cameras: int, max_degree: int, has_gate: bool):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_sh_colors,
        compile_key=launch_sh_colors,
        output_shape_dtype=jax.ShapeDtypeStruct((num_cameras * n * 3,), jnp.float32),
        use_static_tensors=True,
        vmap_method="sequential",
        n=n,
        num_cameras=num_cameras,
        max_degree=max_degree,
        has_gate=has_gate,
    )


def sh_colors_cute(
    means: Array,
    centers: Array,
    sh0: Array,
    shN: Array,
    radii: Array,
    degree: Array,
    gate: tuple[Array, Array] | None,
) -> Array:
    """See :func:`splatax._src.ops.sh_colors.sh_colors`."""
    n, num_cameras = means.shape[0], centers.shape[0]
    unused = jnp.zeros((1,), dtype=jnp.float32)
    moments, limit = (unused, unused) if gate is None else gate
    call = _get_call(n, num_cameras, math.isqrt(shN.shape[1] + 1) - 1, gate is not None)
    arrays = means, centers, sh0, shN, radii.astype(jnp.int32), degree.astype(jnp.int32)
    colors = call(*(x.reshape(-1) for x in (*arrays, moments, limit)))
    return colors.reshape(num_cameras, n, 3)
