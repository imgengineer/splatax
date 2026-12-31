# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL kernels for the L1 + SSIM loss and the geometry losses of 2DGS."""

import functools
import math
from collections.abc import Sequence

import chex
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.memory import SmemAllocator

from ..loss_tiles import (
    _OUTPUTS,
    _PAIRS,
    _ROWS,
    _THREADS,
    _VECTORS,
    LOSS_3DGS,
    LossTerms,
    _cdiv,
    _shared_memory,
    _tile_size,
    _window,
)
from . import half2 as h
from ._common import _warp_sum, install_cutlass_jax_rules

# Install the JAX rules for cutlass_call before this module binds a kernel. Under
# jax.shard_map, its outputs are otherwise typed as identical on every device. The other
# kernel modules install them by importing helpers from _common; this one imports none.
install_cutlass_jax_rules()

_SLOTS = 3 * _ROWS  # Rows of all channels in a step


@dsl_user_op
def _copy(value, *, loc=None, ip=None):
    """Copy a number in a way that the compiler does not see through.

    It moves what depends only on ``value`` up to where ``value`` is known, out of loops and next
    to loads. What depends on the copy stays behind it, and occupies no register before.
    """
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Uint32(value).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,r",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


def _load_floats(address, offset, n, loc, ip):
    names = ", ".join(f"${i}" for i in range(n))
    result = llvm.inline_asm(
        ir.Type.parse(f"!llvm.struct<({', '.join(['f32'] * n)})>"),
        [cutlass.Uint32(address).ir_value(loc=loc, ip=ip)],
        f"ld.shared.v{n}.f32 {{{names}}}, [${n}+{offset}];",
        ",".join(["=f"] * n) + ",r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    f32 = cutlass.Float32.mlir_type
    return tuple(
        cutlass.Float32(llvm.extractvalue(f32, result, [i], loc=loc, ip=ip)) for i in range(n)
    )


def _store_floats(address, offset, values, loc, ip):
    names = ", ".join(f"${i + 1}" for i in range(len(values)))
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(address).ir_value(loc=loc, ip=ip),
            *(cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in values),
        ],
        f"st.shared.v{len(values)}.f32 [$0+{offset}], {{{names}}};",
        "r," + ",".join(["f"] * len(values)),
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_pair(address, offset, *, loc=None, ip=None):
    """Two numbers of the shared memory, ``offset`` bytes behind ``address``."""
    return _load_floats(address, offset, 2, loc, ip)


@dsl_user_op
def _load_vector(address, offset, *, loc=None, ip=None):
    """Four numbers of the shared memory, ``offset`` bytes behind ``address``."""
    return _load_floats(address, offset, 4, loc, ip)


@dsl_user_op
def _store_pair(address, offset, a, b, *, loc=None, ip=None):
    _store_floats(address, offset, (a, b), loc, ip)


@dsl_user_op
def _store_vector(address, offset, a, b, c, d, *, loc=None, ip=None):
    _store_floats(address, offset, (a, b, c, d), loc, ip)


@cute.jit
def _part(x: cute.Tensor, start, size: cutlass.Constexpr) -> cute.Tensor:
    return cute.make_tensor(x.iterator + start, cute.make_layout(size))


@cute.jit
def _load_pixels(
    image: cute.Tensor,
    target: cute.Tensor,
    pixel: cutlass.Uint32,
    channel: cutlass.Uint32,
    exists,
    distance: cutlass.Constexpr,
    channels: cutlass.Constexpr,
    uint8_target: cutlass.Constexpr,
):
    """Start to load pixels of both images, 0 where they do not exist.

    The first one is ``pixel``, and the others follow at multiples of ``distance``.
    """
    x_at = image.iterator + (pixel * channels + channel)
    y_at = target.iterator + (pixel * 3 + channel)
    pixels = []
    for i in cutlass.range_constexpr(len(exists)):
        x = cute.Float32(0)
        if cutlass.const_expr(uint8_target):
            y = cutlass.Uint32(0)
            if exists[i]:
                x = x_at[i * distance * channels]
                # The bytes of CuTe have no sign: without the cast, those from 128 on are negative.
                y = cutlass.Uint32(cutlass.Uint8(y_at[i * distance * 3]))
        else:
            y = cute.Float32(0)
            if exists[i]:
                x = x_at[i * distance * channels]
                y = y_at[i * distance * 3]
        pixels.append((x, y))
    return pixels


@cute.jit
def _to_float(target, uint8_target: cutlass.Constexpr) -> cute.Float32:
    if cutlass.const_expr(uint8_target):
        # Without the copy, the conversion follows the load and waits for the memory.
        return h.fmul(cute.Float32(_copy(target)), 1.0 / 255.0)
    return target


@cute.jit
def _load_rows(
    image: cute.Tensor,
    target: cute.Tensor,
    smem: cutlass.Uint32,
    step: cutlass.Uint32,
    tid: cutlass.Uint32,
    x0: cutlass.Uint32,
    y0: cutlass.Uint32,
    last_row: cutlass.Uint32,
    width: cutlass.Constexpr,
    input_w: cutlass.Constexpr,
    radius: cutlass.Constexpr,
    channels: cutlass.Constexpr,
    uint8_target: cutlass.Constexpr,
):
    """Start to load the rows of a step. A thread loads one column of a channel.

    The first threads also load a pixel of the up to 32 columns that are left over.
    """
    parts = []
    thread = _copy(tid)
    y = y0 + step * _ROWS - 2 * radius
    for k in cutlass.range_constexpr(_cdiv(3 * input_w, _THREADS)):
        if cutlass.const_expr(k == 0):
            row, i, num_rows = cutlass.Uint32(0), thread, _ROWS
            is_mine = i < 3 * input_w
        else:
            row = thread // 32
            i, num_rows = thread - row * 32 + _THREADS, 1
            is_mine = i < 3 * input_w and row < _ROWS
        column = i // 3
        channel = i - column * 3
        x, y_k = x0 + column - 2 * radius, y + row
        is_inside = is_mine and x < width
        exists = []
        for r in cutlass.range_constexpr(num_rows):
            exists.append(is_inside and y_k + r < last_row)
        pixels = _load_pixels(
            image, target, y_k * width + x, channel, exists, width, channels, uint8_target
        )
        parts.append((is_mine, smem + (column * _PAIRS + channel * _ROWS + row) * 8, pixels))
    return parts


@cute.jit
def _store_rows(parts, uint8_target: cutlass.Constexpr):
    for k in cutlass.range_constexpr(len(parts)):
        is_mine, address, pixels = parts[k]
        if is_mine:
            for r in cutlass.range_constexpr(len(pixels)):
                x, y = pixels[r]
                _store_pair(address, 8 * r, x, _to_float(y, uint8_target))


@cute.jit
def _add_to_means(
    means: cute.Tensor,
    i: cutlass.Constexpr,
    values,
    num_values: cutlass.Constexpr,
    taps: cutlass.Constexpr,
):
    """Add input ``i`` of a row to the means of ``taps`` neighbors, for each value and output."""
    window = _window(taps)
    for o in cutlass.range_constexpr(_OUTPUTS):
        if cutlass.const_expr(0 <= i - o < taps):
            for q in cutlass.range_constexpr(num_values):
                if cutlass.const_expr(i == o):
                    means[q, o] = h.fmul(values[q], window[0])
                else:
                    means[q, o] = h.ffma(values[q], window[i - o], means[q, o])


@cute.jit
def _add_row(
    sums: cute.Tensor, q: cutlass.Constexpr, value: cute.Float32, taps: cutlass.Constexpr
) -> cute.Float32:
    """Add a row to the sums ``q`` along the columns, and return the one that is complete.

    ``sums[q, k]`` is the sum so far around the row ``k`` rows after the next one that becomes
    complete.
    """
    window = _window(taps)
    complete = h.ffma(value, window[0], sums[q, 0])
    for k in cutlass.range_constexpr(1, taps - 1):
        sums[q, k - 1] = h.ffma(value, window[k], sums[q, k])
    sums[q, taps - 2] = h.fmul(value, window[0])
    return complete


@cute.kernel
def _loss(
    image: cute.Tensor,
    target: cute.Tensor,
    tile_loss: cute.Tensor,
    gradient: cute.Tensor,
    width: cutlass.Constexpr,
    height: cutlass.Constexpr,
    tile_w: cutlass.Constexpr,
    tile_h: cutlass.Constexpr,
    channels: cutlass.Constexpr,
    uint8_target: cutlass.Constexpr,
    num_images: cutlass.Constexpr,
    l1: cutlass.Constexpr,
    ssim_weight: cutlass.Constexpr,
    l2: cutlass.Constexpr,
    taps: cutlass.Constexpr,
):
    """Weighted mean of L1, 1 - SSIM and L2 of a tile and its gradient, in one pass.

    The steps and phases are those of ``_single_pass_fused_loss_pallas``, which describes them.
    """
    radius: cutlass.Constexpr = taps // 2
    stats_w: cutlass.Constexpr = tile_w + 2 * radius
    input_w: cutlass.Constexpr = tile_w + 4 * radius
    size: cutlass.Constexpr = float(num_images * width * height * 3)
    rows: cutlass.Constexpr = _cdiv(height, tile_h)
    vectors_at, num_bytes = _shared_memory(tile_w, radius)
    tid = cutlass.Uint32(cute.arch.thread_idx()[0])
    tile_x, tile_y, _ = cute.arch.block_idx()
    if cutlass.const_expr(num_images > 1):
        # The images are below each other. The rest of the kernel works on one of them.
        index = tile_y // rows
        tile_y -= index * rows
        image = _part(image, index * (height * width * channels), height * width * channels)
        gradient = _part(gradient, index * (height * width * channels), height * width * channels)
        target = _part(target, index * (height * width * 3), height * width * 3)
        tile_loss = _part(
            tile_loss, index * (rows * _cdiv(width, tile_w)), rows * _cdiv(width, tile_w)
        )
    x0, y0 = cutlass.Uint32(tile_x) * tile_w, cutlass.Uint32(tile_y) * tile_h
    tile_rows = cute.min(cutlass.Uint32(tile_h), cutlass.Uint32(height) - y0)
    last_row = cute.min(y0 + tile_rows + 2 * radius, cutlass.Uint32(height))
    num_steps = (tile_rows + 4 * radius + _ROWS - 1) // _ROWS
    buffer = SmemAllocator().allocate_tensor(
        cutlass.Float32, cute.make_layout(num_bytes // 4), byte_alignment=16
    )
    smem = cutlass.Uint32(buffer.iterator.toint())

    # Along the rows, a thread works on one row of a channel and on a group of outputs.
    group = tid // _SLOTS
    slot = tid - group * _SLOTS
    pairs_r = smem + (group * (_OUTPUTS * _PAIRS) + slot) * 8
    vectors_r = smem + (group * (_OUTPUTS * _VECTORS) + slot) * 16
    # Along the columns, it works on one column of a channel, or on none.
    is_column = tid < 3 * stats_w
    at_column = cutlass.select_(is_column, tid, cutlass.Uint32(0))
    channel = at_column // stats_w
    column = at_column - channel * stats_w
    vectors_c = smem + (column * _VECTORS + channel * _ROWS) * 16
    in_image = is_column and x0 + column - radius < width
    in_tile = in_image and column - radius < tile_w

    # The sums along the columns of the four means and of the three derivatives of the SSIM
    sums = cute.make_rmem_tensor((7, taps - 1), cutlass.Float32)
    sums.fill(0)
    loss = cute.Float32(0)
    first_rows = _load_rows(
        *(image, target, smem, cutlass.Uint32(0), tid, x0, y0, last_row),
        *(width, input_w, radius, channels, uint8_target),
    )
    _store_rows(first_rows, uint8_target)
    cute.arch.sync_threads()
    step = cutlass.Uint32(0)
    while step < num_steps:
        next_rows = _load_rows(
            *(image, target, smem, step + 1, tid, x0, y0, last_row),
            *(width, input_w, radius, channels, uint8_target),
        )

        # 1. The means of x, y, x^2 + y^2 and x y along the rows.
        if group < _cdiv(stats_w, _OUTPUTS):
            means = cute.make_rmem_tensor((4, _OUTPUTS), cutlass.Float32)
            for i in cutlass.range_constexpr(_OUTPUTS + taps - 1):
                x, y = _load_pair(pairs_r, i * _PAIRS * 8)
                products = (x, y, h.ffma(x, x, h.fmul(y, y)), h.fmul(x, y))
                _add_to_means(means, i, products, 4, taps)
            for o in cutlass.range_constexpr(_OUTPUTS):
                _store_vector(
                    *(vectors_r, vectors_at + o * _VECTORS * 16),
                    *(means[0, o], means[1, o], means[2, o], means[3, o]),
                )
        cute.arch.sync_threads()

        # 2. These along the columns, and then the derivatives, which take their place.
        thread = _copy(tid)
        out_group = thread // _SLOTS
        out_slot = thread - out_group * _SLOTS
        out_channel = out_slot // _ROWS
        out_row = step * _ROWS + (out_slot - out_channel * _ROWS) - 4 * radius
        first = out_group * _OUTPUTS
        left = cute.min(
            cutlass.Int32(tile_w) - cutlass.Int32(first),
            cutlass.Int32(width) - cutlass.Int32(x0 + first),
        )
        exists = []
        for o in cutlass.range_constexpr(_OUTPUTS):
            exists.append(out_row < tile_rows and left > o)
        out_pixel = (y0 + out_row) * width + x0 + first
        pixels = _load_pixels(
            image, target, out_pixel, out_channel, exists, 1, channels, uint8_target
        )
        has_ssim = step >= _cdiv(2 * radius + 1 - _ROWS, _ROWS)
        for j in cutlass.range_constexpr(_ROWS):
            offset: cutlass.Constexpr = vectors_at + 16 * j
            values = _load_vector(vectors_c, offset)
            mx = _add_row(sums, 0, values[0], taps)
            my = _add_row(sums, 1, values[1], taps)
            squares = _add_row(sums, 2, values[2], taps)
            xy = _add_row(sums, 3, values[3], taps)
            if has_ssim:
                row = step * _ROWS + j - 3 * radius
                # The derivatives of the SSIM by the means of x and x y lack a factor 2. That by
                # the mean of x^2 + y^2 gets the same factor from the derivative of x^2, so the
                # gradient is multiplied by it at the end.
                mean_squares, product = h.ffma(mx, mx, h.fmul(my, my)), h.fmul(mx, my)
                inv_a = cute.arch.rcp_approx(mean_squares + 1e-4)
                inv_b = cute.arch.rcp_approx((squares - mean_squares) + 9e-4)
                c = h.ffma(2.0, product, 1e-4)
                d = h.ffma(2.0, xy - product, 9e-4)
                inv_ab = cutlass.select_(
                    in_image and row + y0 < height, h.fmul(inv_a, inv_b), cute.Float32(0)
                )
                by_xy = h.fmul(c, inv_ab)
                ssim = h.fmul(by_xy, d)
                by_x = h.ffma(h.fmul(my, d - c), inv_ab, h.fmul(h.fmul(mx, ssim), inv_b - inv_a))
                by_squares = -h.fmul(ssim, inv_b)
                weight = cutlass.select_(
                    in_tile and row < tile_rows, cute.Float32(ssim_weight), cute.Float32(0)
                )
                loss = h.ffma(weight, 1.0 - ssim, loss)
                by_x = _add_row(sums, 4, by_x, taps)
                by_squares = _add_row(sums, 5, by_squares, taps)
                by_xy = _add_row(sums, 6, by_xy, taps)
                if is_column:
                    _store_vector(vectors_c, offset, by_x, by_squares, by_xy, cute.Float32(0))
        _store_rows(next_rows, uint8_target)
        cute.arch.sync_threads()

        # 3. The derivatives along the rows, and the gradient.
        has_outputs = step >= _cdiv(4 * radius + 1 - _ROWS, _ROWS)
        if has_outputs and group < _cdiv(tile_w, _OUTPUTS):
            means = cute.make_rmem_tensor((3, _OUTPUTS), cutlass.Float32)
            for i in cutlass.range_constexpr(_OUTPUTS + taps - 1):
                values = _load_vector(vectors_r, vectors_at + i * _VECTORS * 16)
                _add_to_means(means, i, values, 3, taps)
            for o in cutlass.range_constexpr(_OUTPUTS):
                x, y = pixels[o][0], _to_float(pixels[o][1], uint8_target)
                difference = x - y
                loss = h.ffma(l1, cute.abs(difference), loss)
                # The weight with the sign of the difference, and 0 without a difference.
                direct = cute.max(h.fmul(difference, 1e30), cute.Float32(-l1 / size))
                direct = cute.min(direct, cute.Float32(l1 / size))
                if cutlass.const_expr(l2 > 0):
                    loss = h.ffma(h.fmul(l2, difference), difference, loss)
                    direct = h.ffma(2.0 * l2 / size, difference, direct)
                by_x = h.ffma(y, means[2, o], h.ffma(x, means[1, o], means[0, o]))
                if exists[o]:
                    at = (out_pixel + o) * channels + out_channel
                    gradient[at] = h.ffma(-2.0 * ssim_weight / size, by_x, direct)
                    if cutlass.const_expr(channels == 4):
                        if out_channel == 0:
                            gradient[at + 3] = cute.Float32(0)
        cute.arch.sync_threads()
        step += 1

    # The loss of the tile, always added in the same order.
    loss = _warp_sum(loss)
    if (tid & 31) == 0:
        buffer[tid >> 5] = loss
    cute.arch.sync_threads()
    if tid == 0:
        total = cute.Float32(0)
        for w in cutlass.range_constexpr(_THREADS // 32):
            total += buffer[w]
        tile_loss[tile_y * _cdiv(width, tile_w) + tile_x] = h.fmul(total, 1.0 / size)


@cute.jit
def _launch(
    stream: cuda.CUstream,
    image: cute.Tensor,
    target: cute.Tensor,
    tile_loss: cute.Tensor,
    gradient: cute.Tensor,
    *,
    width: cutlass.Constexpr,
    height: cutlass.Constexpr,
    tile_w: cutlass.Constexpr,
    tile_h: cutlass.Constexpr,
    channels: cutlass.Constexpr,
    uint8_target: cutlass.Constexpr,
    num_images: cutlass.Constexpr,
    l1: cutlass.Constexpr,
    ssim_weight: cutlass.Constexpr,
    l2: cutlass.Constexpr,
    taps: cutlass.Constexpr,
):
    _loss(
        *(image, target, tile_loss, gradient),
        *(width, height, tile_w, tile_h, channels, uint8_target, num_images),
        *(l1, ssim_weight, l2, taps),
    ).launch(
        grid=[_cdiv(width, tile_w), _cdiv(height, tile_h) * num_images, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
    )


@functools.lru_cache(maxsize=128)
def _get_fused_loss_call(
    width: int,
    height: int,
    tile_w: int,
    tile_h: int,
    channels: int,
    uint8_target: bool,
    num_images: int,
    terms: LossTerms,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        _launch,
        compile_key=_launch,
        output_shape_dtype=(
            jax.ShapeDtypeStruct(
                (_cdiv(width, tile_w) * _cdiv(height, tile_h) * num_images,), jnp.float32
            ),
            jax.ShapeDtypeStruct((width * height * channels * num_images,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        width=width,
        height=height,
        tile_w=tile_w,
        tile_h=tile_h,
        channels=channels,
        uint8_target=uint8_target,
        num_images=num_images,
        l1=terms.l1,
        ssim_weight=terms.ssim,
        l2=terms.l2,
        taps=terms.window_size,
    )


def fused_loss_and_grad(
    prediction: chex.Array,
    target: chex.Array | Sequence[chex.Array],
    terms: LossTerms = LOSS_3DGS,
) -> tuple[chex.Array, chex.Array]:
    """Mean of the ``terms`` for images, and its gradient by the prediction.

    ``prediction`` is ``(..., H, W, 3)``, or ``(..., H, W, 4)`` with a fourth channel that has no
    influence and gets the gradient 0. ``target`` is ``(..., H, W, 3)``, with floats or ``uint8``,
    or a sequence of arrays with the images one after the other.
    """
    *batch, height, width, channels = prediction.shape
    if isinstance(target, (list, tuple)):
        target = jnp.concatenate([x.reshape(-1) for x in target])
        target = target.reshape(*batch, height, width, 3)
    if channels not in (3, 4) or target.shape != (*batch, height, width, 3):
        raise ValueError("L1+SSIM expects HWC RGB(D) prediction and matching HWC RGB target")
    prediction = jnp.asarray(prediction, dtype=jnp.float32)
    if prediction.size == 0:
        return jnp.zeros((), dtype=jnp.float32), jnp.zeros_like(prediction)
    is_uint8 = target.dtype == jnp.uint8
    if not is_uint8:
        target = jnp.asarray(target, dtype=jnp.float32)
    num_images = math.prod(batch)
    tile_size = _tile_size(height, width, terms.window_size // 2, num_images)
    call = _get_fused_loss_call(width, height, *tile_size, channels, is_uint8, num_images, terms)
    tile_loss, gradient = call(prediction.reshape(-1), target.reshape(-1))
    return jnp.sum(tile_loss), gradient.reshape(prediction.shape)


@cute.kernel
def _fixed_order_sum_1d_kernel(
    vals: cute.Tensor,
    out_sum: cute.Tensor,
    n_elems: int,
):
    """Single-CTA deterministic 1D float32 reduction."""
    tid, _, _ = cute.arch.thread_idx()
    lane = tid & 31
    warp = tid >> 5
    smem = SmemAllocator()
    s_w = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8))
    acc = cute.Float32(0.0)
    i = tid
    while i < n_elems:
        acc = acc + vals[i]
        i += 256
    acc = _warp_sum(acc)
    if lane == 0:
        s_w[warp] = acc
    cute.arch.sync_threads()
    if tid == 0:
        tot = s_w[0]
        for w_i in cutlass.range_constexpr(1, 8):
            tot = tot + s_w[w_i]
        out_sum[0] = tot


@cute.kernel
def _fused_2dgs_geom_loss_kernel(
    raw_colors: cute.Tensor,
    alphas: cute.Tensor,
    normals_cam: cute.Tensor,
    distort: cute.Tensor,
    Ks: cute.Tensor,
    weights: cute.Tensor,
    tile_loss: cute.Tensor,
    vn_out: cute.Tensor,
    vd_out: cute.Tensor,
    va_out: cute.Tensor,
    height: int,
    width: int,
    gx_tiles: int,
    gy_tiles: int,
    color_stride: cutlass.Constexpr,
    expected: cutlass.Constexpr,
    inv_hw: float,
):
    """Single-pass 32x8 SMEM fused 2DGS camera-space normal consistency + distortion loss & grad.

    The depth normal of a pixel reads the depth of its four neighbors. A block therefore stages
    depth with a 2-pixel halo, evaluates the normals of its pixels and of a 1-pixel halo, keeps the
    four partial derivatives of each in SMEM and gathers the depth gradient of its own pixels.
    """
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5

    # 8-wide vertical snake tiling across (gx_tiles, gy_tiles) for L2 halo reuse.
    strip_tiles = gy_tiles * 8
    strip = bidx // strip_tiles
    rem = bidx - strip * strip_tiles
    col_w = cute.min(cutlass.Int32(8), gx_tiles - strip * 8)
    by = rem // col_w
    lx = rem - by * col_w
    bx = strip * 8 + (col_w - 1 - lx if (by & 1) != 0 else lx)
    x0 = bx * 32
    y0 = by * 8

    d_w: cutlass.Constexpr = 36
    d_h: cutlass.Constexpr = 12
    d_stride: cutlass.Constexpr = 37  # odd strides: zero SMEM bank conflicts
    p_stride: cutlass.Constexpr = 35  # 34x10 pixels, 4 partials each

    smem = SmemAllocator()
    s_p = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(10 * p_stride * 4), byte_alignment=16
    )
    s_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout(d_h * d_stride), byte_alignment=16)
    s_vn = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256 * 3), byte_alignment=16)
    s_wl = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8))

    fx = Ks[0]
    cx = Ks[2]
    fy = Ks[4]
    cy = Ks[5]
    inv_fx = cute.Float32(1.0) / fx
    inv_fy = cute.Float32(1.0) / fy
    inv_fxfy = inv_fx * inv_fy

    w_n_raw = weights[0]
    w_d_raw = weights[1]
    wn_on = w_n_raw > cute.Float32(0.0)
    wd_on = w_d_raw > cute.Float32(0.0)
    wn_eff = cutlass.select_(wn_on, w_n_raw, cute.Float32(0.0))
    wd_eff = cutlass.select_(wd_on, w_d_raw, cute.Float32(0.0))
    wn_scale = wn_eff * cute.Float32(inv_hw)
    wd_scale = wd_eff * cute.Float32(inv_hw)
    neg_wn_scale = -wn_scale

    # Stage the 36x12 depth tile into SMEM, divided by max(alpha, 1e-10) for expected depth.
    for h_it in cutlass.range_constexpr(2):
        k_i = tid if cutlass.const_expr(h_it == 0) else (tid + 256)
        if cutlass.const_expr(h_it == 0) or k_i < d_w * d_h:
            sy = k_i // d_w
            sx = k_i - sy * d_w
            gy_h = y0 + sy - 2
            gx_h = x0 + sx - 2
            d_val = cute.Float32(0.0)
            if gx_h >= 0 and gx_h < width and gy_h >= 0 and gy_h < height:
                pix_h = gy_h * width + gx_h
                d_val = raw_colors[pix_h * color_stride + 3]
                if cutlass.const_expr(expected):
                    d_val = d_val / cute.arch.fmax(alphas[pix_h], cute.Float32(1e-10))
            s_d[sy * d_stride + sx] = d_val
    cute.arch.sync_threads()

    in_row = y0 + warp < height
    in_pix = in_row and x0 + lane < width
    w_vn_off = warp * 96
    pix_loss = cute.Float32(0.0)

    # Pass 0: the 32x8 pixels of the block, one row per warp. Pass 1: the 80 halo pixels.
    for pas in cutlass.range_constexpr(2):
        px = lane
        py = warp
        if cutlass.const_expr(pas == 1):
            px = lane if tid < 64 else (cutlass.Int32(-1) if tid < 72 else cutlass.Int32(32))
            py = (tid - 64) & 7
            if tid < 64:
                py = cutlass.Int32(-1) if tid < 32 else cutlass.Int32(8)
        if cutlass.const_expr(pas == 0) or tid < 80:
            gx = x0 + px
            gy = y0 + py
            nwx = cute.Float32(0.0)
            nwy = cute.Float32(0.0)
            nwz = cute.Float32(0.0)
            ndot = cute.Float32(0.0)
            g_rt = cute.Float32(0.0)
            g_lt = cute.Float32(0.0)
            g_dn = cute.Float32(0.0)
            g_up = cute.Float32(0.0)
            if wn_on and gx > 0 and gx < width - 1 and gy > 0 and gy < height - 1:
                pix = gy * width + gx
                a_v = alphas[pix]
                ncx = normals_cam[pix * 3]
                ncy = normals_cam[pix * 3 + 1]
                ncz = normals_cam[pix * 3 + 2]
                s_c = (py + 2) * d_stride + px + 2
                d_up = s_d[s_c - d_stride]
                d_dn = s_d[s_c + d_stride]
                d_lt = s_d[s_c - 1]
                d_rt = s_d[s_c + 1]
                dd_y = d_dn - d_up
                s_y = d_dn + d_up
                dd_x = d_rt - d_lt
                s_x = d_rt + d_lt
                u_v = (cute.Float32(gx) + cute.Float32(0.5) - cx) * inv_fx
                v_v = (cute.Float32(gy) + cute.Float32(0.5) - cy) * inv_fy
                cx_n = (inv_fy * s_y) * dd_x
                cy_n = (inv_fx * s_x) * dd_y
                cz_n = -(u_v * cx_n + v_v * cy_n + inv_fxfy * (s_x * s_y))
                norm = cute.sqrt(cx_n * cx_n + cy_n * cy_n + cz_n * cz_n)
                inv_n = cute.Float32(1.0) / cute.arch.fmax(norm, cute.Float32(1e-12))
                ux = cx_n * inv_n
                uy = cy_n * inv_n
                uz = cz_n * inv_n
                nwx = a_v * ux
                nwy = a_v * uy
                nwz = a_v * uz
                n_u = ncx * ux + ncy * uy + ncz * uz
                ndot = a_v * n_u
                if norm > cute.Float32(1e-12):
                    # dL/dN of the unnormalized normal N, then the chain rule to the neighbors.
                    g_s = neg_wn_scale * a_v * inv_n
                    g_nx = g_s * (ncx - n_u * ux)
                    g_ny = g_s * (ncy - n_u * uy)
                    g_nz = g_s * (ncz - n_u * uz)
                    g_cx = (g_nx - u_v * g_nz) * inv_fy
                    g_cy = (g_ny - v_v * g_nz) * inv_fx
                    g_ss = -inv_fxfy * g_nz
                    g_sx = g_cy * dd_y + g_ss * s_y
                    g_sy = g_cx * dd_x + g_ss * s_x
                    g_dx = g_cx * s_y
                    g_dy = g_cy * s_x
                    g_rt = g_sx + g_dx
                    g_lt = g_sx - g_dx
                    g_dn = g_sy + g_dy
                    g_up = g_sy - g_dy

            s_i = ((py + 1) * p_stride + px + 1) * 4
            s_p[s_i] = g_rt
            s_p[s_i + 1] = g_lt
            s_p[s_i + 2] = g_dn
            s_p[s_i + 3] = g_up

            if cutlass.const_expr(pas == 0):
                l3 = w_vn_off + lane * 3
                s_vn[l3] = neg_wn_scale * nwx
                s_vn[l3 + 1] = neg_wn_scale * nwy
                s_vn[l3 + 2] = neg_wn_scale * nwz
                if in_pix:
                    dist_v = distort[gy * width + gx]
                    pix_loss = wn_scale * (cute.Float32(1.0) - ndot) + wd_scale * cutlass.select_(
                        wd_on, dist_v, cute.Float32(0.0)
                    )
    cute.arch.sync_threads()

    if in_pix:
        pix = (y0 + warp) * width + x0 + lane
        s_i = ((warp + 1) * p_stride + lane + 1) * 4
        g_d = (
            s_p[s_i - 4]
            + s_p[s_i + 4 + 1]
            + s_p[s_i - p_stride * 4 + 2]
            + s_p[s_i + p_stride * 4 + 3]
        )
        if cutlass.const_expr(expected):
            a_v = alphas[pix]
            g_d = g_d / cute.arch.fmax(a_v, cute.Float32(1e-10))
            g_a = -g_d * s_d[(warp + 2) * d_stride + lane + 2]
            va_out[pix] = cutlass.select_(a_v > cute.Float32(1e-10), g_a, cute.Float32(0.0))
        vd_out[pix] = g_d

    if in_row:
        row_n = cute.min(cutlass.Int32(32), width - x0)
        n_f32 = row_n * 3
        g_row_base = ((y0 + warp) * width + x0) * 3
        fv_i = lane
        while fv_i < n_f32:
            vn_out[g_row_base + fv_i] = s_vn[w_vn_off + fv_i]
            fv_i += 32

    w_sum = _warp_sum(pix_loss)
    if lane == 0:
        s_wl[warp] = w_sum
    cute.arch.sync_threads()
    if tid == 0:
        tot = s_wl[0]
        for w_i in cutlass.range_constexpr(1, 8):
            tot = tot + s_wl[w_i]
        tile_loss[by * gx_tiles + bx] = tot


@cute.jit
def _launch_fused_2dgs_geom_loss(
    stream: cuda.CUstream,
    raw_colors: cute.Tensor,
    alphas: cute.Tensor,
    normals_cam: cute.Tensor,
    distort: cute.Tensor,
    Ks: cute.Tensor,
    weights: cute.Tensor,
    out_loss: cute.Tensor,
    out_vn: cute.Tensor,
    out_vd: cute.Tensor,
    out_va: cute.Tensor,
    tile_loss: cute.Tensor,
    *,
    height: int,
    width: int,
    gx_tiles: int,
    gy_tiles: int,
    color_stride: cutlass.Constexpr,
    expected: cutlass.Constexpr,
    inv_hw: float,
):
    n_tiles = gx_tiles * gy_tiles
    _fused_2dgs_geom_loss_kernel(
        raw_colors,
        alphas,
        normals_cam,
        distort,
        Ks,
        weights,
        tile_loss,
        out_vn,
        out_vd,
        out_va,
        height,
        width,
        gx_tiles,
        gy_tiles,
        color_stride,
        expected,
        inv_hw,
    ).launch(grid=[n_tiles, 1, 1], block=[256, 1, 1], stream=stream)
    _fixed_order_sum_1d_kernel(tile_loss, out_loss, n_tiles).launch(
        grid=[1, 1, 1], block=[256, 1, 1], stream=stream
    )


@functools.lru_cache(maxsize=64)
def _get_fused_2dgs_geom_loss_call(height: int, width: int, color_stride: int, expected: bool):
    from cutlass.jax import cutlass_call

    gx_tiles = (width + 31) // 32
    gy_tiles = (height + 7) // 8
    n_tiles = gx_tiles * gy_tiles
    n_pix = height * width
    return cutlass_call(
        _launch_fused_2dgs_geom_loss,
        compile_key=_launch_fused_2dgs_geom_loss,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((1,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix * 3,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix if expected else 1,), jnp.float32),
            jax.ShapeDtypeStruct((n_tiles,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        height=height,
        width=width,
        gx_tiles=gx_tiles,
        gy_tiles=gy_tiles,
        color_stride=color_stride,
        expected=expected,
        inv_hw=1.0 / float(max(n_pix, 1)),
    )


def fused_2dgs_geom_loss_and_grad_cute(
    raw_colors: chex.Array,
    alphas: chex.Array,
    normals_cam: chex.Array,
    distort: chex.Array,
    Ks: chex.Array,
    weights: chex.Array,
    *,
    expected: bool,
) -> tuple[chex.Array, chex.Array, chex.Array, chex.Array]:
    """CuTe version of ``splatax._src.pallas.fused_loss.fused_2dgs_geom_loss_and_grad_pallas``."""
    height, width = alphas.shape[-3:-1]
    call = _get_fused_2dgs_geom_loss_call(height, width, raw_colors.shape[-1], expected)
    loss_1, vn, vd, va, _ = call(
        *(
            x.astype(jnp.float32).reshape(-1)
            for x in (raw_colors, alphas, normals_cam, distort, Ks, weights)
        )
    )
    return loss_1[0], vn, vd, va
