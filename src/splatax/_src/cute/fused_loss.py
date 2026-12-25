# SPDX-FileCopyrightText: Copyright (c) 2024-2025 Rahul Goel and fused-ssim contributors
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0 AND MIT

"""CuTe port of fused-ssim's fused L1 + SSIM loss and image gradient kernels.

The source is the fusedl1ssim_loss kernels of ssim.cu in the AMD-Ecosystem fork
of fused-ssim (branch moat-port, commit d3213b4). Its MIT notice is in
LICENSE.fused_ssim. Images use HWC layout.

The source runs two kernels: one writes per-pixel losses and SSIM partial
derivatives, the other blurs those partials into the image gradient. Here one
block computes a 32x16 output tile end to end. It recomputes the window
statistics over the 5-pixel halo its gradient needs, so neither the loss map
nor the partials reach global memory. Per channel, the block

1. copies the image and target tiles (36x52, zero padded) to shared memory,
   asynchronously while the previous channel finishes;
2. sums x, x^2, y, y^2 and xy horizontally (36x42);
3. sums them vertically into the window statistics of the 26x42 partials
   region, then evaluates SSIM, its partial derivatives and the loss;
4. blurs the partials horizontally (26x32), then vertically into the image
   gradient of the output tile.

Packed training also reduces the gradient magnitude while writing each tile,
so normalization does not need another traversal of the full image gradient.

Every blur adds its taps in the source's order. The partial derivatives use
approximate reciprocals of the SSIM denominators instead of the source's
divisions, which changes the gradient by ~1e-6 relative.
"""

import functools

import chex
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.memory import SmemAllocator

from . import half2 as h
from ._common import _warp_sum, install_cutlass_jax_rules

# Install the JAX rules for cutlass_call before this module binds a kernel. Under
# jax.shard_map, its outputs are otherwise typed as identical on every device. The other
# kernel modules install them by importing helpers from _common; this one imports none.
install_cutlass_jax_rules()


_GAUSS = (
    0.001028380123898387,
    0.0075987582094967365,
    0.036000773310661316,
    0.10936068743467331,
    0.21300552785396576,
    0.26601171493530273,
    0.21300552785396576,
    0.10936068743467331,
    0.036000773310661316,
    0.0075987582094967365,
    0.001028380123898387,
)
_RADIUS = 5
_TAPS = 2 * _RADIUS + 1
_TILE_W, _TILE_H = 32, 16
# Statistics and partials cover the tile and its halo; the image tile one more halo.
_STAT_W, _STAT_H = _TILE_W + 2 * _RADIUS, _TILE_H + 2 * _RADIUS
_IMAGE_W, _IMAGE_H = _STAT_W + 2 * _RADIUS, _STAT_H + 2 * _RADIUS
_THREADS = 256
# Consecutive outputs per thread in each pass; neighbors share their inputs.
_ROW_SUMS = 6
_COLUMN_SUMS = 5
_ROW_PARTIALS = 4
_COLUMN_PARTIALS = 2
# Padded row stride of the horizontally blurred partials (fewer bank conflicts).
_BLUR_STRIDE = _TILE_W + 1


@dsl_user_op
def _copy_async(destination, source, size, *, loc=None, ip=None):
    """cp.async of one float to shared memory; zero-filled when size is 0."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(destination.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Int64(source.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Int32(size).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 4, $2;",
        "r,l,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _copy_tiles(image, target, tiles, tid, x0, y0, c, width, height, uint8_target):
    """Start copying channel c of the image and target tiles (zero padded)."""
    rows = _THREADS // _IMAGE_W
    if tid < rows * _IMAGE_W:
        r = tid // _IMAGE_W
        col = tid - r * _IMAGE_W
        gx = x0 + col - 2 * _RADIUS
        while r < _IMAGE_H:
            gy = y0 + r - 2 * _RADIUS
            p = cutlass.Int32(c)
            size = 0
            if gx >= 0 and gx < width and gy >= 0 and gy < height:
                p = (gy * width + gx) * 3 + c
                size = 4
            _copy_async(tiles.iterator + (r * _IMAGE_W + col), image.iterator + p, size)
            if cutlass.const_expr(uint8_target):
                value = cute.Float32(0)
                if size != 0:
                    value = cute.Float32(cutlass.Uint8(target[p])) * cute.Float32(1.0 / 255.0)
                tiles[1, r, col] = value
            else:
                _copy_async(
                    tiles.iterator + (_IMAGE_H * _IMAGE_W + r * _IMAGE_W + col),
                    target.iterator + p,
                    size,
                )
            r += rows
    cute.arch.cp_async_commit_group()


@cute.kernel
def _loss(
    image: cute.Tensor,
    target: cute.Tensor,
    block_loss: cute.Tensor,
    gradient: cute.Tensor,
    block_scale: cute.Tensor,
    width: cutlass.Constexpr,
    height: cutlass.Constexpr,
    uint8_target: cutlass.Constexpr,
    with_scale: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bx, by, _ = cute.arch.block_idx()
    x0, y0 = bx * _TILE_W, by * _TILE_H
    image_size = _IMAGE_H * _IMAGE_W
    stat_size = _STAT_H * _STAT_W
    smem = SmemAllocator()
    # The image tiles are dead once summed, the row sums once the partials exist.
    first = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(max(2 * image_size, 3 * stat_size)), byte_alignment=16
    )
    second = smem.allocate_tensor(
        cutlass.Float32,
        cute.make_layout(max(5 * _IMAGE_H * _STAT_W, 3 * _STAT_H * _BLUR_STRIDE)),
        byte_alignment=16,
    )
    warp_loss = smem.allocate_tensor(cutlass.Float32, cute.make_layout(_THREADS // 32))
    if cutlass.const_expr(with_scale):
        warp_scale = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(_THREADS // 32))
    tiles = cute.make_tensor(
        first.iterator, cute.make_layout((2, _IMAGE_H, _IMAGE_W), stride=(image_size, _IMAGE_W, 1))
    )
    partials = cute.make_tensor(
        first.iterator, cute.make_layout((3, _STAT_H, _STAT_W), stride=(stat_size, _STAT_W, 1))
    )
    row_sums = cute.make_tensor(
        second.iterator,
        cute.make_layout((5, _IMAGE_H, _STAT_W), stride=(_IMAGE_H * _STAT_W, _STAT_W, 1)),
    )
    blurred = cute.make_tensor(
        second.iterator,
        cute.make_layout(
            (3, _STAT_H, _BLUR_STRIDE), stride=(_STAT_H * _BLUR_STRIDE, _BLUR_STRIDE, 1)
        ),
    )
    # Each pass's first row and column for this thread.
    row_groups = _STAT_W // _ROW_SUMS
    sum_row = tid // row_groups
    sum_col = (tid - sum_row * row_groups) * _ROW_SUMS
    stat_row_grp = tid // _STAT_W
    stat_col = tid - stat_row_grp * _STAT_W
    stat_row = stat_row_grp * _COLUMN_SUMS
    blur_groups = _TILE_W // _ROW_PARTIALS
    blur_row = tid // blur_groups
    blur_col = (tid - blur_row * blur_groups) * _ROW_PARTIALS
    out_row_grp = tid // _TILE_W
    out_col = tid - out_row_grp * _TILE_W
    out_row = out_row_grp * _COLUMN_PARTIALS
    stat_tasks = _STAT_W * ((_STAT_H + _COLUMN_SUMS - 1) // _COLUMN_SUMS)
    # Pixel values needed after the image tiles are overwritten.
    stat_pixels = cute.make_rmem_tensor((2, _COLUMN_SUMS), cutlass.Float32)
    out_pixels = cute.make_rmem_tensor((2, _COLUMN_PARTIALS), cutlass.Float32)
    loss = cute.Float32(0)
    scale_bits = cutlass.Uint32(0)
    _copy_tiles(image, target, tiles, tid, x0, y0, 0, width, height, uint8_target)
    for c in range(3):
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if tid < _IMAGE_H * row_groups:
            rsums = cute.make_rmem_tensor((5, _ROW_SUMS), cutlass.Float32)
            rsums.fill(0)
            for i in cutlass.range_constexpr(_ROW_SUMS + _TAPS - 1):
                a = tiles[0, sum_row, sum_col + i]
                b = tiles[1, sum_row, sum_col + i]
                a2 = a * a
                b2 = b * b
                ab = a * b
                for o in cutlass.range_constexpr(_ROW_SUMS):
                    if cutlass.const_expr(0 <= i - o < _TAPS):
                        w = _GAUSS[i - o]
                        rsums[0, o] += a * w
                        rsums[1, o] += a2 * w
                        rsums[2, o] += b * w
                        rsums[3, o] += b2 * w
                        rsums[4, o] += ab * w
            for o in cutlass.range_constexpr(_ROW_SUMS):
                for q in cutlass.range_constexpr(5):
                    row_sums[q, sum_row, sum_col + o] = rsums[q, o]
        if tid < stat_tasks:
            for r in cutlass.range_constexpr(_COLUMN_SUMS):
                if stat_row + r < _STAT_H:
                    stat_pixels[0, r] = tiles[0, stat_row + r + _RADIUS, stat_col + _RADIUS]
                    stat_pixels[1, r] = tiles[1, stat_row + r + _RADIUS, stat_col + _RADIUS]
        for r in cutlass.range_constexpr(_COLUMN_PARTIALS):
            out_pixels[0, r] = tiles[0, out_row + r + 2 * _RADIUS, out_col + 2 * _RADIUS]
            out_pixels[1, r] = tiles[1, out_row + r + 2 * _RADIUS, out_col + 2 * _RADIUS]
        cute.arch.sync_threads()
        if tid < stat_tasks:
            # Rows stream through the window sums; each still adds its taps in order.
            sums = cute.make_rmem_tensor((5, _COLUMN_SUMS), cutlass.Float32)
            sums.fill(0)
            for i in cutlass.range_constexpr(_COLUMN_SUMS + _TAPS - 1):
                if cutlass.const_expr(i < _TAPS) or stat_row + i < _IMAGE_H:
                    for q in cutlass.range_constexpr(5):
                        value = row_sums[q, stat_row + i, stat_col]
                        for r in cutlass.range_constexpr(_COLUMN_SUMS):
                            if cutlass.const_expr(0 <= i - r < _TAPS):
                                sums[q, r] += value * _GAUSS[i - r]
            for r in cutlass.range_constexpr(_COLUMN_SUMS):
                if stat_row + r < _STAT_H:
                    mx, xx, my, yy, xy = sums[0, r], sums[1, r], sums[2, r], sums[3, r], sums[4, r]
                    a = mx * mx + my * my + 0.0001
                    b = (xx - mx * mx) + (yy - my * my) + 0.0009
                    cc = 2.0 * mx * my + 0.0001
                    dd = 2.0 * (xy - mx * my) + 0.0009
                    gy, gx = y0 + stat_row + r - _RADIUS, x0 + stat_col - _RADIUS
                    # The partials blurred into the gradient include the
                    # source's -0.2 / N loss weight; outside the image they are 0.
                    p0, p1, p2 = cute.Float32(0), cute.Float32(0), cute.Float32(0)
                    if gx >= 0 and gx < width and gy >= 0 and gy < height:
                        weight = -0.2 / (width * height * 3)
                        inv_a, inv_b = cute.arch.rcp_approx(a), cute.arch.rcp_approx(b)
                        inv_ab = inv_a * inv_b
                        ssim = cc * dd * inv_ab
                        w_ab = inv_ab * weight
                        w_ssim = ssim * weight
                        p0 = 2.0 * my * (dd - cc) * w_ab + 2.0 * mx * w_ssim * (inv_b - inv_a)
                        p1 = -w_ssim * inv_b
                        p2 = 2.0 * cc * w_ab
                        if (
                            stat_row + r >= _RADIUS
                            and stat_row + r < _RADIUS + _TILE_H
                            and stat_col >= _RADIUS
                            and stat_col < _RADIUS + _TILE_W
                        ):
                            l1 = cute.abs(stat_pixels[0, r] - stat_pixels[1, r])
                            loss += 0.2 * (1.0 - ssim) + 0.8 * l1
                    partials[0, stat_row + r, stat_col] = p0
                    partials[1, stat_row + r, stat_col] = p1
                    partials[2, stat_row + r, stat_col] = p2
        cute.arch.sync_threads()
        if tid < _STAT_H * blur_groups:
            bsums = cute.make_rmem_tensor((3, _ROW_PARTIALS), cutlass.Float32)
            bsums.fill(0)
            for i in cutlass.range_constexpr(_ROW_PARTIALS + _TAPS - 1):
                p0_v = partials[0, blur_row, blur_col + i]
                p1_v = partials[1, blur_row, blur_col + i]
                p2_v = partials[2, blur_row, blur_col + i]
                for o in cutlass.range_constexpr(_ROW_PARTIALS):
                    if cutlass.const_expr(0 <= i - o < _TAPS):
                        w = _GAUSS[i - o]
                        bsums[0, o] += p0_v * w
                        bsums[1, o] += p1_v * w
                        bsums[2, o] += p2_v * w
            for o in cutlass.range_constexpr(_ROW_PARTIALS):
                for k in cutlass.range_constexpr(3):
                    blurred[k, blur_row, blur_col + o] = bsums[k, o]
        cute.arch.sync_threads()
        # The partials are consumed: start the next channel's tiles.
        if c < 2:
            _copy_tiles(image, target, tiles, tid, x0, y0, c + 1, width, height, uint8_target)
        s0_a = cute.make_rmem_tensor(_COLUMN_PARTIALS, cutlass.Float32)
        s1_a = cute.make_rmem_tensor(_COLUMN_PARTIALS, cutlass.Float32)
        s2_a = cute.make_rmem_tensor(_COLUMN_PARTIALS, cutlass.Float32)
        s0_a.fill(0)
        s1_a.fill(0)
        s2_a.fill(0)
        for i in cutlass.range_constexpr(_COLUMN_PARTIALS + _TAPS - 1):
            b0 = blurred[0, out_row + i, out_col]
            b1 = blurred[1, out_row + i, out_col]
            b2 = blurred[2, out_row + i, out_col]
            for r in cutlass.range_constexpr(_COLUMN_PARTIALS):
                if cutlass.const_expr(0 <= i - r < _TAPS):
                    w = _GAUSS[i - r]
                    s0_a[r] += b0 * w
                    s1_a[r] += b1 * w
                    s2_a[r] += b2 * w
        for r in cutlass.range_constexpr(_COLUMN_PARTIALS):
            px, py = x0 + out_col, y0 + out_row + r
            if px < width and py < height:
                a, b = out_pixels[0, r], out_pixels[1, r]
                sign = cute.Float32(0)
                if a > b:
                    sign = 1.0
                elif a < b:
                    sign = -1.0
                value = (
                    s0_a[r] + 2.0 * a * s1_a[r] + b * s2_a[r] + 0.8 * sign / (width * height * 3)
                )
                gradient[(py * width + px) * 3 + c] = value
                if cutlass.const_expr(with_scale):
                    # Positive float bits sort by magnitude; NaNs stay above infinity.
                    scale_bits = cute.max(scale_bits, h.float_bits(value) & 0x7FFFFFFF)
    for level in cutlass.range_constexpr(5):
        loss += cute.arch.shuffle_sync_bfly(loss, 16 >> level)
    if (tid & 31) == 0:
        warp_loss[tid >> 5] = loss
    if cutlass.const_expr(with_scale):
        scale_bits = cute.arch.warp_redux_sync(scale_bits, "max")
        if (tid & 31) == 0:
            warp_scale[tid >> 5] = scale_bits
    cute.arch.sync_threads()
    if tid == 0:
        total = cute.Float32(0)
        for w_i in cutlass.range_constexpr(_THREADS // 32):
            total += warp_loss[w_i]
        block = by * ((width + _TILE_W - 1) // _TILE_W) + bx
        block_loss[block] = total
        if cutlass.const_expr(with_scale):
            for w_i in cutlass.range_constexpr(_THREADS // 32):
                scale_bits = cute.max(scale_bits, warp_scale[w_i])
            block_scale[block] = h.bits_float(scale_bits)


@cute.jit
def _launch(
    stream: cuda.CUstream,
    image: cute.Tensor,
    target: cute.Tensor,
    block_loss: cute.Tensor,
    gradient: cute.Tensor,
    block_scale: cute.Tensor,
    *,
    width: cutlass.Constexpr,
    height: cutlass.Constexpr,
    uint8_target: cutlass.Constexpr,
    with_scale: cutlass.Constexpr,
):
    grid = [(width + _TILE_W - 1) // _TILE_W, (height + _TILE_H - 1) // _TILE_H, 1]
    _loss(
        image, target, block_loss, gradient, block_scale, width, height, uint8_target, with_scale
    ).launch(grid=grid, block=[_THREADS, 1, 1], stream=stream)


def fused_loss_and_grad(
    prediction: chex.Array, target: chex.Array
) -> tuple[chex.Array, chex.Array]:
    """Mean fused-ssim L1+SSIM loss and its image gradient (weight 0.2).

    Prediction is float32; target is normalized float32 or uint8 RGB.
    Uint8 targets are normalized while loading tiles, without a full-image
    float32 intermediate.
    """
    loss, gradient, _ = _fused_loss(prediction, target, with_scale=False)
    return loss, gradient


@functools.lru_cache(maxsize=128)
def _get_fused_loss_call(
    width: int,
    height: int,
    uint8_target: bool,
    with_scale: bool,
):
    from cutlass.jax import cutlass_call

    blocks = -(-width // _TILE_W) * -(-height // _TILE_H)
    return cutlass_call(
        _launch,
        compile_key=_launch,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((blocks,), jnp.float32),
            jax.ShapeDtypeStruct((width * height * 3,), jnp.float32),
            jax.ShapeDtypeStruct((blocks if with_scale else 1,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        width=width,
        height=height,
        uint8_target=uint8_target,
        with_scale=with_scale,
    )


def _fused_loss(
    prediction: chex.Array, target: chex.Array, *, with_scale: bool
) -> tuple[chex.Array, chex.Array, chex.Array]:
    height, width, channels = prediction.shape
    if channels != 3 or target.shape != prediction.shape:
        raise ValueError("L1+SSIM expects matching HWC RGB images")
    prediction = jnp.asarray(prediction, dtype=jnp.float32)
    if height == 0 or width == 0:
        return (
            jnp.zeros((), dtype=jnp.float32),
            jnp.zeros_like(prediction),
            jnp.zeros((1,), dtype=jnp.float32),
        )
    is_u8 = target.dtype == jnp.uint8
    target_in = target if is_u8 else jnp.asarray(target, dtype=jnp.float32)
    # CuTe byte tensors expose signless i8; dispatch with the JAX dtype and
    # explicitly cast byte reads to Uint8 before normalizing them.
    call = _get_fused_loss_call(width, height, is_u8, with_scale)
    block_loss, gradient, block_scale = call(prediction.reshape(-1), target_in.reshape(-1))
    return jnp.sum(block_loss) / prediction.size, gradient.reshape(prediction.shape), block_scale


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
