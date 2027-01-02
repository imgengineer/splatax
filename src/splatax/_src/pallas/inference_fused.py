# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Rasterizer of :mod:`splatax.inference` on Pallas: images without gradients."""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import mosaic_gpu as plgpu
from jax.typing import DTypeLike
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu as gpu_d, math as math_d, memref as memref_d

from ..constants import ALPHA_THRESHOLD, MAX_ALPHA, TRANSMITTANCE_THRESHOLD
from ._inference_common import (
    _mlir_tile_range,
    _ptx_half2_get,
    _ptx_half2_pack,
    _ptx_st_global_u64_f16,
)
from ._mgpu import mgpu_call
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, inline_mgpu
from ._mlir_flow import _compare, _float, _if, _int, _while
from ._ptx import (
    _ptx_bar_red_or_cta,
    _ptx_bfind,
    _ptx_bit,
    _ptx_cp_async_16_u32,
    _ptx_cp_async_commit,
    _ptx_cp_async_wait_all,
    _ptx_ex2_approx,
    _ptx_ld_global_v4_f32,
    _ptx_ld_global_v4_i32,
    _ptx_ld_shared_f32,
    _ptx_ld_shared_i32,
    _ptx_ld_shared_v4_f32,
    _ptx_st_global_v4_f32,
    _ptx_st_shared_i32,
    _ptx_vote_ballot,
    _smem_addr_u32,
    _smem_base_u32,
)
from ._rasterize_3dgs_aux import _mlir_blocks_of_tile
from ._worklist import mgpu_build_tile_worklist_splitk

#: Gaussians that a tile loads at once, one per lane.
# 64 (vs 128) halves SMEM (5 KB vs 9 KB) for more L1 capacity and exits opaque tiles 2x sooner.
_BATCH: int = 64

# Shared memory of a tile, in bytes, for two batches: which pixels each Gaussian reaches, the first
# four numbers of its row, and the others.
_SHAPES: int = 8 * _BATCH
_COLORS: int = 40 * _BATCH
_SMEM_BYTES: int = 72 * _BATCH

#: Images with fewer tiles do not divide the long lists.
_SPLIT_MIN_TILES: int = 64

# Up to 128 lists with more than 3,072 pairs are divided into at most 4 segments.
_SPLIT_MIN_LEN: int = 3072
_SPLIT_LEN: int = 2048
_SPLIT_SEGMENTS: int = 4
_SPLIT_MAX_TILES: int = 128
_SPLIT_MAX_SEGMENTS: int = 256


def _mlir_pixel_of_thread(tile: ir.Value, thread: ir.Value, tw: int) -> tuple[ir.Value, ir.Value]:
    """Pixel of one of the 256 threads for a tile.

    The 8 warps have 8 x 4 pixels each, of which lanes 0 to 15 have the left half and the others the
    right one.
    """
    ty = arith.divui(tile, _int(tw))
    tx = arith.subi(tile, arith.muli(ty, _int(tw)))

    def bits(first: int, count: int, to: int) -> ir.Value:
        x = arith.andi(arith.shrui(thread, _int(first)), _int((1 << count) - 1))
        return arith.shli(x, _int(to))

    x = arith.ori(bits(5, 1, 3), arith.ori(bits(4, 1, 2), bits(0, 2, 0)))
    y = arith.ori(bits(6, 2, 2), bits(2, 2, 0))
    return arith.addi(arith.shli(tx, _int(4)), x), arith.addi(arith.shli(ty, _int(4)), y)


def _mlir_store_pixel(
    image: ir.Value,
    background: ir.Value | None,
    px: ir.Value,
    py: ir.Value,
    color: Sequence[ir.Value],
    t: ir.Value,
    size: tuple[int, int],
) -> None:
    """Store the color in front of the background and the transmittance, if the pixel exists."""
    index, i64 = ir.IndexType.get(), ir.IntegerType.get_signless(64)
    width, height = size

    def store() -> None:
        r, g, b = color
        if background is not None:
            r, g, b = (
                math_d.fma(t, memref_d.load(background, [arith.constant(index, k)]), c)
                for k, c in enumerate((r, g, b))
            )
        at = arith.addi(arith.muli(py, _int(width)), px)
        at = arith.muli(arith.extsi(i64, at), arith.constant(i64, 4))
        if ir.MemRefType(image.type).element_type == t.type:
            _ptx_st_global_v4_f32(r, g, b, t, image, at)
        else:
            _ptx_st_global_u64_f16(_ptx_half2_pack(r, g), _ptx_half2_pack(b, t), image, at)

    is_inside = arith.andi(_compare("slt", px, _int(width)), _compare("slt", py, _int(height)))
    _if(is_inside, store)


def infer_rasterize_pallas(
    rows: Array,
    image_width: int,
    image_height: int,
    isect_offsets: Array,
    flatten_ids: Array,
    background: Array | None = None,
    *,
    pair_count: Array | None = None,
    dtype: DTypeLike = jnp.float16,
) -> Array:
    """Colors and transmittance of an image, ``(1, H, W, 4)`` in ``float16`` or ``float32``.

    ``rows`` are those of ``infer_proj_sh_pallas`` with 8 numbers per Gaussian: the 2D mean, the
    conic of ``_mlir_row_conic``, the opacity, and in ``float16`` the color and the exponent up to
    which pixels see the Gaussian. The lists are those of tiles of 16 x 16 pixels.

    A block of 256 threads, one per pixel, renders a tile or a segment of a long list:

    1. Each lane of the first warps loads one of the next 128 Gaussians, while all warps blend those
       before them.
    2. The same lanes find the blocks of 4 x 4 pixels that their Gaussians reach. Each warp has two
       of the 16 blocks and only looks at its two bits.
    3. Each lane blends the Gaussians that reach its block, from the front to the back.
    """
    size = width, height = int(image_width), int(image_height)
    th, tw = isect_offsets.shape[-2:]
    n_tiles, n_pairs = th * tw, int(flatten_ids.size)
    if background is not None:
        background = background.astype(jnp.float32).reshape(3)
    if 0 in (width, height, n_pairs, rows.size):
        color = jnp.zeros((3,), jnp.float32) if background is None else background
        pixel = jnp.append(color, 1.0).astype(dtype)
        return jnp.broadcast_to(pixel, (1, height, width, 4))

    offsets = isect_offsets.astype(jnp.int32).reshape(-1)
    has_count = pair_count is not None
    count = jnp.asarray(pair_count, jnp.int32).reshape(1) if has_count else offsets
    arrays = {
        "rows": rows.astype(jnp.float32).reshape(-1),
        "offsets": offsets,
        "ids": flatten_ids.astype(jnp.int32).reshape(-1),
        "count": count,
    }
    if background is not None:
        arrays["background"] = background
    is_split = n_tiles >= _SPLIT_MIN_TILES
    if is_split:
        arrays["order"], arrays["info"], arrays["segments"], tiles = (
            mgpu_build_tile_worklist_splitk(
                offsets,
                count,
                th=th,
                tw=tw,
                n_isects=n_pairs,
                has_pair_count=has_count,
                split_thresh=_SPLIT_MIN_LEN,
                chunk_size=_SPLIT_LEN,
                k_max=_SPLIT_SEGMENTS,
                max_split_tiles=_SPLIT_MAX_TILES,
                max_split_slots=_SPLIT_MAX_SEGMENTS,
            )
        )
    names, n_ro, n_out = list(arrays), len(arrays), 1 + is_split

    def kernel(*refs):
        types = [_REF_RO] * n_ro + [_REF_WO] * n_out + [_REF_RW]

        @inline_mgpu(arg_types=tuple(types), return_type=())
        def _run(ctx, *ir_args):
            del ctx
            _emit(dict(zip(names, ir_args[:n_ro], strict=True)), ir_args[n_ro:-1], ir_args[-1])

        _run(*refs)

    def _emit(ref: dict[str, ir.Value], out: Sequence[ir.Value], smem: ir.Value) -> None:
        index, i1 = ir.IndexType.get(), ir.IntegerType.get_signless(1)
        i32, i64, f32 = _int(0).type, ir.IntegerType.get_signless(64), _float(0.0).type
        zero, none = _float(0.0), _int(0)
        block = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
        thread = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
        warp, lane = arith.shrui(thread, _int(5)), arith.andi(thread, _int(31))
        smem = _smem_base_u32(smem)

        def info(k: int) -> ir.Value:
            """Number of the divided lists (0) and of their segments (1)."""
            return memref_d.load(ref["info"], [arith.constant(index, k)])

        def whole_list(tile: ir.Value) -> list[ir.Value]:
            pairs = _mlir_tile_range(
                ref["offsets"], ref["count"], tile, n_tiles, n_pairs, has_count
            )
            return [tile, *pairs]

        def render(tile: ir.Value, start: ir.Value, end: ir.Value) -> None:
            px_i, py_i = _mlir_pixel_of_thread(tile, thread, tw)
            px, py = (arith.addf(arith.sitofp(f32, x), _float(0.5)) for x in (px_i, py_i))
            is_inside = arith.andi(
                _compare("slt", px_i, _int(width)), _compare("slt", py_i, _int(height))
            )

            def load(first_slot: ir.Value, first: ir.Value) -> None:
                """Start to load the Gaussians from the pair ``first`` on."""

                def issue() -> None:
                    pair = arith.addi(first, thread)
                    (row,) = _if(
                        _compare("slt", pair, end),
                        lambda: [memref_d.load(ref["ids"], [arith.index_cast(index, pair)])],
                        [_int(-1)],
                        [i32],
                    )
                    # The first of 32 Gaussians has the last slot, so that its bit is the highest.
                    slot = arith.addi(first_slot, arith.xori(thread, _int(31)))
                    _ptx_st_shared_i32(row, _smem_addr_u32(smem, slot))

                    def copy() -> None:
                        to = _smem_addr_u32(smem, slot, 4)
                        at = arith.muli(arith.extsi(i64, row), arith.constant(i64, 8))
                        for part, offset in ((_SHAPES, 0), (_COLORS, 4)):
                            source = arith.addi(at, arith.constant(i64, offset))
                            _ptx_cp_async_16_u32(to, ref["rows"], source, part)

                    _if(_compare("sge", row, none), copy)

                _if(_compare("slt", thread, _int(_BATCH)), issue)
                _ptx_cp_async_commit()

            def finish_loading(first_slot: ir.Value) -> None:
                """Replace the indices of loaded Gaussians by the blocks of pixels they reach."""
                _ptx_cp_async_wait_all()
                slot = arith.addi(first_slot, arith.xori(thread, _int(31)))
                place = _smem_addr_u32(smem, slot)

                def find() -> list[ir.Value]:
                    at = _smem_addr_u32(smem, slot, 4)
                    mx, my, c0, c1 = _ptx_ld_shared_v4_f32(at, _SHAPES)
                    c2 = _ptx_ld_shared_f32(at, _COLORS)
                    limit = _ptx_half2_get(_ptx_ld_shared_i32(at, _COLORS + 12), True)
                    # Relative to the corner of the tile
                    mean = [
                        arith.subf(
                            m, arith.sitofp(f32, arith.andi(arith.fptosi(i32, p), _int(-16)))
                        )
                        for m, p in ((mx, px), (my, py))
                    ]
                    return [_mlir_blocks_of_tile(mean, (c0, c1, c2), limit)]

                def replace() -> None:
                    is_there = _compare("sge", _ptx_ld_shared_i32(place), none)
                    (blocks,) = _if(is_there, find, [none], [i32])
                    _ptx_st_shared_i32(blocks, place)

                _if(_compare("slt", thread, _int(_BATCH)), replace)

            def blend_32(first_slot: ir.Value, state: list[ir.Value]) -> list[ir.Value]:
                """Blend the Gaussians in 32 slots, the last one first."""
                living = _ptx_vote_ballot(state[0])

                def blend() -> list[ir.Value]:
                    # The Gaussians that reach the block of a lane, if one of its pixels lives
                    place = _smem_addr_u32(smem, arith.addi(first_slot, lane))
                    blocks = arith.shrui(_ptx_ld_shared_i32(place), arith.shli(warp, _int(1)))
                    found = []
                    for k, lanes in enumerate((0xFFFF, -0x10000)):
                        is_hit = _compare("ne", arith.andi(blocks, _int(1 << k)), none)
                        is_open = _compare("ne", arith.andi(living, _int(lanes)), none)
                        found.append(arith.select(is_open, _ptx_vote_ballot(is_hit), none))
                    left, right = found
                    bits = arith.select(_compare("slt", lane, _int(16)), left, right)
                    rows_at = _smem_addr_u32(smem, first_slot, 4)
                    _, *new = _while(
                        [i32, *types],
                        [bits, *state],
                        lambda bits, lives, *_: arith.andi(lives, _compare("ne", bits, none)),
                        lambda bits, *state: blend_next(rows_at, bits, *state),
                    )
                    return new

                return _if(_compare("ne", living, none), blend, state, types)

            def blend_next(
                rows_at: ir.Value, bits: ir.Value, lives: ir.Value, *old: ir.Value
            ) -> list[ir.Value]:
                """Blend the Gaussian of the highest bit, without branches."""
                *color, t = old
                slot = _ptx_bfind(bits)
                at = _smem_addr_u32(rows_at, slot, 4)
                mx, my, c0, c1 = _ptx_ld_shared_v4_f32(at, _SHAPES)
                c2, opacity, rg, b = _ptx_ld_shared_v4_f32(at, _COLORS)
                dx, dy = arith.subf(mx, px), arith.subf(my, py)
                exponent = math_d.fma(
                    dx,
                    math_d.fma(c0, dx, arith.mulf(c1, dy)),
                    arith.mulf(arith.mulf(c2, dy), dy),
                )
                alpha = arith.mulf(opacity, _ptx_ex2_approx(exponent))
                alpha = arith.minnumf(alpha, _float(MAX_ALPHA))
                is_seen = arith.andi(
                    _compare("OLE", exponent, zero),
                    _compare("OGE", alpha, _float(ALPHA_THRESHOLD)),
                )
                weight = arith.mulf(alpha, t)
                rest = arith.subf(t, weight)
                is_open = _compare("OGT", rest, _float(TRANSMITTANCE_THRESHOLD))
                is_blended = arith.andi(is_seen, is_open)
                rg, b = arith.bitcast(i32, rg), arith.bitcast(i32, b)
                own = _ptx_half2_get(rg, False), _ptx_half2_get(rg, True), _ptx_half2_get(b, False)
                color = [
                    arith.select(is_blended, math_d.fma(c, weight, x), x)
                    for c, x in zip(own, color, strict=True)
                ]
                return [
                    arith.xori(bits, _ptx_bit(slot)),
                    arith.select(is_seen, is_open, lives),
                    *color,
                    arith.select(is_blended, rest, t),
                ]

            types = [i1, *([f32] * 4)]
            empty = [is_inside, zero, zero, zero, _float(1.0)]

            def blend_list() -> list[ir.Value]:
                load(none, start)
                finish_loading(none)

                def batch(
                    first: ir.Value, slot: ir.Value, _: ir.Value, *state: ir.Value
                ) -> list[ir.Value]:
                    following = arith.addi(first, _int(_BATCH))
                    other = arith.xori(slot, _int(_BATCH))
                    has_more = _compare("slt", following, end)
                    _if(has_more, lambda: load(other, following))
                    new = list(state)
                    for k in range(0, _BATCH, 32):
                        new = blend_32(arith.addi(slot, _int(k)) if k else slot, new)
                    _if(has_more, lambda: finish_loading(other))
                    return [following, other, _ptx_bar_red_or_cta(new[0]), *new]

                return _while(
                    [i32, i32, i1, *types],
                    [start, none, _ptx_bar_red_or_cta(is_inside), *empty],
                    lambda first, _, lives, *__: arith.andi(_compare("slt", first, end), lives),
                    batch,
                )[3:]

            _, *color, t = _if(_compare("slt", start, end), blend_list, empty, types)

            def store_pixel() -> None:
                # Not from before the loop, where these numbers would need registers
                x, y = arith.fptosi(i32, px), arith.fptosi(i32, py)
                _mlir_store_pixel(out[0], ref.get("background"), x, y, color, t, size)

            def store_segment() -> list[ir.Value]:
                at = arith.addi(arith.shli(block, _int(8)), thread)
                at = arith.shli(arith.extsi(i64, at), arith.constant(i64, 2))
                _ptx_st_global_v4_f32(*color, t, out[1], at)
                return []

            if is_split:
                is_segment = _compare("slt", block, info(1))
                _if(is_segment, store_segment)
                _if(arith.xori(is_segment, arith.constant(i1, 1)), store_pixel)
            else:
                store_pixel()

        def task() -> None:
            """First come the segments, then the other lists from the longest to the shortest."""

            def segment() -> list[ir.Value]:
                at = arith.shli(arith.extsi(i64, block), arith.constant(i64, 2))
                return list(_ptx_ld_global_v4_i32(ref["segments"], at)[:3])

            def ordered() -> list[ir.Value]:
                at = arith.addi(info(0), arith.subi(block, info(1)))
                return whole_list(memref_d.load(ref["order"], [arith.index_cast(index, at)]))

            render(*_if(_compare("slt", block, info(1)), segment, ordered, [i32] * 3))

        if is_split:
            n_tasks = arith.subi(arith.addi(_int(n_tiles), info(1)), info(0))
            _if(_compare("slt", block, n_tasks), task)
        else:
            render(*whole_list(block))

    image = jax.ShapeDtypeStruct((width * height * 4,), jnp.dtype(dtype))
    partial = jax.ShapeDtypeStruct((_SPLIT_MAX_SEGMENTS * 256 * 4,), jnp.float32)
    images = mgpu_call(
        kernel,
        out_shape=(image, partial) if is_split else (image,),
        grid=(n_tiles + (_SPLIT_MAX_SEGMENTS if is_split else 0),),
        scratch_types=(plgpu.SMEM((_SMEM_BYTES // 4,), jnp.float32),),
        uninit_outputs=is_split,
        num_threads=2,
        pdl_wait=True,
        pdl_launch=is_split,
    )(*arrays.values())
    result = images[0]
    if is_split:
        result = _join_segments(*images, arrays["info"], tiles, background, size=size, tw=tw)
    return result.reshape(1, height, width, 4)


def _join_segments(
    image: Array,
    partial: Array,
    info: Array,
    tiles: Array,
    background: Array | None,
    *,
    size: tuple[int, int],
    tw: int,
) -> Array:
    """Blend the segments of the divided lists, and write their tiles into the image."""
    arrays = [info, tiles, partial, *(() if background is None else (background,))]
    n_ro = len(arrays)

    def kernel(*refs):
        @inline_mgpu(arg_types=(*((_REF_RO,) * n_ro), _REF_RW), return_type=())
        def _run(ctx, info, tiles, partial, *rest):
            del ctx
            *has_background, image = rest
            index, i32 = ir.IndexType.get(), _int(0).type
            i64, f32 = ir.IntegerType.get_signless(64), _float(0.0).type
            block = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            thread = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))

            def join() -> None:
                at = arith.shli(arith.extsi(i64, block), arith.constant(i64, 2))
                tile, first, count, _ = _ptx_ld_global_v4_i32(tiles, at)

                def add(k: ir.Value, *front: ir.Value) -> list[ir.Value]:
                    *color, t = front
                    at = arith.addi(arith.shli(arith.addi(first, k), _int(8)), thread)
                    at = arith.shli(arith.extsi(i64, at), arith.constant(i64, 2))
                    *behind, rest = _ptx_ld_global_v4_f32(partial, at)
                    is_open = _compare("OGT", t, _float(TRANSMITTANCE_THRESHOLD))
                    new = [math_d.fma(t, x, c) for x, c in zip(behind, color, strict=True)]
                    new.append(arith.mulf(t, rest))
                    new = [arith.select(is_open, a, b) for a, b in zip(new, front, strict=True)]
                    return [arith.addi(k, _int(1)), *new]

                _, *color, t = _while(
                    [i32, *([f32] * 4)],
                    [_int(0), *([_float(0.0)] * 3), _float(1.0)],
                    lambda k, *_: _compare("slt", k, count),
                    add,
                )
                px, py = _mlir_pixel_of_thread(tile, thread, tw)
                behind = has_background[0] if has_background else None
                _mlir_store_pixel(image, behind, px, py, color, t, size)

            n_lists = memref_d.load(info, [arith.constant(index, 0)])
            _if(_compare("slt", block, n_lists), join)

        # The image shares the memory of the argument before it.
        _run(*refs[:n_ro], refs[n_ro + 1])

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(image.shape, image.dtype),
        grid=(_SPLIT_MAX_TILES,),
        num_threads=2,
        input_output_aliases={n_ro: 0},
        pdl_wait=True,
    )(*arrays, image)
