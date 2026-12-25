# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Zero-unpack Pallas Mosaic GPU fused inference kernels for GaussianInferenceScene & Renderer.

Implements the three fused inference operators using native Pallas Mosaic GPU inline MLIR/PTX:
1. ``infer_proj_sh_pallas``: Planar FP32 means + packed FP16 (quat, scale, opacity) projection
   + frustum/opacity culling + native-format SH evaluation (RGB FP16, FP32 SH0-2, FP16 SH3,
   32B & 16B YCoCg bitstreams) with optional fused 32B AoS output packing.
2. ``infer_rasterize_macro16_pallas``: HiGS two-level ``16x16`` macro-tile -> ``4x(8x8)``
   sub-tile culling forward rasterizer (4 warps, 2 pixels/lane), supporting both FP16 RGBT
   and FP32 RGB+alpha outputs, and both double-buffered ``cp.async`` AoS and SoA paths.
3. ``infer_rasterize_rgbt_f16_pallas``: Forward-only 3DGS rasterizer writing
   ``[1, H, W, 4]`` float16 RGBT directly from registers via 64-bit vector stores.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    gpu as gpu_d,
    math as math_d,
    memref as memref_d,
    scf,
)

from ..constants import TRANSMITTANCE_THRESHOLD
from ._inference_common import (
    _CULL_EXTENT_ABS as _CULL_EXTENT_ABS,
    _CULL_EXTENT_REL as _CULL_EXTENT_REL,
    _CULL_Q_MAX as _CULL_Q_MAX,
    _CULL_SIGMA_ABS as _CULL_SIGMA_ABS,
    _CULL_SIGMA_REL as _CULL_SIGMA_REL,
    _LN2 as _LN2,
    _NEG_HALF_LOG2E as _NEG_HALF_LOG2E,
    _NEG_LOG2E as _NEG_LOG2E,
    _fmax as _fmax,
    _fmin as _fmin,
    _mlir_cull_limit_f16_safe as _mlir_cull_limit_f16_safe,
    _mlir_decode_ho_u as _mlir_decode_ho_u,
    _mlir_ellipse_min_sigma_le_pair_x as _mlir_ellipse_min_sigma_le_pair_x,
    _mlir_eval_pixel_step as _mlir_eval_pixel_step,
    _mlir_eval_sh_bases_0_to_3 as _mlir_eval_sh_bases_0_to_3,
    _mlir_reaches_rect as _mlir_reaches_rect,
    _mlir_tile_range as _mlir_tile_range,
    _ptx_half2_get as _ptx_half2_get,
    _ptx_half2_pack as _ptx_half2_pack,
    _ptx_ld_global_v2_f16_as_i32 as _ptx_ld_global_v2_f16_as_i32,
    _ptx_ld_global_v4_f16_as_i32 as _ptx_ld_global_v4_f16_as_i32,
    _ptx_st_global_u64_f16 as _ptx_st_global_u64_f16,
)
from ._inference_proj import infer_proj_sh_pallas as infer_proj_sh_pallas
from ._mgpu import mgpu_call, mgpu_program_id
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, _extract_splat
from ._ptx import (
    _ptx_bar_red_or_cta,
    _ptx_brev,
    _ptx_clz,
    _ptx_cp_async_16,
    _ptx_cp_async_16_u32,
    _ptx_cp_async_commit,
    _ptx_cp_async_wait_all,
    _ptx_ld_global_v4_f32,
    _ptx_ld_global_v4_i32,
    _ptx_ld_shared_f32,
    _ptx_ld_shared_i32,
    _ptx_ld_shared_v4_f32,
    _ptx_shfl_idx_i32,
    _ptx_st_global_v4_f32,
    _ptx_st_shared_i32,
    _ptx_vote_ballot,
    _smem_addr_u32,
    _smem_base_u32,
)
from ._worklist import (
    mgpu_build_tile_order_lpt,
    mgpu_build_tile_worklist_splitk,
    mgpu_planar_snake_2d,
)


def infer_rasterize_macro16_pallas(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    macro_offsets: Array,
    flatten_ids: Array,
    background: Array | None = None,
    *,
    pair_count: Array | None = None,
    output_rgbt_f16: bool = True,
    packed_aos: Array | None = None,
):
    """HiGS ``16x16`` macro-tile inference rasterizer (256-thread 4x4 half-warp)."""
    return _infer_rasterize_pallas_impl(
        means2d,
        conics,
        colors,
        opacities,
        image_width,
        image_height,
        16,
        macro_offsets,
        flatten_ids,
        background=background,
        pair_count=pair_count,
        packed_aos=packed_aos,
        output_rgbt_f16=output_rgbt_f16,
    )


_SPLITK_THRESH = 3072


_SPLITK_CHUNK = 2048


_SPLITK_KMAX = 4


_SPLITK_MAX_TILES = 128


_SPLITK_MAX_SLOTS = 256


def _infer_splitk_combine_pallas(
    sinfo_1d: Array,
    tmeta_1d: Array,
    partials_1d: Array,
    bg_1d: Array,
    out_bufs: tuple[Array, ...],
    *,
    width: int,
    height: int,
    tw: int,
    has_bg: bool,
    out_f16: bool,
    max_split_tiles: int,
):
    """Alpha-composite Split-K partial RGBT chunks in-place into final image buffer(s)."""
    n_ro = 4
    n_out = len(out_bufs)

    def kernel(*refs):
        in_refs = refs[:n_ro]
        out_refs = refs[n_ro + n_out : n_ro + 2 * n_out]
        bid_arg = mgpu_program_id(0)

        @plgpu.inline_mgpu(
            arg_types=(*((_REF_RO,) * n_ro), *((_REF_RW,) * n_out), plgpu.Layout.WG_SPLAT),
            return_type=(),
        )
        def _run_comb(ctx, *ir_args):
            del ctx
            sinfo_ir, tmeta_ir, part_ir, bg_ir = ir_args[:n_ro]
            outs_ir = ir_args[n_ro : n_ro + n_out]
            bid = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            n_stiles = memref_d.load(sinfo_ir, [arith.constant(idx_ty, 0)])
            if_act = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, bid, n_stiles))
            with ir.InsertionPoint(if_act.then_block):
                tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
                lane = arith.andi(tid_i32, arith.constant(i32, 31))
                warp = arith.shrui(tid_i32, arith.constant(i32, 5))
                c0_i32 = arith.constant(i32, 0)
                c1_i32 = arith.constant(i32, 1)
                c1_idx = arith.constant(idx_ty, 1)
                c2_idx = arith.constant(idx_ty, 2)
                c3_idx = arith.constant(idx_ty, 3)
                c0_f = arith.constant(f32, 0.0)
                c1_f = arith.constant(f32, 1.0)
                c_t_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))
                c_w_i32 = arith.constant(i32, width)
                c_h_i32 = arith.constant(i32, height)

                tm_off = arith.shli(arith.extsi(i64, bid), arith.constant(i64, 2))
                tile_id, base_slot, k_cnt, _ = _ptx_ld_global_v4_i32(tmeta_ir, tm_off)

                ty = arith.divui(tile_id, arith.constant(i32, tw))
                tx = arith.remui(tile_id, arith.constant(i32, tw))
                wx_base = arith.addi(
                    arith.muli(tx, arith.constant(i32, 16)),
                    arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8)),
                )
                wy_base = arith.addi(
                    arith.muli(ty, arith.constant(i32, 16)),
                    arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 4)),
                )
                half_lane = arith.andi(lane, arith.constant(i32, 15))
                right_half = arith.shrui(lane, arith.constant(i32, 4))
                px = arith.addi(
                    arith.addi(wx_base, arith.shli(right_half, arith.constant(i32, 2))),
                    arith.andi(half_lane, arith.constant(i32, 3)),
                )
                py = arith.addi(wy_base, arith.shrui(half_lane, arith.constant(i32, 2)))
                in_ep = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.slt, px, c_w_i32),
                    arith.cmpi(arith.CmpIPredicate.slt, py, c_h_i32),
                )
                if_ep = scf.IfOp(in_ep)
                with ir.InsertionPoint(if_ep.then_block):
                    acc_loop = scf.ForOp(c0_i32, k_cnt, c1_i32, [c0_f, c0_f, c0_f, c1_f])
                    with ir.InsertionPoint(acc_loop.body):
                        j = acc_loop.induction_variable
                        r_a, g_a, b_a, T_a = list(acc_loop.inner_iter_args)
                        slot_j = arith.addi(base_slot, j)
                        pix_off = arith.addi(arith.shli(slot_j, arith.constant(i32, 8)), tid_i32)
                        p_off = arith.shli(arith.extsi(i64, pix_off), arith.constant(i64, 2))
                        rj, gj, bj, Tj = _ptx_ld_global_v4_f32(part_ir, p_off)
                        alive = arith.cmpf(arith.CmpFPredicate.OGT, T_a, c_t_thr)
                        nr = arith.select(alive, math_d.fma(T_a, rj, r_a), r_a)
                        ng = arith.select(alive, math_d.fma(T_a, gj, g_a), g_a)
                        nb = arith.select(alive, math_d.fma(T_a, bj, b_a), b_a)
                        nT = arith.select(alive, arith.mulf(T_a, Tj), T_a)
                        scf.yield_([nr, ng, nb, nT])

                    r_o, g_o, b_o, T_o = list(acc_loop.results)
                    if has_bg:
                        bg0 = memref_d.load(bg_ir, [arith.constant(idx_ty, 0)])
                        bg1 = memref_d.load(bg_ir, [c1_idx])
                        bg2 = memref_d.load(bg_ir, [c2_idx])
                        rr = math_d.fma(T_o, bg0, r_o)
                        gg = math_d.fma(T_o, bg1, g_o)
                        bb = math_d.fma(T_o, bg2, b_o)
                    else:
                        rr, gg, bb = r_o, g_o, b_o
                    p_i32 = arith.addi(arith.muli(py, c_w_i32), px)
                    if out_f16:
                        p4_i64 = arith.muli(arith.extsi(i64, p_i32), arith.constant(i64, 4))
                        _ptx_st_global_u64_f16(
                            _ptx_half2_pack(rr, gg), _ptx_half2_pack(bb, T_o), outs_ir[0], p4_i64
                        )
                    else:
                        p_idx = arith.index_cast(idx_ty, p_i32)
                        p3_idx = arith.muli(p_idx, c3_idx)
                        memref_d.store(rr, outs_ir[0], [p3_idx])
                        memref_d.store(gg, outs_ir[0], [arith.addi(p3_idx, c1_idx)])
                        memref_d.store(bb, outs_ir[0], [arith.addi(p3_idx, c2_idx)])
                        memref_d.store(arith.subf(c1_f, T_o), outs_ir[1], [p_idx])
                    scf.yield_([])
                scf.yield_([])

        _run_comb(*in_refs, *out_refs, bid_arg)

    out_shapes = (
        jax.ShapeDtypeStruct(out_bufs[0].shape, out_bufs[0].dtype)
        if n_out == 1
        else tuple(jax.ShapeDtypeStruct(b.shape, b.dtype) for b in out_bufs)
    )
    return mgpu_call(
        kernel,
        out_shape=out_shapes,
        grid=(max_split_tiles,),
        num_threads=2,
        input_output_aliases={n_ro + i: i for i in range(n_out)},
        pdl_wait=True,
    )(sinfo_1d, tmeta_1d, partials_1d, bg_1d, *out_bufs)


def _infer_rasterize_pallas_impl(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    background: Array | None = None,
    *,
    pair_count: Array | None = None,
    packed_aos: Array | None = None,
    output_rgbt_f16: bool = True,
):
    """Unified forward-only 3DGS inference rasterizer (256-thread 4x4 half-warp for 16x16 tiles)."""
    width = int(image_width)
    height = int(image_height)
    ts = int(tile_size)
    if ts <= 0 or ts * ts > 256:
        raise ValueError(f"infer_rasterize_rgbt_f16_pallas supports tile_size^2 <= 256, got {ts}")
    th, tw = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_isects = int(flatten_ids.shape[0])
    out_f16 = bool(output_rgbt_f16)
    if width == 0 or height == 0 or th == 0 or tw == 0:
        if out_f16:
            return jnp.zeros((1, height, width, 4), dtype=jnp.float16)
        return (
            jnp.zeros((1, height, width, 3), dtype=jnp.float32),
            jnp.zeros((1, height, width, 1), dtype=jnp.float32),
        )

    n_gauss = int(packed_aos.size) // 8 if packed_aos is not None else int(opacities.size)
    use_aos = packed_aos is not None and n_gauss > 0
    has_bg = background is not None
    has_pc = pair_count is not None
    num_tiles = tw * th
    pixels = width * height
    pixels_per_tile = ts * ts
    is_tile16 = ts == 16
    num_threads = 2 if (is_tile16 or pixels_per_tile > 128) else 1

    off_1d = isect_offsets.astype(jnp.int32).reshape(-1)
    pc_1d = jnp.asarray(pair_count, dtype=jnp.int32).reshape(1) if has_pc else off_1d
    fid_1d = flatten_ids.astype(jnp.int32).reshape(-1) if n_isects > 0 else off_1d
    if use_aos:
        assert packed_aos is not None
        aos_1d = packed_aos.astype(jnp.float32).reshape(-1)
        m2d_1d = aos_1d
        con_1d = aos_1d
        col_1d = aos_1d
        opa_1d = aos_1d
        bg_1d = background.astype(jnp.float32).reshape(-1) if has_bg else aos_1d
    else:
        m2d_1d = (
            means2d.astype(jnp.float32).reshape(-1)
            if n_gauss > 0
            else jnp.zeros((2,), dtype=jnp.float32)
        )
        con_1d = (
            conics.astype(jnp.float32).reshape(-1)
            if n_gauss > 0
            else jnp.zeros((3,), dtype=jnp.float32)
        )
        col_1d = (
            colors.astype(jnp.float32).reshape(-1)
            if n_gauss > 0
            else jnp.zeros((3,), dtype=jnp.float32)
        )
        opa_1d = (
            opacities.astype(jnp.float32).reshape(-1)
            if n_gauss > 0
            else jnp.zeros((1,), dtype=jnp.float32)
        )
        aos_1d = opa_1d
        bg_1d = background.astype(jnp.float32).reshape(-1) if has_bg else opa_1d

    use_lpt = n_isects > 0 and num_tiles >= 64
    use_splitk = is_tile16 and use_lpt and _SPLITK_THRESH > 0
    if use_splitk:
        tord_1d, sinfo_1d, cdesc_1d, tmeta_1d = mgpu_build_tile_worklist_splitk(
            off_1d,
            pc_1d,
            th=th,
            tw=tw,
            n_isects=n_isects,
            has_pair_count=has_pc,
            split_thresh=_SPLITK_THRESH,
            chunk_size=_SPLITK_CHUNK,
            k_max=_SPLITK_KMAX,
            max_split_tiles=_SPLITK_MAX_TILES,
            max_split_slots=_SPLITK_MAX_SLOTS,
        )
    elif use_lpt:
        tord_1d = mgpu_build_tile_order_lpt(
            off_1d,
            pc_1d,
            n_imgs=1,
            th=th,
            tw=tw,
            n_isects=n_isects,
            has_pair_count=has_pc,
        )
        sinfo_1d = cdesc_1d = tmeta_1d = off_1d
    else:
        tord_1d = sinfo_1d = cdesc_1d = tmeta_1d = off_1d

    n_in = 12 if use_splitk else 10
    n_img_out = 1 if out_f16 else 2
    n_out = n_img_out + (1 if use_splitk else 0)
    if n_isects > 0:
        if is_tile16:
            if use_aos:
                # Single packed SMEM buffer holding:
                #   [0..511 B]:    s_gid  (128 x i32)
                #   [512..2559 B]: s_p0   (128 x 4 x f32: mx, my, c0, c1)
                #   [2560..4607 B]:s_p1   (128 x 4 x f32: c2, op, rg, b0)
                #   [4608..4611 B]:s_sk   (1 x i32 Split-K flag when use_splitk)
                # One base address frees 2 live SMEM-base regs and folds plane offsets
                # into ld.shared.v4 immediates, keeping <= 40 regs/thread (6 CTAs/SM).
                smem_f32_n = 128 + 2 * 64 * 4 + 2 * 64 * 4 + (4 if use_splitk else 0)
                scratch_types: tuple[object, ...] = (plgpu.SMEM((smem_f32_n,), jnp.float32),)
            else:
                scratch_types = (
                    plgpu.SMEM((64,), jnp.int32),
                    plgpu.SMEM((9 * 64,), jnp.float32),
                )
        else:
            if use_aos:
                scratch_types = (
                    plgpu.SMEM((2 * 32,), jnp.int32),
                    plgpu.SMEM((2 * 32 * 8,), jnp.float32),
                )
            else:
                scratch_types = (
                    plgpu.SMEM((64,), jnp.int32),
                    plgpu.SMEM((9 * 64,), jnp.float32),
                )
    else:
        scratch_types = ()

    def kernel(*k_refs):
        in_refs = k_refs[:n_in]
        out_refs = k_refs[n_in : n_in + n_out]
        smem_refs = k_refs[n_in + n_out :]
        if use_lpt:
            tile_arg = mgpu_program_id(0)
        else:
            ty_s, tx_s = mgpu_planar_snake_2d(mgpu_program_id(0), th, tw, tile_width=8)
            tile_arg = ty_s * jnp.int32(tw) + tx_s

        @plgpu.inline_mgpu(
            arg_types=(
                *((_REF_RO,) * n_in),
                *((_REF_WO,) * n_out),
                *((_REF_RW,) * len(smem_refs)),
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run(ctx, *ir_args):
            del ctx
            m2d_ir, con_ir, col_ir, opa_ir, aos_ir, off_ir, fid_ir, bg_ir, pc_ir, tord_ir = ir_args[
                :10
            ]
            sinfo_ir = ir_args[10] if use_splitk else None
            cdesc_ir = ir_args[11] if use_splitk else None
            outs_ir = ir_args[n_in : n_in + n_img_out]
            partials_ir = ir_args[n_in + n_img_out] if use_splitk else None
            smems_ir = ir_args[n_in + n_out : -1]
            idx_ty = ir.IndexType.get()
            raw_pid = _extract_splat(ir_args[-1])
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            c0_idx = arith.constant(idx_ty, 0)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c3_idx = arith.constant(idx_ty, 3)

            def _emit_tile_work(
                n_st_in: ir.Value | None = None, n_sl_in: ir.Value | None = None
            ) -> None:
                tid = gpu_d.thread_id(gpu_d.Dimension.x)
                tid_i32 = arith.index_cast(i32, tid)
                lane = arith.andi(tid_i32, arith.constant(i32, 31))
                warp = arith.shrui(tid_i32, arith.constant(i32, 5))

                c0_i1 = arith.constant(i1, 0)
                c0_i32 = arith.constant(i32, 0)
                c1_i32 = arith.constant(i32, 1)
                cm1_i32 = arith.constant(i32, -1)
                c0_f = arith.constant(f32, 0.0)
                c05_f = arith.constant(f32, 0.5)
                c1_f = arith.constant(f32, 1.0)

                if use_splitk:
                    assert sinfo_ir is not None and cdesc_ir is not None
                    assert n_st_in is not None and n_sl_in is not None
                    is_sk_w = arith.cmpi(arith.CmpIPredicate.slt, raw_pid, n_sl_in)
                    if is_tile16 and use_aos and n_isects > 0:
                        if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                        with ir.InsertionPoint(if_t0.then_block):
                            _ptx_st_shared_i32(
                                arith.extui(i32, is_sk_w), _smem_base_u32(smems_ir[0]), 4608
                            )
                            scf.yield_([])
                    if_sk = scf.IfOp(is_sk_w, [i32, i32, i32], has_else=True)
                    with ir.InsertionPoint(if_sk.then_block):
                        cd_off = arith.shli(arith.extsi(i64, raw_pid), arith.constant(i64, 2))
                        t_s, st_s, en_s, _ = _ptx_ld_global_v4_i32(cdesc_ir, cd_off)
                        scf.yield_([t_s, st_s, en_s])
                    with ir.InsertionPoint(if_sk.else_block):
                        tord_pos = arith.addi(n_st_in, arith.subi(raw_pid, n_sl_in))
                        t_n = memref_d.load(tord_ir, [arith.index_cast(idx_ty, tord_pos)])
                        st_n, en_n = _mlir_tile_range(
                            off_ir, pc_ir if has_pc else None, t_n, num_tiles, n_isects, has_pc
                        )
                        scf.yield_([t_n, st_n, en_n])
                    tile_id, start_sk, end_sk = (
                        if_sk.results[0],
                        if_sk.results[1],
                        if_sk.results[2],
                    )
                else:
                    tile_id = (
                        memref_d.load(tord_ir, [arith.index_cast(idx_ty, raw_pid)])
                        if use_lpt
                        else raw_pid
                    )
                    start_sk = end_sk = c0_i32

                ty = arith.divui(tile_id, arith.constant(i32, tw))
                tx = arith.remui(tile_id, arith.constant(i32, tw))

                if is_tile16:
                    wx_base = arith.addi(
                        arith.muli(tx, arith.constant(i32, 16)),
                        arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8)),
                    )
                    wy_base = arith.addi(
                        arith.muli(ty, arith.constant(i32, 16)),
                        arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 4)),
                    )
                    # 4x4 half-warp pixel layout: lanes 0..15 -> left 4x4, lanes 16..31 -> right 4x4
                    half_lane = arith.andi(lane, arith.constant(i32, 15))
                    right_half = arith.shrui(lane, arith.constant(i32, 4))
                    px = arith.addi(
                        arith.addi(wx_base, arith.shli(right_half, arith.constant(i32, 2))),
                        arith.andi(half_lane, arith.constant(i32, 3)),
                    )
                    py = arith.addi(wy_base, arith.shrui(half_lane, arith.constant(i32, 2)))
                    in_tile = arith.constant(i1, 1)
                else:
                    ly = arith.divui(tid_i32, arith.constant(i32, ts))
                    lx = arith.remui(tid_i32, arith.constant(i32, ts))
                    px = arith.addi(arith.muli(tx, arith.constant(i32, ts)), lx)
                    py = arith.addi(arith.muli(ty, arith.constant(i32, ts)), ly)
                    in_tile = arith.cmpi(
                        arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, pixels_per_tile)
                    )

                c_w_i32 = arith.constant(i32, width)
                c_h_i32 = arith.constant(i32, height)
                in_p = arith.andi(
                    in_tile,
                    arith.andi(
                        arith.cmpi(arith.CmpIPredicate.slt, px, c_w_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, py, c_h_i32),
                    ),
                )
                px_f = arith.addf(arith.sitofp(f32, px), c05_f)
                py_f = arith.addf(arith.sitofp(f32, py), c05_f)

                ep_tys = [f32, f32, f32, f32]  # r, g, b, T
                st_tys = [i1, f32, f32, f32, f32]  # alive, r, g, b, T

                if n_isects > 0:
                    if use_splitk:
                        start, end = start_sk, end_sk
                    else:
                        start, end = _mlir_tile_range(
                            off_ir, pc_ir if has_pc else None, tile_id, num_tiles, n_isects, has_pc
                        )
                    has_work = arith.cmpi(arith.CmpIPredicate.slt, start, end)

                    if_work = scf.IfOp(has_work, ep_tys, has_else=True)
                    with ir.InsertionPoint(if_work.then_block):
                        if is_tile16:
                            c64_i32 = arith.constant(i32, 64)
                            if use_aos:
                                b_smem16 = _smem_base_u32(smems_ir[0])
                                c2_i32_16 = arith.constant(i32, 2)
                                c_p0_off = arith.constant(i32, 512)
                                c_p1_off = arith.constant(i32, 2560)

                                def _issue_aos64(buf_off: ir.Value, b_start: ir.Value) -> None:
                                    tid_ld = arith.index_cast(
                                        i32, gpu_d.thread_id(gpu_d.Dimension.x)
                                    )
                                    warp_ld = arith.shrui(tid_ld, arith.constant(i32, 5))
                                    lane_ld = arith.andi(tid_ld, arith.constant(i32, 31))
                                    # Warps 0..3 load 64 Gaussians into split 16B SMEM planes.
                                    if_w4 = scf.IfOp(
                                        arith.cmpi(
                                            arith.CmpIPredicate.slt,
                                            warp_ld,
                                            arith.constant(i32, 4),
                                        )
                                    )
                                    with ir.InsertionPoint(if_w4.then_block):
                                        half_w = arith.shrui(warp_ld, c1_i32)
                                        vec_w = arith.andi(warp_ld, c1_i32)
                                        is_v0 = arith.cmpi(arith.CmpIPredicate.eq, vec_w, c0_i32)
                                        vec4 = arith.shli(vec_w, c2_i32_16)
                                        local_k = arith.addi(
                                            arith.shli(half_w, arith.constant(i32, 5)), lane_ld
                                        )
                                        g_pos = arith.addi(b_start, local_k)
                                        p_valid = arith.cmpi(arith.CmpIPredicate.slt, g_pos, end)
                                        if_pv = scf.IfOp(p_valid, [i32], has_else=True)
                                        with ir.InsertionPoint(if_pv.then_block):
                                            scf.yield_(
                                                [
                                                    memref_d.load(
                                                        fid_ir, [arith.index_cast(idx_ty, g_pos)]
                                                    )
                                                ]
                                            )
                                        with ir.InsertionPoint(if_pv.else_block):
                                            scf.yield_([cm1_i32])
                                        p_gid = if_pv.results[0]
                                        s_slot_i32 = arith.addi(buf_off, local_k)
                                        if_v0 = scf.IfOp(is_v0)
                                        with ir.InsertionPoint(if_v0.then_block):
                                            _ptx_st_shared_i32(
                                                p_gid, _smem_addr_u32(b_smem16, s_slot_i32, 2)
                                            )
                                            scf.yield_([])
                                        if_pg = scf.IfOp(
                                            arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32)
                                        )
                                        with ir.InsertionPoint(if_pg.then_block):
                                            s_off_i32 = arith.shli(s_slot_i32, c2_i32_16)
                                            plane_b = arith.select(is_v0, c_p0_off, c_p1_off)
                                            dst_addr = arith.addi(
                                                _smem_addr_u32(b_smem16, s_off_i32, 2), plane_b
                                            )
                                            g_off = arith.addi(
                                                arith.muli(
                                                    arith.extsi(i64, p_gid), arith.constant(i64, 8)
                                                ),
                                                arith.extsi(i64, vec4),
                                            )
                                            _ptx_cp_async_16_u32(dst_addr, aos_ir, g_off)
                                            scf.yield_([])
                                        scf.yield_([])
                                    _ptx_cp_async_commit()

                                _issue_aos64(c0_i32, start)
                                _ptx_cp_async_wait_all()
                                init_any = _ptx_bar_red_or_cta(in_p)

                                outer_tys = [i32, i32, i1, *st_tys]
                                outer_init = [start, c0_i32, init_any, in_p, c0_f, c0_f, c0_f, c1_f]
                            else:
                                s_gid_ir, s_attr_ir = smems_ir[0], smems_ir[1]
                                init_any = _ptx_bar_red_or_cta(in_p)
                                outer_tys = [i32, i1, *st_tys]
                                outer_init = [start, init_any, in_p, c0_f, c0_f, c0_f, c1_f]

                            w_loop = scf.WhileOp(outer_tys, outer_init)
                            w_before = w_loop.before.blocks.append(*outer_tys)
                            with ir.InsertionPoint(w_before):
                                any_b = w_before.arguments[2 if use_aos else 1]
                                scf.condition(
                                    arith.andi(
                                        arith.cmpi(
                                            arith.CmpIPredicate.slt, w_before.arguments[0], end
                                        ),
                                        any_b,
                                    ),
                                    list(w_before.arguments),
                                )
                            w_after = w_loop.after.blocks.append(*outer_tys)
                            with ir.InsertionPoint(w_after):
                                b_start = w_after.arguments[0]
                                cur_off_i32 = w_after.arguments[1] if use_aos else c0_i32
                                s_base = 3 if use_aos else 2
                                cur_st = list(w_after.arguments[s_base:])
                                next_start = arith.addi(b_start, c64_i32)

                                if use_aos:
                                    if_hn = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.slt, next_start, end)
                                    )
                                    with ir.InsertionPoint(if_hn.then_block):
                                        _issue_aos64(arith.xori(cur_off_i32, c64_i32), next_start)
                                        scf.yield_([])
                                else:
                                    k_off = arith.andi(tid_i32, arith.constant(i32, 63))
                                    k_off_idx = arith.index_cast(idx_ty, k_off)
                                    grp = arith.shrui(tid_i32, arith.constant(i32, 6))
                                    g_pos = arith.addi(b_start, k_off)
                                    p_valid = arith.cmpi(arith.CmpIPredicate.slt, g_pos, end)
                                    if_pv = scf.IfOp(p_valid, [i32], has_else=True)
                                    with ir.InsertionPoint(if_pv.then_block):
                                        scf.yield_(
                                            [
                                                memref_d.load(
                                                    fid_ir, [arith.index_cast(idx_ty, g_pos)]
                                                )
                                            ]
                                        )
                                    with ir.InsertionPoint(if_pv.else_block):
                                        scf.yield_([cm1_i32])
                                    p_gid = if_pv.results[0]
                                    p_gid_ok = arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32)
                                    p_gid_idx = arith.index_cast(idx_ty, p_gid)

                                    def _st_row16(row: int, val: ir.Value) -> None:
                                        s_o = (
                                            k_off_idx
                                            if row == 0
                                            else arith.addi(
                                                arith.constant(idx_ty, row * 64), k_off_idx
                                            )
                                        )
                                        memref_d.store(val, s_attr_ir, [s_o])

                                    if_g0 = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.eq, grp, c0_i32)
                                    )
                                    with ir.InsertionPoint(if_g0.then_block):
                                        memref_d.store(p_gid, s_gid_ir, [k_off_idx])
                                        if_l0 = scf.IfOp(p_gid_ok, [f32] * 3, has_else=True)
                                        with ir.InsertionPoint(if_l0.then_block):
                                            g2 = arith.muli(p_gid_idx, c2_idx)
                                            g3 = arith.muli(p_gid_idx, c3_idx)
                                            scf.yield_(
                                                [
                                                    memref_d.load(m2d_ir, [g2]),
                                                    memref_d.load(m2d_ir, [arith.addi(g2, c1_idx)]),
                                                    memref_d.load(con_ir, [g3]),
                                                ]
                                            )
                                        with ir.InsertionPoint(if_l0.else_block):
                                            scf.yield_([c0_f] * 3)
                                        for r_i in range(3):
                                            _st_row16(r_i, if_l0.results[r_i])
                                        scf.yield_([])

                                    if_g1 = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.eq, grp, c1_i32)
                                    )
                                    with ir.InsertionPoint(if_g1.then_block):
                                        if_l1 = scf.IfOp(p_gid_ok, [f32] * 3, has_else=True)
                                        with ir.InsertionPoint(if_l1.then_block):
                                            g3 = arith.muli(p_gid_idx, c3_idx)
                                            scf.yield_(
                                                [
                                                    memref_d.load(con_ir, [arith.addi(g3, c1_idx)]),
                                                    memref_d.load(con_ir, [arith.addi(g3, c2_idx)]),
                                                    memref_d.load(opa_ir, [p_gid_idx]),
                                                ]
                                            )
                                        with ir.InsertionPoint(if_l1.else_block):
                                            scf.yield_([c0_f] * 3)
                                        for r_i in range(3):
                                            _st_row16(3 + r_i, if_l1.results[r_i])
                                        scf.yield_([])

                                    if_g2 = scf.IfOp(
                                        arith.cmpi(
                                            arith.CmpIPredicate.eq, grp, arith.constant(i32, 2)
                                        )
                                    )
                                    with ir.InsertionPoint(if_g2.then_block):
                                        if_l2 = scf.IfOp(p_gid_ok, [f32] * 2, has_else=True)
                                        with ir.InsertionPoint(if_l2.then_block):
                                            g3 = arith.muli(p_gid_idx, c3_idx)
                                            scf.yield_(
                                                [
                                                    memref_d.load(col_ir, [g3]),
                                                    memref_d.load(col_ir, [arith.addi(g3, c1_idx)]),
                                                ]
                                            )
                                        with ir.InsertionPoint(if_l2.else_block):
                                            scf.yield_([c0_f] * 2)
                                        _st_row16(6, if_l2.results[0])
                                        _st_row16(7, if_l2.results[1])
                                        scf.yield_([])

                                    if_g3 = scf.IfOp(
                                        arith.cmpi(
                                            arith.CmpIPredicate.eq, grp, arith.constant(i32, 3)
                                        )
                                    )
                                    with ir.InsertionPoint(if_g3.then_block):
                                        if_l3 = scf.IfOp(p_gid_ok, [f32], has_else=True)
                                        with ir.InsertionPoint(if_l3.then_block):
                                            g3 = arith.muli(p_gid_idx, c3_idx)
                                            scf.yield_(
                                                [memref_d.load(col_ir, [arith.addi(g3, c2_idx)])]
                                            )
                                        with ir.InsertionPoint(if_l3.else_block):
                                            scf.yield_([c0_f])
                                        _st_row16(8, if_l3.results[0])
                                        scf.yield_([])
                                    gpu_d.barrier()

                                for half_i in range(2):
                                    h_off_i32 = arith.constant(i32, half_i * 32)
                                    h_off_idx = arith.constant(idx_ty, half_i * 32)
                                    alive_bal = _ptx_vote_ballot(cur_st[0])
                                    if_wa = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.ne, alive_bal, c0_i32),
                                        st_tys,
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_wa.then_block):
                                        # Reconstruct warp box center from lane 0's (px_f, py_f)
                                        # to free 2 live registers across w_loop and k_loop.
                                        w_cx = arith.addf(
                                            arith.bitcast(
                                                f32,
                                                _ptx_shfl_idx_i32(arith.bitcast(i32, px_f), c0_i32),
                                            ),
                                            arith.constant(f32, 3.5),
                                        )
                                        w_cy = arith.addf(
                                            arith.bitcast(
                                                f32,
                                                _ptx_shfl_idx_i32(arith.bitcast(i32, py_f), c0_i32),
                                            ),
                                            arith.constant(f32, 1.5),
                                        )
                                        lane_wa = arith.andi(
                                            arith.index_cast(
                                                i32, gpu_d.thread_id(gpu_d.Dimension.x)
                                            ),
                                            arith.constant(i32, 31),
                                        )
                                        kl_i32 = (
                                            lane_wa
                                            if half_i == 0
                                            else arith.addi(h_off_i32, lane_wa)
                                        )
                                        kl_idx = (
                                            arith.index_cast(idx_ty, lane_wa)
                                            if half_i == 0
                                            else arith.addi(
                                                h_off_idx, arith.index_cast(idx_ty, lane_wa)
                                            )
                                        )
                                        if use_aos:
                                            slot_l_i32 = arith.addi(cur_off_i32, kl_i32)
                                            g_l = _ptx_ld_shared_i32(
                                                _smem_addr_u32(b_smem16, slot_l_i32, 2)
                                            )
                                        else:
                                            g_l = memref_d.load(s_gid_ir, [kl_idx])
                                        if_ns = scf.IfOp(
                                            arith.cmpi(arith.CmpIPredicate.sge, g_l, c0_i32),
                                            [i1, i1],
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_ns.then_block):
                                            if use_aos:
                                                s_off_l = arith.shli(slot_l_i32, c2_i32_16)
                                                addr_l = _smem_addr_u32(b_smem16, s_off_l, 2)
                                                mx_l, my_l, c0_l, c1_l = _ptx_ld_shared_v4_f32(
                                                    addr_l, 512
                                                )
                                                c2_l = _ptx_ld_shared_f32(addr_l, 2560)
                                                b0_u = _ptx_ld_shared_i32(addr_l, 2572)
                                                lim_l = _ptx_half2_get(b0_u, True)
                                                rl_l, rr_l = _mlir_ellipse_min_sigma_le_pair_x(
                                                    mx_l,
                                                    my_l,
                                                    c0_l,
                                                    c1_l,
                                                    c2_l,
                                                    None,
                                                    w_cx,
                                                    w_cy,
                                                    1.5,
                                                    1.5,
                                                    limit_override=lim_l,
                                                    scaled_conic=True,
                                                )
                                            else:
                                                mx_l = memref_d.load(s_attr_ir, [kl_idx])
                                                my_l = memref_d.load(
                                                    s_attr_ir,
                                                    [
                                                        arith.addi(
                                                            arith.constant(idx_ty, 64), kl_idx
                                                        )
                                                    ],
                                                )
                                                c0_l = memref_d.load(
                                                    s_attr_ir,
                                                    [
                                                        arith.addi(
                                                            arith.constant(idx_ty, 128), kl_idx
                                                        )
                                                    ],
                                                )
                                                c1_l = memref_d.load(
                                                    s_attr_ir,
                                                    [
                                                        arith.addi(
                                                            arith.constant(idx_ty, 192), kl_idx
                                                        )
                                                    ],
                                                )
                                                c2_l = memref_d.load(
                                                    s_attr_ir,
                                                    [
                                                        arith.addi(
                                                            arith.constant(idx_ty, 256), kl_idx
                                                        )
                                                    ],
                                                )
                                                op_l = memref_d.load(
                                                    s_attr_ir,
                                                    [
                                                        arith.addi(
                                                            arith.constant(idx_ty, 320), kl_idx
                                                        )
                                                    ],
                                                )
                                                rl_l, rr_l = _mlir_ellipse_min_sigma_le_pair_x(
                                                    mx_l,
                                                    my_l,
                                                    c0_l,
                                                    c1_l,
                                                    c2_l,
                                                    op_l,
                                                    w_cx,
                                                    w_cy,
                                                    1.5,
                                                    1.5,
                                                )
                                            scf.yield_([rl_l, rr_l])
                                        with ir.InsertionPoint(if_ns.else_block):
                                            scf.yield_([c0_i1, c0_i1])

                                        alive_bal2 = _ptx_vote_ballot(cur_st[0])
                                        alive_l = arith.cmpi(
                                            arith.CmpIPredicate.ne,
                                            arith.andi(alive_bal2, arith.constant(i32, 0xFFFF)),
                                            c0_i32,
                                        )
                                        alive_r = arith.cmpi(
                                            arith.CmpIPredicate.ne,
                                            arith.shrui(alive_bal2, arith.constant(i32, 16)),
                                            c0_i32,
                                        )
                                        mask_l = arith.select(
                                            alive_l, _ptx_vote_ballot(if_ns.results[0]), c0_i32
                                        )
                                        mask_r = arith.select(
                                            alive_r, _ptx_vote_ballot(if_ns.results[1]), c0_i32
                                        )
                                        lane_hit = arith.andi(
                                            arith.index_cast(
                                                i32, gpu_d.thread_id(gpu_d.Dimension.x)
                                            ),
                                            arith.constant(i32, 31),
                                        )
                                        hit_mask = arith.select(
                                            arith.cmpi(
                                                arith.CmpIPredicate.sge,
                                                lane_hit,
                                                arith.constant(i32, 16),
                                            ),
                                            mask_r,
                                            mask_l,
                                        )

                                        k_tys = [i32, *st_tys]
                                        k_loop = scf.WhileOp(k_tys, [hit_mask, *cur_st])
                                        k_before = k_loop.before.blocks.append(*k_tys)
                                        with ir.InsertionPoint(k_before):
                                            scf.condition(
                                                arith.andi(
                                                    k_before.arguments[1],
                                                    arith.cmpi(
                                                        arith.CmpIPredicate.ne,
                                                        k_before.arguments[0],
                                                        c0_i32,
                                                    ),
                                                ),
                                                list(k_before.arguments),
                                            )
                                        k_after = k_loop.after.blocks.append(*k_tys)
                                        with ir.InsertionPoint(k_after):
                                            rem = k_after.arguments[0]
                                            k_rel = _ptx_clz(_ptx_brev(rem))
                                            next_rem = arith.andi(rem, arith.subi(rem, c1_i32))
                                            k_i32 = (
                                                k_rel
                                                if half_i == 0
                                                else arith.addi(h_off_i32, k_rel)
                                            )
                                            k_idx = arith.index_cast(idx_ty, k_i32)
                                            _al, r_v, g_v, b_v, T_v = list(k_after.arguments[1:])
                                            if use_aos:
                                                s_off_k = arith.shli(
                                                    arith.addi(cur_off_i32, k_i32), c2_i32_16
                                                )
                                                addr_k = _smem_addr_u32(b_smem16, s_off_k, 2)
                                                mx_k, my_k, c0_k, c1_k = _ptx_ld_shared_v4_f32(
                                                    addr_k, 512
                                                )
                                                c2_k, op_k, rg_f, b0_f = _ptx_ld_shared_v4_f32(
                                                    addr_k, 2560
                                                )

                                                def _ld_rgb16():
                                                    rg_u = arith.bitcast(i32, rg_f)
                                                    b0_u = arith.bitcast(i32, b0_f)
                                                    return (
                                                        _ptx_half2_get(rg_u, False),
                                                        _ptx_half2_get(rg_u, True),
                                                        _ptx_half2_get(b0_u, False),
                                                    )
                                            else:
                                                mx_k = memref_d.load(s_attr_ir, [k_idx])
                                                my_k = memref_d.load(
                                                    s_attr_ir,
                                                    [arith.addi(arith.constant(idx_ty, 64), k_idx)],
                                                )
                                                c0_k = memref_d.load(
                                                    s_attr_ir,
                                                    [
                                                        arith.addi(
                                                            arith.constant(idx_ty, 128), k_idx
                                                        )
                                                    ],
                                                )
                                                c1_k = memref_d.load(
                                                    s_attr_ir,
                                                    [
                                                        arith.addi(
                                                            arith.constant(idx_ty, 192), k_idx
                                                        )
                                                    ],
                                                )
                                                c2_k = memref_d.load(
                                                    s_attr_ir,
                                                    [
                                                        arith.addi(
                                                            arith.constant(idx_ty, 256), k_idx
                                                        )
                                                    ],
                                                )
                                                op_k = memref_d.load(
                                                    s_attr_ir,
                                                    [
                                                        arith.addi(
                                                            arith.constant(idx_ty, 320), k_idx
                                                        )
                                                    ],
                                                )

                                                def _ld_rgb16():
                                                    return (
                                                        memref_d.load(
                                                            s_attr_ir,
                                                            [
                                                                arith.addi(
                                                                    arith.constant(idx_ty, 384),
                                                                    k_idx,
                                                                )
                                                            ],
                                                        ),
                                                        memref_d.load(
                                                            s_attr_ir,
                                                            [
                                                                arith.addi(
                                                                    arith.constant(idx_ty, 448),
                                                                    k_idx,
                                                                )
                                                            ],
                                                        ),
                                                        memref_d.load(
                                                            s_attr_ir,
                                                            [
                                                                arith.addi(
                                                                    arith.constant(idx_ty, 512),
                                                                    k_idx,
                                                                )
                                                            ],
                                                        ),
                                                    )

                                            dx = arith.subf(mx_k, px_f)
                                            dy = arith.subf(my_k, py_f)
                                            if use_aos:
                                                e_raw = math_d.fma(
                                                    dx,
                                                    math_d.fma(c0_k, dx, arith.mulf(c1_k, dy)),
                                                    arith.mulf(arith.mulf(c2_k, dy), dy),
                                                )
                                                n_st = _mlir_eval_pixel_step(
                                                    arith.constant(i1, 1),
                                                    r_v,
                                                    g_v,
                                                    b_v,
                                                    T_v,
                                                    e_raw,
                                                    op_k,
                                                    _ld_rgb16,
                                                    use_f16=False,
                                                    prescaled_e=True,
                                                    alive_always_true=True,
                                                )
                                            else:
                                                q_diag = math_d.fma(
                                                    c0_k,
                                                    arith.mulf(dx, dx),
                                                    arith.mulf(c2_k, arith.mulf(dy, dy)),
                                                )
                                                sig = math_d.fma(
                                                    c1_k,
                                                    arith.mulf(dx, dy),
                                                    arith.mulf(c05_f, q_diag),
                                                )
                                                n_st = _mlir_eval_pixel_step(
                                                    arith.constant(i1, 1),
                                                    r_v,
                                                    g_v,
                                                    b_v,
                                                    T_v,
                                                    sig,
                                                    op_k,
                                                    _ld_rgb16,
                                                    use_f16=False,
                                                    alive_always_true=True,
                                                )
                                            scf.yield_([next_rem, *n_st])

                                        scf.yield_(list(k_loop.results[1:]))
                                    with ir.InsertionPoint(if_wa.else_block):
                                        scf.yield_(cur_st)
                                    cur_st = list(if_wa.results)

                                if use_aos:
                                    if_wait = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.slt, next_start, end)
                                    )
                                    with ir.InsertionPoint(if_wait.then_block):
                                        _ptx_cp_async_wait_all()
                                        scf.yield_([])
                                    next_any = _ptx_bar_red_or_cta(cur_st[0])
                                    scf.yield_(
                                        [
                                            next_start,
                                            arith.xori(cur_off_i32, c64_i32),
                                            next_any,
                                            *cur_st,
                                        ]
                                    )
                                else:
                                    next_any = _ptx_bar_red_or_cta(cur_st[0])
                                    scf.yield_([next_start, next_any, *cur_st])

                            scf.yield_(list(w_loop.results[4 if use_aos else 3 :]))
                        else:
                            # Generic tile_size != 16 (e.g. tile_size == 8 or 4)
                            if use_aos:
                                s_gid_ir, s_aos_ir = smems_ir[0], smems_ir[1]
                                c32_i32 = arith.constant(i32, 32)
                                warp_idx = arith.index_cast(idx_ty, warp)

                                def _issue_aos32(buf_slot: ir.Value, b_start: ir.Value) -> None:
                                    buf_off = arith.muli(buf_slot, c32_i32)
                                    if_w2 = scf.IfOp(
                                        arith.cmpi(
                                            arith.CmpIPredicate.slt, warp, arith.constant(i32, 2)
                                        )
                                    )
                                    with ir.InsertionPoint(if_w2.then_block):
                                        g_pos = arith.addi(b_start, lane)
                                        p_valid = arith.cmpi(arith.CmpIPredicate.slt, g_pos, end)
                                        if_pv = scf.IfOp(p_valid, [i32], has_else=True)
                                        with ir.InsertionPoint(if_pv.then_block):
                                            scf.yield_(
                                                [
                                                    memref_d.load(
                                                        fid_ir, [arith.index_cast(idx_ty, g_pos)]
                                                    )
                                                ]
                                            )
                                        with ir.InsertionPoint(if_pv.else_block):
                                            scf.yield_([cm1_i32])
                                        p_gid = if_pv.results[0]
                                        s_slot = arith.index_cast(idx_ty, arith.addi(buf_off, lane))
                                        if_w0 = scf.IfOp(
                                            arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32)
                                        )
                                        with ir.InsertionPoint(if_w0.then_block):
                                            memref_d.store(p_gid, s_gid_ir, [s_slot])
                                            scf.yield_([])
                                        if_pg = scf.IfOp(
                                            arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32)
                                        )
                                        with ir.InsertionPoint(if_pg.then_block):
                                            s_off = arith.addi(
                                                arith.muli(s_slot, arith.constant(idx_ty, 8)),
                                                arith.muli(warp_idx, arith.constant(idx_ty, 4)),
                                            )
                                            g_off = arith.addi(
                                                arith.muli(
                                                    arith.extsi(i64, p_gid), arith.constant(i64, 8)
                                                ),
                                                arith.muli(
                                                    arith.extsi(i64, warp), arith.constant(i64, 4)
                                                ),
                                            )
                                            _ptx_cp_async_16(s_aos_ir, s_off, aos_ir, g_off)
                                            scf.yield_([])
                                        scf.yield_([])
                                    _ptx_cp_async_commit()

                                _issue_aos32(c0_i32, start)
                                _ptx_cp_async_wait_all()
                                init_any = _ptx_bar_red_or_cta(in_p)

                                outer_tys = [i32, i32, i1, *st_tys]
                                outer_init = [start, c0_i32, init_any, in_p, c0_f, c0_f, c0_f, c1_f]
                                w_loop = scf.WhileOp(outer_tys, outer_init)
                                w_before = w_loop.before.blocks.append(*outer_tys)
                                with ir.InsertionPoint(w_before):
                                    scf.condition(
                                        arith.andi(
                                            arith.cmpi(
                                                arith.CmpIPredicate.slt, w_before.arguments[0], end
                                            ),
                                            w_before.arguments[2],
                                        ),
                                        list(w_before.arguments),
                                    )
                                w_after = w_loop.after.blocks.append(*outer_tys)
                                with ir.InsertionPoint(w_after):
                                    b_start = w_after.arguments[0]
                                    cur_buf = w_after.arguments[1]
                                    cur_st = list(w_after.arguments[3:])
                                    nxt_buf = arith.subi(c1_i32, cur_buf)
                                    next_start = arith.addi(b_start, c32_i32)
                                    has_next = arith.cmpi(arith.CmpIPredicate.slt, next_start, end)
                                    if_hn = scf.IfOp(has_next)
                                    with ir.InsertionPoint(if_hn.then_block):
                                        _issue_aos32(nxt_buf, next_start)
                                        scf.yield_([])
                                    cur_off_idx = arith.index_cast(
                                        idx_ty, arith.muli(cur_buf, c32_i32)
                                    )
                                    rem_elems = arith.subi(end, b_start)
                                    batch_len = arith.select(
                                        arith.cmpi(arith.CmpIPredicate.slt, rem_elems, c32_i32),
                                        rem_elems,
                                        c32_i32,
                                    )

                                    t_tys = [i32, *st_tys]
                                    t_loop = scf.WhileOp(t_tys, [c0_i32, *cur_st])
                                    t_before = t_loop.before.blocks.append(*t_tys)
                                    with ir.InsertionPoint(t_before):
                                        scf.condition(
                                            arith.andi(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.slt,
                                                    t_before.arguments[0],
                                                    batch_len,
                                                ),
                                                t_before.arguments[1],
                                            ),
                                            list(t_before.arguments),
                                        )
                                    t_after = t_loop.after.blocks.append(*t_tys)
                                    with ir.InsertionPoint(t_after):
                                        t_i = t_after.arguments[0]
                                        al, r_v, g_v, b_v, T_v = list(t_after.arguments[1:])
                                        slot = arith.addi(
                                            cur_off_idx, arith.index_cast(idx_ty, t_i)
                                        )
                                        gid_v = memref_d.load(s_gid_ir, [slot])
                                        if_ok = scf.IfOp(
                                            arith.cmpi(arith.CmpIPredicate.sge, gid_v, c0_i32),
                                            st_tys,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_ok.then_block):
                                            sb = arith.muli(slot, arith.constant(idx_ty, 8))
                                            mx_k = memref_d.load(s_aos_ir, [sb])
                                            my_k = memref_d.load(s_aos_ir, [arith.addi(sb, c1_idx)])
                                            c0_k = memref_d.load(s_aos_ir, [arith.addi(sb, c2_idx)])
                                            c1_k = memref_d.load(s_aos_ir, [arith.addi(sb, c3_idx)])
                                            c2_k = memref_d.load(
                                                s_aos_ir,
                                                [arith.addi(sb, arith.constant(idx_ty, 4))],
                                            )
                                            op_k = memref_d.load(
                                                s_aos_ir,
                                                [arith.addi(sb, arith.constant(idx_ty, 5))],
                                            )

                                            def _ld_aos_g():
                                                rg_u = arith.bitcast(
                                                    i32,
                                                    memref_d.load(
                                                        s_aos_ir,
                                                        [arith.addi(sb, arith.constant(idx_ty, 6))],
                                                    ),
                                                )
                                                b0_u = arith.bitcast(
                                                    i32,
                                                    memref_d.load(
                                                        s_aos_ir,
                                                        [arith.addi(sb, arith.constant(idx_ty, 7))],
                                                    ),
                                                )
                                                return (
                                                    _ptx_half2_get(rg_u, False),
                                                    _ptx_half2_get(rg_u, True),
                                                    _ptx_half2_get(b0_u, False),
                                                )

                                            dx = arith.subf(mx_k, px_f)
                                            dy = arith.subf(my_k, py_f)
                                            e_raw = math_d.fma(
                                                dx,
                                                math_d.fma(c0_k, dx, arith.mulf(c1_k, dy)),
                                                arith.mulf(arith.mulf(c2_k, dy), dy),
                                            )
                                            scf.yield_(
                                                _mlir_eval_pixel_step(
                                                    al,
                                                    r_v,
                                                    g_v,
                                                    b_v,
                                                    T_v,
                                                    e_raw,
                                                    op_k,
                                                    _ld_aos_g,
                                                    prescaled_e=True,
                                                )
                                            )
                                        with ir.InsertionPoint(if_ok.else_block):
                                            scf.yield_([c0_i1, r_v, g_v, b_v, T_v])
                                        scf.yield_([arith.addi(t_i, c1_i32), *list(if_ok.results)])

                                    n_st = list(t_loop.results[1:])
                                    if_wait = scf.IfOp(has_next)
                                    with ir.InsertionPoint(if_wait.then_block):
                                        _ptx_cp_async_wait_all()
                                        scf.yield_([])
                                    next_any = _ptx_bar_red_or_cta(n_st[0])
                                    scf.yield_([next_start, nxt_buf, next_any, *n_st])

                                scf.yield_(list(w_loop.results[4:]))
                            else:
                                s_gid_ir, s_attr_ir = smems_ir[0], smems_ir[1]
                                c64_i32 = arith.constant(i32, 64)
                                init_any = _ptx_bar_red_or_cta(in_p)

                                outer_tys = [i32, i1, *st_tys]
                                outer_init = [start, init_any, in_p, c0_f, c0_f, c0_f, c1_f]
                                w_loop = scf.WhileOp(outer_tys, outer_init)
                                w_before = w_loop.before.blocks.append(*outer_tys)
                                with ir.InsertionPoint(w_before):
                                    scf.condition(
                                        arith.andi(
                                            arith.cmpi(
                                                arith.CmpIPredicate.slt, w_before.arguments[0], end
                                            ),
                                            w_before.arguments[1],
                                        ),
                                        list(w_before.arguments),
                                    )
                                w_after = w_loop.after.blocks.append(*outer_tys)
                                with ir.InsertionPoint(w_after):
                                    b_start = w_after.arguments[0]
                                    cur_st = list(w_after.arguments[2:])
                                    rem_elems = arith.subi(end, b_start)
                                    batch_len = arith.select(
                                        arith.cmpi(arith.CmpIPredicate.slt, rem_elems, c64_i32),
                                        rem_elems,
                                        c64_i32,
                                    )

                                    # Cooperative load of up to 64 Gaussians (block_sz is 128 or 256)
                                    if_ld = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.slt, tid_i32, batch_len)
                                    )
                                    with ir.InsertionPoint(if_ld.then_block):
                                        g_pos = arith.addi(b_start, tid_i32)
                                        p_gid = memref_d.load(
                                            fid_ir, [arith.index_cast(idx_ty, g_pos)]
                                        )
                                        memref_d.store(p_gid, s_gid_ir, [tid])
                                        if_pg = scf.IfOp(
                                            arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32)
                                        )
                                        with ir.InsertionPoint(if_pg.then_block):
                                            gi = arith.index_cast(idx_ty, p_gid)
                                            g2 = arith.muli(gi, c2_idx)
                                            g3 = arith.muli(gi, c3_idx)
                                            vals_g = (
                                                memref_d.load(m2d_ir, [g2]),
                                                memref_d.load(m2d_ir, [arith.addi(g2, c1_idx)]),
                                                memref_d.load(con_ir, [g3]),
                                                memref_d.load(con_ir, [arith.addi(g3, c1_idx)]),
                                                memref_d.load(con_ir, [arith.addi(g3, c2_idx)]),
                                                memref_d.load(opa_ir, [gi]),
                                                memref_d.load(col_ir, [g3]),
                                                memref_d.load(col_ir, [arith.addi(g3, c1_idx)]),
                                                memref_d.load(col_ir, [arith.addi(g3, c2_idx)]),
                                            )
                                            for r_i, v_g in enumerate(vals_g):
                                                s_o = (
                                                    tid
                                                    if r_i == 0
                                                    else arith.addi(
                                                        arith.constant(idx_ty, r_i * 64), tid
                                                    )
                                                )
                                                memref_d.store(v_g, s_attr_ir, [s_o])
                                            scf.yield_([])
                                        scf.yield_([])
                                    gpu_d.barrier()

                                    t_tys = [i32, *st_tys]
                                    t_loop = scf.WhileOp(t_tys, [c0_i32, *cur_st])
                                    t_before = t_loop.before.blocks.append(*t_tys)
                                    with ir.InsertionPoint(t_before):
                                        scf.condition(
                                            arith.andi(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.slt,
                                                    t_before.arguments[0],
                                                    batch_len,
                                                ),
                                                t_before.arguments[1],
                                            ),
                                            list(t_before.arguments),
                                        )
                                    t_after = t_loop.after.blocks.append(*t_tys)
                                    with ir.InsertionPoint(t_after):
                                        t_i = t_after.arguments[0]
                                        al, r_v, g_v, b_v, T_v = list(t_after.arguments[1:])
                                        t_idx = arith.index_cast(idx_ty, t_i)
                                        gid_v = memref_d.load(s_gid_ir, [t_idx])
                                        if_ok = scf.IfOp(
                                            arith.cmpi(arith.CmpIPredicate.sge, gid_v, c0_i32),
                                            st_tys,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_ok.then_block):

                                            def _ld_s(row: int) -> ir.Value:
                                                return memref_d.load(
                                                    s_attr_ir,
                                                    [
                                                        t_idx
                                                        if row == 0
                                                        else arith.addi(
                                                            arith.constant(idx_ty, row * 64), t_idx
                                                        )
                                                    ],
                                                )

                                            mx_k = _ld_s(0)
                                            my_k = _ld_s(1)
                                            c0_k = _ld_s(2)
                                            c1_k = _ld_s(3)
                                            c2_k = _ld_s(4)
                                            op_k = _ld_s(5)
                                            dx = arith.subf(mx_k, px_f)
                                            dy = arith.subf(my_k, py_f)
                                            q_diag = math_d.fma(
                                                c0_k,
                                                arith.mulf(dx, dx),
                                                arith.mulf(c2_k, arith.mulf(dy, dy)),
                                            )
                                            sig = math_d.fma(
                                                c1_k, arith.mulf(dx, dy), arith.mulf(c05_f, q_diag)
                                            )
                                            scf.yield_(
                                                _mlir_eval_pixel_step(
                                                    al,
                                                    r_v,
                                                    g_v,
                                                    b_v,
                                                    T_v,
                                                    sig,
                                                    op_k,
                                                    lambda: (_ld_s(6), _ld_s(7), _ld_s(8)),
                                                )
                                            )
                                        with ir.InsertionPoint(if_ok.else_block):
                                            scf.yield_([c0_i1, r_v, g_v, b_v, T_v])
                                        scf.yield_([arith.addi(t_i, c1_i32), *list(if_ok.results)])

                                    n_st = list(t_loop.results[1:])
                                    next_any = _ptx_bar_red_or_cta(n_st[0])
                                    scf.yield_([arith.addi(b_start, batch_len), next_any, *n_st])

                                scf.yield_(list(w_loop.results[3:]))

                    with ir.InsertionPoint(if_work.else_block):
                        if use_splitk and is_tile16 and use_aos:
                            gpu_d.barrier()
                        scf.yield_([c0_f, c0_f, c0_f, c1_f])

                    r_o, g_o, b_o, T_o = list(if_work.results)
                else:
                    r_o = g_o = b_o = c0_f
                    T_o = c1_f

                def _emit_normal_epilogue() -> None:
                    if is_tile16:
                        px_ep = arith.fptosi(i32, px_f)
                        py_ep = arith.fptosi(i32, py_f)
                        in_ep = arith.andi(
                            arith.cmpi(arith.CmpIPredicate.slt, px_ep, c_w_i32),
                            arith.cmpi(arith.CmpIPredicate.slt, py_ep, c_h_i32),
                        )
                    else:
                        px_ep, py_ep, in_ep = px, py, in_p
                    if_ep = scf.IfOp(in_ep)
                    with ir.InsertionPoint(if_ep.then_block):
                        if has_bg:
                            bg0 = memref_d.load(bg_ir, [c0_idx])
                            bg1 = memref_d.load(bg_ir, [c1_idx])
                            bg2 = memref_d.load(bg_ir, [c2_idx])
                            rr = math_d.fma(T_o, bg0, r_o)
                            gg = math_d.fma(T_o, bg1, g_o)
                            bb = math_d.fma(T_o, bg2, b_o)
                        else:
                            rr, gg, bb = r_o, g_o, b_o
                        p_i32 = arith.addi(arith.muli(py_ep, c_w_i32), px_ep)
                        if out_f16:
                            p4_i64 = arith.muli(arith.extsi(i64, p_i32), arith.constant(i64, 4))
                            _ptx_st_global_u64_f16(
                                _ptx_half2_pack(rr, gg),
                                _ptx_half2_pack(bb, T_o),
                                outs_ir[0],
                                p4_i64,
                            )
                        else:
                            p_idx = arith.index_cast(idx_ty, p_i32)
                            p3_idx = arith.muli(p_idx, c3_idx)
                            memref_d.store(rr, outs_ir[0], [p3_idx])
                            memref_d.store(gg, outs_ir[0], [arith.addi(p3_idx, c1_idx)])
                            memref_d.store(bb, outs_ir[0], [arith.addi(p3_idx, c2_idx)])
                            memref_d.store(arith.subf(c1_f, T_o), outs_ir[1], [p_idx])
                        scf.yield_([])

                if use_splitk:
                    assert sinfo_ir is not None and partials_ir is not None
                    pid_ep = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
                    tid_ep = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
                    if is_tile16 and use_aos and n_isects > 0:
                        sk_flag = _ptx_ld_shared_i32(_smem_base_u32(smems_ir[0]), 4608)
                        is_sk_ep = arith.cmpi(arith.CmpIPredicate.ne, sk_flag, c0_i32)
                    else:
                        n_sl_ep = memref_d.load(sinfo_ir, [c1_idx])
                        is_sk_ep = arith.cmpi(arith.CmpIPredicate.slt, pid_ep, n_sl_ep)
                    if_sk_ep = scf.IfOp(is_sk_ep, [], has_else=True)
                    with ir.InsertionPoint(if_sk_ep.then_block):
                        pix_off = arith.addi(arith.shli(pid_ep, arith.constant(i32, 8)), tid_ep)
                        p_off = arith.shli(arith.extsi(i64, pix_off), arith.constant(i64, 2))
                        _ptx_st_global_v4_f32(r_o, g_o, b_o, T_o, partials_ir, p_off)
                        scf.yield_([])
                    with ir.InsertionPoint(if_sk_ep.else_block):
                        _emit_normal_epilogue()
                        scf.yield_([])
                else:
                    _emit_normal_epilogue()

            if use_splitk:
                assert sinfo_ir is not None
                n_st_top = memref_d.load(sinfo_ir, [c0_idx])
                n_sl_top = memref_d.load(sinfo_ir, [c1_idx])
                tot_work = arith.subi(
                    arith.addi(arith.constant(i32, num_tiles), n_sl_top), n_st_top
                )
                if_act = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, raw_pid, tot_work))
                with ir.InsertionPoint(if_act.then_block):
                    _emit_tile_work(n_st_top, n_sl_top)
                    scf.yield_([])
            else:
                _emit_tile_work()

        _run(*in_refs, *out_refs, *smem_refs, tile_arg)

    base_shapes: list[jax.ShapeDtypeStruct] = (
        [jax.ShapeDtypeStruct((pixels * 4,), jnp.float16)]
        if out_f16
        else [
            jax.ShapeDtypeStruct((pixels * 3,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
        ]
    )
    if use_splitk:
        base_shapes.append(jax.ShapeDtypeStruct((_SPLITK_MAX_SLOTS * 256 * 4,), jnp.float32))
    out_shape: object = base_shapes[0] if len(base_shapes) == 1 else tuple(base_shapes)

    call_args = (
        (
            m2d_1d,
            con_1d,
            col_1d,
            opa_1d,
            aos_1d,
            off_1d,
            fid_1d,
            bg_1d,
            pc_1d,
            tord_1d,
            sinfo_1d,
            cdesc_1d,
        )
        if use_splitk
        else (m2d_1d, con_1d, col_1d, opa_1d, aos_1d, off_1d, fid_1d, bg_1d, pc_1d, tord_1d)
    )
    res = mgpu_call(
        kernel,
        out_shape=out_shape,
        grid=(num_tiles + _SPLITK_MAX_SLOTS,) if use_splitk else (num_tiles,),
        scratch_types=scratch_types,
        uninit_outputs=use_splitk,
        num_threads=num_threads,
        pdl_wait=True,
        pdl_launch=use_splitk,
    )(*call_args)

    if use_splitk:
        img_bufs = res[:n_img_out]
        partials_1d = res[n_img_out]
        res = _infer_splitk_combine_pallas(
            sinfo_1d,
            tmeta_1d,
            partials_1d,
            bg_1d,
            img_bufs,
            width=width,
            height=height,
            tw=tw,
            has_bg=has_bg,
            out_f16=out_f16,
            max_split_tiles=_SPLITK_MAX_TILES,
        )

    if out_f16:
        return res.reshape(1, height, width, 4)
    rgb, alpha = res
    return rgb.reshape(1, height, width, 3), alpha.reshape(1, height, width, 1)


def infer_rasterize_rgbt_f16_pallas(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    background: Array | None = None,
    *,
    pair_count: Array | None = None,
    packed_aos: Array | None = None,
) -> Array:
    """Direct-to-FP16 RGBT forward-only 3DGS rasterizer for GaussianInferenceRenderer."""
    return _infer_rasterize_pallas_impl(
        means2d,
        conics,
        colors,
        opacities,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
        background=background,
        pair_count=pair_count,
        packed_aos=packed_aos,
        output_rgbt_f16=True,
    )


__all__ = [
    "infer_proj_sh_pallas",
    "infer_rasterize_macro16_pallas",
    "infer_rasterize_rgbt_f16_pallas",
]
