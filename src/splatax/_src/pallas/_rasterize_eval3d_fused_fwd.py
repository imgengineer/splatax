# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU fused Eval3D forward rasterization kernel."""

from __future__ import annotations

import sys

import jax
import jax.numpy as jnp
from jax import (
    Array,
    lax,
)
from jax.pallas import (
    cdiv,
    mosaic_gpu as plgpu,
)
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    gpu as gpu_d,
    math as math_d,
    memref as memref_d,
    scf,
)

from ..constants import ALPHA_THRESHOLD, MAX_ALPHA, TRANSMITTANCE_THRESHOLD
from ._mgpu import mgpu_call, mgpu_program_id
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, _extract_splat
from ._mlir_math import _mlir_quat_to_rot
from ._ptx import (
    _ptx_bar_red_or_cta,
    _ptx_bar_warp_sync,
    _ptx_brev,
    _ptx_clz,
    _ptx_cp_async_16,
    _ptx_cp_async_commit,
    _ptx_cp_async_wait_all,
    _ptx_ex2_approx,
    _ptx_ld_shared_f32,
    _ptx_ld_shared_v4_f32,
    _ptx_rcp_approx,
    _ptx_redux_max_s32,
    _ptx_rsqrt_approx,
    _ptx_vote_any,
    _ptx_vote_ballot,
    _smem_addr_u32,
    _smem_base_u32,
)
from ._rasterize_eval3d_aux import (
    _BWD_SPLIT_STRIDE,
    _FWD_CHUNK_EVAL3D,
    _FWD_FUSED_SOA_CHUNK_EVAL3D,
    _NEG_HALF_LOG2E,
    _mlir_eval3d_reaches_box,
    _mlir_warp_box,
)
from ._splitk import _mlir_splitk_store_planes
from ._worklist import mgpu_planar_snake_2d


def _get_cull_eval3d() -> bool:
    mod = sys.modules.get("splatax._src.pallas.rasterize_eval3d")
    return bool(getattr(mod, "_CULL_EVAL3D", True)) if mod is not None else True


def _forward_eval3d_pallas_fused(
    packed_fwd_1d: Array,
    m_1d: Array,
    q_1d: Array,
    s_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    ro_1d: Array,
    rd_1d: Array,
    rv_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    pc_1d: Array,
    *,
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    pinhole_inline: bool,
    has_pair_count: bool,
    save_bwd_state: bool,
    use_aos: bool,
    fwd_stride: int,
    tile_size: int = 16,
    tile_order_1d: Array | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
) -> tuple[Array, ...]:
    """Fused Eval3D forward: 4x8x8/CTA (0 CTA barriers) or 256-thread 16x16 (cdim <= 4)."""
    is_t8 = tile_size == 8
    n_pix = 2 if is_t8 else 1
    pixels = n_imgs * height * width
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    chunk_sz = (
        (16 if use_aos else 32)
        if is_t8
        else (_FWD_CHUNK_EVAL3D if use_aos else _FWD_FUSED_SOA_CHUNK_EVAL3D)
    )
    use_split = (not is_t8) and split_max_ckpts > 0 and use_aos and save_bwd_state and n_isects > 0
    if use_split and (split_stride < chunk_sz or (split_stride & (split_stride - 1)) != 0):
        raise ValueError(f"split_stride must be a power of two >= {chunk_sz}, got {split_stride}")
    n_ck_ch = 1 + cdim + (3 if return_normals else 0)

    n_col_stored = cdim - 1 if use_hit_distance else cdim
    nor_off = 13 + n_col_stored
    sc_off = nor_off + (3 if return_normals else 0)
    n_attr = sc_off + (3 if use_hit_distance else 0)
    n_vecs = fwd_stride // 4
    # An odd number of float4s per SMEM row spreads warp culling loads across banks.
    smem_stride = fwd_stride | 4
    base_ro = 9 if use_aos else 13
    has_to = (not is_t8) and (tile_order_1d is not None)
    n_ro = base_ro + int(has_to)
    n_alias = 1 if use_split else 0
    n_out = 10 if use_split else 6

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_alias : n_ro + n_alias + n_out]
        scratch_refs = k_args[n_ro + n_alias + n_out :]
        raw_tg = mgpu_program_id(0)
        if has_to:
            tile_global_arg = jnp.int32(0)
        elif is_t8:
            if tw % 4 == 0:
                gx = tw // 4
                if n_imgs == 1:
                    gy_s, gx_s = mgpu_planar_snake_2d(raw_tg, th, gx, tile_width=4)
                    tile_global_arg = gy_s * jnp.int32(gx) + gx_s
                else:
                    gpi_c = jnp.int32(th * gx)
                    img_s = raw_tg // gpi_c
                    gy_s, gx_s = mgpu_planar_snake_2d(raw_tg % gpi_c, th, gx, tile_width=4)
                    tile_global_arg = img_s * gpi_c + gy_s * jnp.int32(gx) + gx_s
            else:
                tile_global_arg = raw_tg
        elif n_imgs == 1:
            ty_s, tx_s = mgpu_planar_snake_2d(raw_tg, th, tw, tile_width=8)
            tile_global_arg = ty_s * jnp.int32(tw) + tx_s
        else:
            ntpi_c = jnp.int32(num_tiles_per_img)
            img_s = raw_tg // ntpi_c
            ty_s, tx_s = mgpu_planar_snake_2d(raw_tg % ntpi_c, th, tw, tile_width=8)
            tile_global_arg = img_s * ntpi_c + ty_s * jnp.int32(tw) + tx_s

        out_arg_types: tuple[object, ...] = (
            (*((_REF_WO,) * 6), _REF_RW, _REF_WO, _REF_WO, _REF_WO) if use_split else (_REF_WO,) * 6
        )
        arg_types: tuple[object, ...] = (
            *((_REF_RO,) * n_ro),
            *out_arg_types,
            *((_REF_RW,) * len(scratch_refs)),
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_fwd_eval3d(ctx, *ir_args):
            del ctx
            if use_aos:
                pf_ir, ro_ir, rd_ir, rv_ir, off_ir, fid_ir, bg_ir, msk_ir, pc_ir = ir_args[:base_ro]
                m_ir = q_ir = s_ir = col_ir = opa_ir = None
            else:
                (
                    m_ir,
                    q_ir,
                    s_ir,
                    col_ir,
                    opa_ir,
                    ro_ir,
                    rd_ir,
                    rv_ir,
                    off_ir,
                    fid_ir,
                    bg_ir,
                    msk_ir,
                    pc_ir,
                ) = ir_args[:base_ro]
                pf_ir = None
            to_ir = ir_args[base_ro] if has_to else None
            out_ir = ir_args[n_ro : n_ro + n_out]
            out_rgb_ir, out_alpha_ir, out_nor_ir, out_ft_ir, out_ll_ir, out_cnt_ir = out_ir[:6]
            if use_split:
                ckpt_cnt_ir, ckpt_meta_ir, ckpt_buf_ir, tile_lseg_ir = out_ir[6:10]
            else:
                ckpt_cnt_ir = ckpt_meta_ir = ckpt_buf_ir = tile_lseg_ir = None
            s_idx_ir, s_attr_ir = ir_args[n_ro + n_out : n_ro + n_out + 2]
            s_ckpt_ir = ir_args[n_ro + n_out + 2] if use_split else None
            bid_val = (
                memref_d.load(to_ir, [gpu_d.block_id(gpu_d.Dimension.x)])
                if to_ir is not None
                else _extract_splat(ir_args[-1])
            )

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            warp = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane = arith.andi(tid_i32, arith.constant(i32, 31))
            lane_idx = arith.index_cast(idx_ty, lane)

            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            c_chunk_i32 = arith.constant(i32, chunk_sz)
            c_nisects_i32 = arith.constant(i32, n_isects)
            c_w_idx = arith.constant(idx_ty, width)
            c_h_idx = arith.constant(idx_ty, height)

            c0_f32 = arith.constant(f32, 0.0)
            c05_f32 = arith.constant(f32, 0.5)
            c1_f32 = arith.constant(f32, 1.0)
            cm1_f32 = arith.constant(f32, -1.0)
            c_neg_half_log2e = arith.constant(f32, float(_NEG_HALF_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_trans_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))
            c_s_eps = arith.constant(f32, 1e-8)
            c_grd_eps = arith.constant(f32, 1e-16)

            if is_t8:
                raw_tile = arith.addi(arith.muli(bid_val, arith.constant(i32, 4)), warp)
                is_valid_tile = arith.cmpi(
                    arith.CmpIPredicate.slt, raw_tile, arith.constant(i32, total_tiles)
                )
                tile_global = arith.select(is_valid_tile, raw_tile, c0_i32)
            else:
                is_valid_tile = c1_i1
                tile_global = bid_val

            img_id = arith.divui(tile_global, arith.constant(i32, num_tiles_per_img))
            b_idx = arith.divui(img_id, arith.constant(i32, C))
            b_off_i32 = arith.muli(b_idx, arith.constant(i32, N))
            tile_local = arith.remui(tile_global, arith.constant(i32, num_tiles_per_img))
            ty = arith.divui(tile_local, arith.constant(i32, tw))
            tx = arith.remui(tile_local, arith.constant(i32, tw))

            if is_t8:
                lx0 = arith.muli(arith.andi(lane, arith.constant(i32, 3)), arith.constant(i32, 2))
                ly = arith.shrui(lane, arith.constant(i32, 2))
                px0_i = arith.addi(arith.muli(tx, arith.constant(i32, 8)), lx0)
                px1_i = arith.addi(px0_i, c1_i32)
                py_i = arith.addi(arith.muli(ty, arith.constant(i32, 8)), ly)
                in_y = arith.andi(
                    is_valid_tile,
                    arith.cmpi(arith.CmpIPredicate.slt, py_i, arith.constant(i32, height)),
                )
                pix_ins = [
                    arith.andi(
                        in_y, arith.cmpi(arith.CmpIPredicate.slt, px0_i, arith.constant(i32, width))
                    ),
                    arith.andi(
                        in_y, arith.cmpi(arith.CmpIPredicate.slt, px1_i, arith.constant(i32, width))
                    ),
                ]
                pix0_idx = arith.addi(
                    arith.muli(
                        arith.addi(
                            arith.muli(arith.index_cast(idx_ty, img_id), c_h_idx),
                            arith.index_cast(idx_ty, py_i),
                        ),
                        c_w_idx,
                    ),
                    arith.index_cast(idx_ty, px0_i),
                )
                pix_idxs = [pix0_idx, arith.addi(pix0_idx, arith.constant(idx_ty, 1))]
                px0_f = arith.addf(arith.sitofp(f32, px0_i), c05_f32)
                px_fs = [px0_f, arith.addf(px0_f, c1_f32)]
                py_f = arith.addf(arith.sitofp(f32, py_i), c05_f32)
            else:
                # 8 warps x 32 lanes -> 1 pixel/thread in 8x4 warp tiles covering 16x16
                wx = arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8))
                wy = arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 4))
                lx = arith.andi(lane, arith.constant(i32, 7))
                ly = arith.shrui(lane, arith.constant(i32, 3))
                px_i = arith.addi(arith.addi(arith.muli(tx, arith.constant(i32, 16)), wx), lx)
                py_i = arith.addi(arith.addi(arith.muli(ty, arith.constant(i32, 16)), wy), ly)
                pix_ins = [
                    arith.andi(
                        arith.cmpi(arith.CmpIPredicate.slt, py_i, arith.constant(i32, height)),
                        arith.cmpi(arith.CmpIPredicate.slt, px_i, arith.constant(i32, width)),
                    )
                ]
                pix_idxs = [
                    arith.addi(
                        arith.muli(
                            arith.addi(
                                arith.muli(arith.index_cast(idx_ty, img_id), c_h_idx),
                                arith.index_cast(idx_ty, py_i),
                            ),
                            c_w_idx,
                        ),
                        arith.index_cast(idx_ty, px_i),
                    )
                ]
                px_fs = [arith.addf(arith.sitofp(f32, px_i), c05_f32)]
                py_f = arith.addf(arith.sitofp(f32, py_i), c05_f32)

            if use_split:
                assert s_ckpt_ir is not None
                if_init_ls = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_init_ls.then_block):
                    memref_d.store(c0_i32, s_ckpt_ir, [arith.constant(idx_ty, 1)])
                    scf.yield_([])

            # Ray setup (shared pinhole cam or per-pixel dense rays)
            pin_ro: tuple[ir.Value, ir.Value, ir.Value] | None = None
            pix_ro: list[tuple[ir.Value, ir.Value, ir.Value]] = []
            pix_rd: list[tuple[ir.Value, ir.Value, ir.Value]] = []
            pix_rok: list[ir.Value] = []
            if pinhole_inline:
                cb_idx = arith.muli(arith.index_cast(idx_ty, img_id), arith.constant(idx_ty, 16))

                def _ld_cam(off_c: int) -> ir.Value:
                    return memref_d.load(
                        ro_ir,
                        [
                            cb_idx
                            if off_c == 0
                            else arith.addi(cb_idx, arith.constant(idx_ty, off_c))
                        ],
                    )

                if not use_aos:
                    pin_ro = (_ld_cam(0), _ld_cam(1), _ld_cam(2))
                cr = [_ld_cam(3 + i) for i in range(9)]
                inv_fx, inv_fy = _ld_cam(12), _ld_cam(13)
                cx_c, cy_c = _ld_cam(14), _ld_cam(15)
                dc1_raw = arith.mulf(arith.subf(py_f, cy_c), inv_fy)
                dc1_sq_p1 = math_d.fma(dc1_raw, dc1_raw, c1_f32)
                for p in range(n_pix):
                    dc0_raw = arith.mulf(arith.subf(px_fs[p], cx_c), inv_fx)
                    inv_d = _ptx_rsqrt_approx(math_d.fma(dc0_raw, dc0_raw, dc1_sq_p1))
                    dc0 = arith.mulf(dc0_raw, inv_d)
                    dc1 = arith.mulf(dc1_raw, inv_d)
                    dc2 = inv_d
                    rd0_p = math_d.fma(cr[0], dc0, math_d.fma(cr[1], dc1, arith.mulf(cr[2], dc2)))
                    rd1_p = math_d.fma(cr[3], dc0, math_d.fma(cr[4], dc1, arith.mulf(cr[5], dc2)))
                    rd2_p = math_d.fma(cr[6], dc0, math_d.fma(cr[7], dc1, arith.mulf(cr[8], dc2)))
                    pix_ro.append((c0_f32, c0_f32, c0_f32))
                    pix_rd.append((rd0_p, rd1_p, rd2_p))
                    pix_rok.append(pix_ins[p])
            else:
                for p in range(n_pix):
                    in_p = pix_ins[p]
                    pix_p = pix_idxs[p]
                    if_ray = scf.IfOp(in_p, [f32] * 6 + [i1], has_else=True)
                    with ir.InsertionPoint(if_ray.then_block):
                        p3 = arith.muli(pix_p, arith.constant(idx_ty, 3))
                        rv_raw = memref_d.load(rv_ir, [pix_p])
                        if isinstance(rv_raw.type, ir.IntegerType) and rv_raw.type.width == 1:
                            rv_ok = rv_raw
                        else:
                            rv_ok = arith.cmpi(
                                arith.CmpIPredicate.ne, rv_raw, arith.constant(rv_raw.type, 0)
                            )
                        scf.yield_(
                            [
                                memref_d.load(ro_ir, [p3]),
                                memref_d.load(ro_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]),
                                memref_d.load(ro_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]),
                                memref_d.load(rd_ir, [p3]),
                                memref_d.load(rd_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]),
                                memref_d.load(rd_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]),
                                rv_ok,
                            ]
                        )
                    with ir.InsertionPoint(if_ray.else_block):
                        scf.yield_([c0_f32, c0_f32, c0_f32, c0_f32, c0_f32, c1_f32, c0_i1])
                    rr = list(if_ray.results)
                    pix_ro.append((rr[0], rr[1], rr[2]))
                    pix_rd.append((rr[3], rr[4], rr[5]))
                    pix_rok.append(arith.andi(in_p, rr[6]))

            # Ray boxes of this warp's pixels for the per-warp culling.
            cull_rd_box = _mlir_warp_box(pix_rd, pix_rok) if _get_cull_eval3d() else None
            cull_ro_box = (
                _mlir_warp_box(pix_ro, pix_rok)
                if _get_cull_eval3d() and not pinhole_inline
                else None
            )

            tile_idx = arith.index_cast(idx_ty, tile_global)
            start = memref_d.load(off_ir, [tile_idx])
            next_tg = arith.addi(tile_global, c1_i32)
            if_next_off = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, next_tg, arith.constant(i32, total_tiles)),
                [i32],
                has_else=True,
            )
            with ir.InsertionPoint(if_next_off.then_block):
                scf.yield_([memref_d.load(off_ir, [arith.index_cast(idx_ty, next_tg)])])
            with ir.InsertionPoint(if_next_off.else_block):
                if has_pair_count:
                    pc_raw = memref_d.load(pc_ir, [arith.constant(idx_ty, 0)])
                    pc_hi = arith.select(
                        arith.cmpi(arith.CmpIPredicate.slt, pc_raw, c_nisects_i32),
                        pc_raw,
                        c_nisects_i32,
                    )
                    pc_clip = arith.select(
                        arith.cmpi(arith.CmpIPredicate.sgt, pc_hi, c0_i32), pc_hi, c0_i32
                    )
                    scf.yield_([pc_clip])
                else:
                    scf.yield_([c_nisects_i32])
            end_raw = if_next_off.results[0]
            end = arith.select(
                arith.cmpi(arith.CmpIPredicate.slt, end_raw, c_nisects_i32), end_raw, c_nisects_i32
            )
            if has_mask:
                msk_raw = memref_d.load(msk_ir, [tile_idx])
                if isinstance(msk_raw.type, ir.IntegerType) and msk_raw.type.width == 1:
                    msk_ok = msk_raw
                else:
                    msk_ok = arith.cmpi(
                        arith.CmpIPredicate.ne, msk_raw, arith.constant(msk_raw.type, 0)
                    )
                end = arith.select(msk_ok, end, start)

            # Per-pixel state: [T, last, cnt, alive, *acc, *(nor0..2 if return_normals)]
            n_nor_st = 3 if return_normals else 0
            pix_state_tys = [f32, i32, i32, i1, *([f32] * (cdim + n_nor_st))]
            pix_st_len = len(pix_state_tys)
            all_state_tys = pix_state_tys * n_pix
            init_st: list[ir.Value] = []
            for p in range(n_pix):
                init_st.extend(
                    [c1_f32, cm1_i32, c0_i32, pix_rok[p], *([c0_f32] * (cdim + n_nor_st))]
                )

            def _thr_alive(st_vec: list[ir.Value]) -> ir.Value:
                return arith.ori(st_vec[3], st_vec[pix_st_len + 3]) if is_t8 else st_vec[3]

            warp_idx_base_t8 = arith.muli(warp, arith.constant(i32, chunk_sz))
            warp_attr_base_t8 = arith.index_cast(
                idx_ty, arith.muli(warp, arith.constant(i32, n_attr * chunk_sz))
            )

            def _cull_masks(
                batch_len: ir.Value, cur_buf_off: ir.Value | None
            ) -> tuple[list[ir.Value], ir.Value]:
                """Cull this warp's entries before the first invalid id, which ends the tile."""
                masks: list[ir.Value] = []
                # Keep the first invalid id as an upper bound for both 32-lane masks.
                stop = batch_len
                for half_i in range((chunk_sz + 31) // 32):
                    k_l = lane if half_i == 0 else arith.addi(lane, arith.constant(i32, 32))
                    # Lanes past a 16-entry chunk read a valid slot and are masked out below.
                    k_a = (
                        arith.andi(k_l, arith.constant(i32, chunk_sz - 1)) if chunk_sz < 32 else k_l
                    )
                    if use_aos:
                        assert cur_buf_off is not None
                        slot_l = arith.addi(cur_buf_off, k_a)
                        g_l = memref_d.load(s_idx_ir, [arith.index_cast(idx_ty, slot_l)])
                    elif is_t8:
                        g_l = memref_d.load(
                            s_idx_ir, [arith.index_cast(idx_ty, arith.addi(warp_idx_base_t8, k_a))]
                        )
                    else:
                        g_l = memref_d.load(s_idx_ir, [arith.index_cast(idx_ty, k_a)])
                    if _get_cull_eval3d():
                        assert cull_rd_box is not None
                        if use_aos:
                            sb_l = _smem_addr_u32(
                                _smem_base_u32(s_attr_ir),
                                arith.muli(slot_l, arith.constant(i32, smem_stride)),
                            )
                            cull_vals = [
                                x for off in (0, 16, 32) for x in _ptx_ld_shared_v4_f32(sb_l, off)
                            ]
                            cull_vals.append(_ptx_ld_shared_f32(sb_l, 48))
                        else:
                            a_base = arith.index_cast(idx_ty, k_a)
                            if is_t8:
                                a_base = arith.addi(warp_attr_base_t8, a_base)
                            cull_vals = [
                                memref_d.load(
                                    s_attr_ir,
                                    [
                                        a_base
                                        if f == 0
                                        else arith.addi(
                                            a_base, arith.constant(idx_ty, f * chunk_sz)
                                        )
                                    ],
                                )
                                for f in range(13)
                            ]
                        reach_l = _mlir_eval3d_reaches_box(
                            cull_vals[:9], cull_vals[9:12], cull_vals[12], cull_ro_box, cull_rd_box
                        )
                    else:
                        reach_l = c1_i1
                    invalid = arith.cmpi(arith.CmpIPredicate.slt, g_l, c0_i32)
                    # Warp min via negated max, with the preceding cutoff as a bound.
                    limit = arith.select(invalid, arith.minsi(k_l, stop), stop)
                    stop = arith.subi(c0_i32, _ptx_redux_max_s32(arith.subi(c0_i32, limit)))
                    masks.append(
                        _ptx_vote_ballot(
                            arith.andi(
                                arith.cmpi(arith.CmpIPredicate.slt, k_l, stop),
                                reach_l,
                            )
                        )
                    )
                if len(masks) == 1:
                    masks.append(c0_i32)
                return masks, arith.cmpi(arith.CmpIPredicate.eq, stop, batch_len)

            def _emit_k_loop(
                st_in: list[ir.Value],
                batch_len: ir.Value,
                batch_off: ir.Value,
                cur_buf_off: ir.Value | None,
            ) -> list[ir.Value]:
                masks, valid_batch = _cull_masks(batch_len, cur_buf_off)
                halves = scf.ForOp(
                    c0_i32, arith.constant(i32, (chunk_sz + 31) // 32), c1_i32, st_in
                )
                with ir.InsertionPoint(halves.body):
                    hi = arith.cmpi(arith.CmpIPredicate.ne, halves.induction_variable, c0_i32)
                    mask = arith.select(hi, masks[1], masks[0])
                    k_base = arith.shli(halves.induction_variable, arith.constant(i32, 5))
                    k_types = [i32, *all_state_tys]
                    k_loop = scf.WhileOp(k_types, [mask, *halves.inner_iter_args])
                    k_before = k_loop.before.blocks.append(*k_types)
                    with ir.InsertionPoint(k_before):
                        any_w = _ptx_vote_any(_thr_alive(list(k_before.arguments[1:])))
                        scf.condition(
                            arith.andi(
                                arith.cmpi(arith.CmpIPredicate.ne, k_before.arguments[0], c0_i32),
                                any_w,
                            ),
                            list(k_before.arguments),
                        )
                    k_after = k_loop.after.blocks.append(*k_types)
                    with ir.InsertionPoint(k_after):
                        bits = k_after.arguments[0]
                        k_cur = arith.addi(k_base, _ptx_clz(_ptx_brev(bits)))
                        next_mask = arith.andi(bits, arith.subi(bits, c1_i32))
                        all_in = list(k_after.arguments[1:])
                        p_states_in = [
                            all_in[p * pix_st_len : (p + 1) * pix_st_len] for p in range(n_pix)
                        ]

                        if use_aos:
                            assert cur_buf_off is not None
                            slot_k = arith.index_cast(idx_ty, arith.addi(cur_buf_off, k_cur))
                            k_aos_base = arith.muli(slot_k, arith.constant(idx_ty, smem_stride))

                            def _ld_attr(field: int) -> ir.Value:
                                return memref_d.load(
                                    s_attr_ir,
                                    [
                                        k_aos_base
                                        if field == 0
                                        else arith.addi(k_aos_base, arith.constant(idx_ty, field))
                                    ],
                                )
                        else:
                            k_idx = arith.index_cast(idx_ty, k_cur)
                            k_soa_base = arith.addi(warp_attr_base_t8, k_idx) if is_t8 else k_idx

                            def _ld_attr(field: int) -> ir.Value:
                                offset = arith.constant(idx_ty, field * chunk_sz)
                                return memref_d.load(s_attr_ir, [arith.addi(k_soa_base, offset)])

                        rs00, rs01, rs02 = _ld_attr(0), _ld_attr(1), _ld_attr(2)
                        rs10, rs11, rs12 = _ld_attr(3), _ld_attr(4), _ld_attr(5)
                        rs20, rs21, rs22 = _ld_attr(6), _ld_attr(7), _ld_attr(8)
                        v9, v10, v11 = _ld_attr(9), _ld_attr(10), _ld_attr(11)
                        op_attr = _ld_attr(12)

                        p_states_out: list[ir.Value] = []
                        for p in range(n_pix):
                            pst = p_states_in[p]
                            cur_T, cur_last, cur_cnt, cur_alive = pst[:4]
                            cur_acc = pst[4 : 4 + cdim]
                            cur_nor = pst[4 + cdim :]
                            ro0, ro1, ro2 = pix_ro[p]
                            rd0, rd1, rd2 = pix_rd[p]

                            if pinhole_inline:
                                gro0, gro1, gro2 = v9, v10, v11
                            else:
                                d0_p = arith.subf(ro0, v9)
                                d1_p = arith.subf(ro1, v10)
                                d2_p = arith.subf(ro2, v11)
                                gro0 = math_d.fma(
                                    rs00,
                                    d0_p,
                                    math_d.fma(rs01, d1_p, arith.mulf(rs02, d2_p)),
                                )
                                gro1 = math_d.fma(
                                    rs10,
                                    d0_p,
                                    math_d.fma(rs11, d1_p, arith.mulf(rs12, d2_p)),
                                )
                                gro2 = math_d.fma(
                                    rs20,
                                    d0_p,
                                    math_d.fma(rs21, d1_p, arith.mulf(rs22, d2_p)),
                                )

                            grd_r0 = math_d.fma(
                                rs00, rd0, math_d.fma(rs01, rd1, arith.mulf(rs02, rd2))
                            )
                            grd_r1 = math_d.fma(
                                rs10, rd0, math_d.fma(rs11, rd1, arith.mulf(rs12, rd2))
                            )
                            grd_r2 = math_d.fma(
                                rs20, rd0, math_d.fma(rs21, rd1, arith.mulf(rs22, rd2))
                            )
                            gr_norm2 = math_d.fma(
                                grd_r0,
                                grd_r0,
                                math_d.fma(grd_r1, grd_r1, arith.mulf(grd_r2, grd_r2)),
                            )
                            grd_inv = _ptx_rsqrt_approx(
                                arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, gr_norm2, c_grd_eps),
                                    gr_norm2,
                                    c_grd_eps,
                                )
                            )
                            grd0 = arith.mulf(grd_r0, grd_inv)
                            grd1 = arith.mulf(grd_r1, grd_inv)
                            grd2 = arith.mulf(grd_r2, grd_inv)
                            t_hit = arith.negf(
                                math_d.fma(
                                    grd0,
                                    gro0,
                                    math_d.fma(grd1, gro1, arith.mulf(grd2, gro2)),
                                )
                            )
                            cx = math_d.fma(grd1, gro2, arith.negf(arith.mulf(grd2, gro1)))
                            cy = math_d.fma(grd2, gro0, arith.negf(arith.mulf(grd0, gro2)))
                            cz = math_d.fma(grd0, gro1, arith.negf(arith.mulf(grd1, gro0)))
                            dist2 = math_d.fma(cx, cx, math_d.fma(cy, cy, arith.mulf(cz, cz)))
                            raw_a = arith.mulf(
                                op_attr,
                                _ptx_ex2_approx(arith.mulf(c_neg_half_log2e, dist2)),
                            )
                            alpha = arith.select(
                                arith.cmpf(arith.CmpFPredicate.OLT, raw_a, c_max_alpha),
                                raw_a,
                                c_max_alpha,
                            )
                            hit = arith.andi(
                                arith.cmpf(arith.CmpFPredicate.OGE, t_hit, c0_f32),
                                arith.cmpf(arith.CmpFPredicate.OGE, alpha, c_alpha_thr),
                            )
                            next_T = arith.mulf(cur_T, arith.subf(c1_f32, alpha))
                            above = arith.cmpf(arith.CmpFPredicate.OGT, next_T, c_trans_thr)
                            keep = arith.andi(arith.andi(cur_alive, hit), above)
                            if_keep = scf.IfOp(keep, pix_state_tys, has_else=True)
                            with ir.InsertionPoint(if_keep.then_block):
                                fac = arith.mulf(alpha, cur_T)
                                acc_new: list[ir.Value] = []
                                for c in range(cdim):
                                    if use_hit_distance and c == cdim - 1:
                                        hv0 = arith.mulf(
                                            arith.mulf(_ld_attr(sc_off), grd0),
                                            t_hit,
                                        )
                                        hv1 = arith.mulf(
                                            arith.mulf(_ld_attr(sc_off + 1), grd1),
                                            t_hit,
                                        )
                                        hv2 = arith.mulf(
                                            arith.mulf(_ld_attr(sc_off + 2), grd2),
                                            t_hit,
                                        )
                                        cv = math_d.sqrt(
                                            math_d.fma(
                                                hv0,
                                                hv0,
                                                math_d.fma(hv1, hv1, arith.mulf(hv2, hv2)),
                                            )
                                        )
                                    else:
                                        cv = _ld_attr(13 + c)
                                    acc_new.append(math_d.fma(fac, cv, cur_acc[c]))
                                nor_new: list[ir.Value] = []
                                if return_normals:
                                    nr02 = _ld_attr(nor_off)
                                    nr12 = _ld_attr(nor_off + 1)
                                    nr22 = _ld_attr(nor_off + 2)
                                    ndot = math_d.fma(
                                        nr02,
                                        rd0,
                                        math_d.fma(nr12, rd1, arith.mulf(nr22, rd2)),
                                    )
                                    sign_n = arith.select(
                                        arith.cmpf(arith.CmpFPredicate.OGT, ndot, c0_f32),
                                        cm1_f32,
                                        c1_f32,
                                    )
                                    fs = arith.mulf(fac, sign_n)
                                    nor_new = [
                                        math_d.fma(fs, nr02, cur_nor[0]),
                                        math_d.fma(fs, nr12, cur_nor[1]),
                                        math_d.fma(fs, nr22, cur_nor[2]),
                                    ]
                                scf.yield_(
                                    [
                                        next_T,
                                        arith.addi(batch_off, k_cur),
                                        arith.addi(cur_cnt, c1_i32),
                                        c1_i1,
                                        *acc_new,
                                        *nor_new,
                                    ]
                                )
                            with ir.InsertionPoint(if_keep.else_block):
                                # A rejected hit terminates this ray. A miss leaves it unchanged.
                                alive = arith.select(hit, c0_i1, cur_alive)
                                scf.yield_([cur_T, cur_last, cur_cnt, alive, *cur_acc, *cur_nor])
                            p_states_out.extend(if_keep.results)
                        scf.yield_([next_mask, *p_states_out])
                    scf.yield_(list(k_loop.results[1:]))
                result = list(halves.results)
                for p in range(n_pix):
                    alive = p * pix_st_len + 3
                    result[alive] = arith.andi(result[alive], valid_batch)
                return result

            if n_isects > 0:
                init_active = (
                    _ptx_vote_any(_thr_alive(init_st))
                    if is_t8
                    else _ptx_bar_red_or_cta(_thr_alive(init_st))
                )
                has_work = arith.andi(arith.cmpi(arith.CmpIPredicate.slt, start, end), init_active)
                if_work = scf.IfOp(has_work, all_state_tys, has_else=True)
                with ir.InsertionPoint(if_work.then_block):
                    if use_aos:
                        assert pf_ir is not None
                        warp_aos_base_t8 = (
                            arith.muli(warp, arith.constant(i32, 2 * chunk_sz)) if is_t8 else c0_i32
                        )

                        def _issue_fwd_aos_chunk(buf_slot: ir.Value, b_start_v: ir.Value) -> None:
                            if is_t8:
                                lane_g = arith.andi(lane, arith.constant(i32, 15))
                                half = arith.shrui(lane, arith.constant(i32, 4))
                                is_h0 = arith.cmpi(arith.CmpIPredicate.eq, half, c0_i32)
                                g_pos = arith.addi(b_start_v, lane_g)
                                in_rng = arith.cmpi(arith.CmpIPredicate.slt, g_pos, end)
                                if_fg = scf.IfOp(in_rng, [i32], has_else=True)
                                with ir.InsertionPoint(if_fg.then_block):
                                    scf.yield_(
                                        [memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])]
                                    )
                                with ir.InsertionPoint(if_fg.else_block):
                                    scf.yield_([cm1_i32])
                                flat_g = if_fg.results[0]
                                buf_off = arith.addi(
                                    warp_aos_base_t8, arith.muli(buf_slot, c_chunk_i32)
                                )
                                s_slot = arith.index_cast(idx_ty, arith.addi(buf_off, lane_g))
                                if_h0 = scf.IfOp(is_h0)
                                with ir.InsertionPoint(if_h0.then_block):
                                    memref_d.store(flat_g, s_idx_ir, [s_slot])
                                    scf.yield_([])
                                if_pg = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.sge, flat_g, c0_i32)
                                )
                                with ir.InsertionPoint(if_pg.then_block):
                                    sf_base = arith.muli(
                                        s_slot, arith.constant(idx_ty, smem_stride)
                                    )
                                    gf_base = arith.muli(
                                        arith.extsi(i64, flat_g),
                                        arith.constant(i64, fwd_stride),
                                    )
                                    for v_i in range(0, n_vecs, 2):
                                        if v_i + 1 < n_vecs:
                                            v_off = arith.select(
                                                is_h0,
                                                arith.constant(i32, v_i * 4),
                                                arith.constant(i32, (v_i + 1) * 4),
                                            )
                                            _ptx_cp_async_16(
                                                s_attr_ir,
                                                arith.addi(
                                                    sf_base, arith.index_cast(idx_ty, v_off)
                                                ),
                                                pf_ir,
                                                arith.addi(gf_base, arith.extsi(i64, v_off)),
                                            )
                                        else:
                                            if_ev = scf.IfOp(is_h0)
                                            with ir.InsertionPoint(if_ev.then_block):
                                                _ptx_cp_async_16(
                                                    s_attr_ir,
                                                    arith.addi(
                                                        sf_base, arith.constant(idx_ty, v_i * 4)
                                                    ),
                                                    pf_ir,
                                                    arith.addi(
                                                        gf_base, arith.constant(i64, v_i * 4)
                                                    ),
                                                )
                                                scf.yield_([])
                                    scf.yield_([])
                                _ptx_cp_async_commit()
                                return

                            buf_off = arith.muli(buf_slot, c_chunk_i32)
                            # All 8 warps cooperate across 64 Gaussians: 2 halves x 4 sub-warps.
                            half_f = arith.shrui(warp, arith.constant(i32, 2))
                            sub_w = arith.andi(warp, arith.constant(i32, 3))
                            sub_w_idx = arith.index_cast(idx_ty, sub_w)
                            slot_local = arith.addi(
                                arith.muli(half_f, arith.constant(i32, 32)), lane
                            )
                            g_pos = arith.addi(b_start_v, slot_local)
                            in_rng = arith.cmpi(arith.CmpIPredicate.slt, g_pos, end)
                            if_fg = scf.IfOp(in_rng, [i32], has_else=True)
                            with ir.InsertionPoint(if_fg.then_block):
                                scf.yield_(
                                    [memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])]
                                )
                            with ir.InsertionPoint(if_fg.else_block):
                                scf.yield_([cm1_i32])
                            flat_g = if_fg.results[0]
                            s_slot = arith.index_cast(idx_ty, arith.addi(buf_off, slot_local))
                            is_sw0 = arith.cmpi(arith.CmpIPredicate.eq, sub_w, c0_i32)
                            if_sw0 = scf.IfOp(is_sw0)
                            with ir.InsertionPoint(if_sw0.then_block):
                                memref_d.store(flat_g, s_idx_ir, [s_slot])
                                scf.yield_([])
                            if_pg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, flat_g, c0_i32))
                            with ir.InsertionPoint(if_pg.then_block):
                                sf_base = arith.muli(s_slot, arith.constant(idx_ty, smem_stride))
                                gf_base = arith.muli(
                                    arith.extsi(i64, flat_g),
                                    arith.constant(i64, fwd_stride),
                                )
                                _ptx_cp_async_16(
                                    s_attr_ir,
                                    arith.addi(
                                        sf_base, arith.muli(sub_w_idx, arith.constant(idx_ty, 4))
                                    ),
                                    pf_ir,
                                    arith.addi(
                                        gf_base,
                                        arith.muli(arith.extsi(i64, sub_w), arith.constant(i64, 4)),
                                    ),
                                )
                                for extra_v in range(4, n_vecs):
                                    if_ev = scf.IfOp(
                                        arith.cmpi(
                                            arith.CmpIPredicate.eq,
                                            sub_w,
                                            arith.constant(i32, extra_v - 4),
                                        )
                                    )
                                    with ir.InsertionPoint(if_ev.then_block):
                                        _ptx_cp_async_16(
                                            s_attr_ir,
                                            arith.addi(
                                                sf_base, arith.constant(idx_ty, extra_v * 4)
                                            ),
                                            pf_ir,
                                            arith.addi(gf_base, arith.constant(i64, extra_v * 4)),
                                        )
                                        scf.yield_([])
                                scf.yield_([])
                            _ptx_cp_async_commit()

                        _issue_fwd_aos_chunk(c0_i32, start)
                        _ptx_cp_async_wait_all()
                        if is_t8:
                            _ptx_bar_warp_sync()
                        else:
                            gpu_d.barrier()

                        w_types = [i32, i32, i1, *all_state_tys]
                        w_loop = scf.WhileOp(w_types, [start, c0_i32, c1_i1, *init_st])
                        w_before = w_loop.before.blocks.append(*w_types)
                        with ir.InsertionPoint(w_before):
                            w_cond = arith.andi(
                                arith.cmpi(arith.CmpIPredicate.slt, w_before.arguments[0], end),
                                w_before.arguments[2],
                            )
                            scf.condition(w_cond, list(w_before.arguments))

                        w_after = w_loop.after.blocks.append(*w_types)
                        with ir.InsertionPoint(w_after):
                            b_start = w_after.arguments[0]
                            cur_buf = w_after.arguments[1]
                            w_pix_init = list(w_after.arguments[3:])
                            next_b_start = arith.addi(b_start, c_chunk_i32)
                            nxt_buf = arith.xori(cur_buf, c1_i32)
                            has_next = arith.cmpi(arith.CmpIPredicate.slt, next_b_start, end)
                            if_pref = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_pref.then_block):
                                _issue_fwd_aos_chunk(nxt_buf, next_b_start)
                                scf.yield_([])
                            rem = arith.subi(end, b_start)
                            batch_len = arith.select(
                                arith.cmpi(arith.CmpIPredicate.slt, rem, c_chunk_i32),
                                rem,
                                c_chunk_i32,
                            )
                            cur_buf_off = (
                                arith.addi(warp_aos_base_t8, arith.muli(cur_buf, c_chunk_i32))
                                if is_t8
                                else arith.muli(cur_buf, c_chunk_i32)
                            )
                            k_res = _emit_k_loop(
                                w_pix_init, batch_len, arith.subi(b_start, start), cur_buf_off
                            )
                            if_hn = scf.IfOp(has_next, [i1], has_else=True)
                            with ir.InsertionPoint(if_hn.then_block):
                                _ptx_cp_async_wait_all()
                                if is_t8:
                                    _ptx_bar_warp_sync()
                                    scf.yield_([_ptx_vote_any(_thr_alive(k_res))])
                                else:
                                    scf.yield_([_ptx_bar_red_or_cta(_thr_alive(k_res))])
                            with ir.InsertionPoint(if_hn.else_block):
                                scf.yield_([c0_i1])
                            next_active = if_hn.results[0]
                            if use_split:
                                assert (
                                    ckpt_cnt_ir is not None
                                    and ckpt_meta_ir is not None
                                    and ckpt_buf_ir is not None
                                    and s_ckpt_ir is not None
                                )
                                rel_next = arith.subi(next_b_start, start)
                                at_bnd = arith.cmpi(
                                    arith.CmpIPredicate.eq,
                                    arith.andi(rel_next, arith.constant(i32, split_stride - 1)),
                                    c0_i32,
                                )
                                ck_planes = [
                                    k_res[0],
                                    *k_res[4 : 4 + cdim],
                                    *(k_res[4 + cdim : 4 + cdim + 3] if return_normals else ()),
                                ]
                                _mlir_splitk_store_planes(
                                    arith.andi(arith.andi(has_next, next_active), at_bnd),
                                    tile_global,
                                    rel_next,
                                    ck_planes,
                                    ckpt_cnt_ir,
                                    ckpt_meta_ir,
                                    ckpt_buf_ir,
                                    s_ckpt_ir,
                                    tid_i32,
                                    warp,
                                    lane,
                                    split_max_ckpts,
                                )
                            scf.yield_([next_b_start, nxt_buf, next_active, *k_res])
                        scf.yield_(list(w_loop.results[3:]))
                    else:
                        assert (
                            m_ir is not None
                            and q_ir is not None
                            and s_ir is not None
                            and col_ir is not None
                            and opa_ir is not None
                        )
                        w_types = [i32, i1, *all_state_tys]
                        w_loop = scf.WhileOp(w_types, [start, c1_i1, *init_st])
                        w_before = w_loop.before.blocks.append(*w_types)
                        with ir.InsertionPoint(w_before):
                            w_cond = arith.andi(
                                arith.cmpi(arith.CmpIPredicate.slt, w_before.arguments[0], end),
                                w_before.arguments[1],
                            )
                            scf.condition(w_cond, list(w_before.arguments))

                        w_after = w_loop.after.blocks.append(*w_types)
                        with ir.InsertionPoint(w_after):
                            b_start = w_after.arguments[0]
                            w_pix_init = list(w_after.arguments[2:])
                            rem = arith.subi(end, b_start)
                            batch_len = arith.select(
                                arith.cmpi(arith.CmpIPredicate.slt, rem, c_chunk_i32),
                                rem,
                                c_chunk_i32,
                            )
                            pf_tid_i32 = lane if is_t8 else tid_i32
                            pf_tid_idx = lane_idx if is_t8 else tid

                            def _st_attr(row: int, val: ir.Value) -> None:
                                if is_t8:
                                    base_s = arith.addi(warp_attr_base_t8, pf_tid_idx)
                                    s_off = (
                                        base_s
                                        if row == 0
                                        else arith.addi(
                                            base_s, arith.constant(idx_ty, row * chunk_sz)
                                        )
                                    )
                                else:
                                    s_off = (
                                        pf_tid_idx
                                        if row == 0
                                        else arith.addi(
                                            arith.constant(idx_ty, row * chunk_sz), pf_tid_idx
                                        )
                                    )
                                memref_d.store(val, s_attr_ir, [s_off])

                            if_pf = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.slt, pf_tid_i32, batch_len)
                            )
                            with ir.InsertionPoint(if_pf.then_block):
                                flat_g = memref_d.load(
                                    fid_ir,
                                    [arith.index_cast(idx_ty, arith.addi(b_start, pf_tid_i32))],
                                )
                                s_idx_dst = (
                                    arith.index_cast(
                                        idx_ty, arith.addi(warp_idx_base_t8, pf_tid_i32)
                                    )
                                    if is_t8
                                    else pf_tid_idx
                                )
                                memref_d.store(flat_g, s_idx_ir, [s_idx_dst])
                                if_pg = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.sge, flat_g, c0_i32)
                                )
                                with ir.InsertionPoint(if_pg.then_block):
                                    g_bn_idx = arith.index_cast(
                                        idx_ty,
                                        arith.addi(
                                            b_off_i32,
                                            arith.remui(flat_g, arith.constant(i32, N)),
                                        ),
                                    )
                                    flat_g_idx = arith.index_cast(idx_ty, flat_g)
                                    q4 = arith.muli(g_bn_idx, arith.constant(idx_ty, 4))
                                    qw = memref_d.load(q_ir, [q4])
                                    qx = memref_d.load(
                                        q_ir, [arith.addi(q4, arith.constant(idx_ty, 1))]
                                    )
                                    qy = memref_d.load(
                                        q_ir, [arith.addi(q4, arith.constant(idx_ty, 2))]
                                    )
                                    qz = memref_d.load(
                                        q_ir, [arith.addi(q4, arith.constant(idx_ty, 3))]
                                    )
                                    (
                                        _,
                                        _,
                                        _,
                                        _,
                                        _,
                                        r00,
                                        r01,
                                        r02,
                                        r10,
                                        r11,
                                        r12,
                                        r20,
                                        r21,
                                        r22,
                                    ) = _mlir_quat_to_rot(qw, qx, qy, qz)

                                    g3 = arith.muli(g_bn_idx, arith.constant(idx_ty, 3))
                                    s0 = memref_d.load(s_ir, [g3])
                                    s1 = memref_d.load(
                                        s_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                    )
                                    s2 = memref_d.load(
                                        s_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                    )
                                    is0 = _ptx_rcp_approx(
                                        arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OGT, s0, c_s_eps),
                                            s0,
                                            c_s_eps,
                                        )
                                    )
                                    is1 = _ptx_rcp_approx(
                                        arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OGT, s1, c_s_eps),
                                            s1,
                                            c_s_eps,
                                        )
                                    )
                                    is2 = _ptx_rcp_approx(
                                        arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OGT, s2, c_s_eps),
                                            s2,
                                            c_s_eps,
                                        )
                                    )
                                    rs00, rs01, rs02 = (
                                        arith.mulf(r00, is0),
                                        arith.mulf(r10, is0),
                                        arith.mulf(r20, is0),
                                    )
                                    rs10, rs11, rs12 = (
                                        arith.mulf(r01, is1),
                                        arith.mulf(r11, is1),
                                        arith.mulf(r21, is1),
                                    )
                                    rs20, rs21, rs22 = (
                                        arith.mulf(r02, is2),
                                        arith.mulf(r12, is2),
                                        arith.mulf(r22, is2),
                                    )
                                    for row_i, val_rs in enumerate(
                                        (rs00, rs01, rs02, rs10, rs11, rs12, rs20, rs21, rs22)
                                    ):
                                        _st_attr(row_i, val_rs)

                                    m0 = memref_d.load(m_ir, [g3])
                                    m1 = memref_d.load(
                                        m_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                    )
                                    m2 = memref_d.load(
                                        m_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                    )
                                    if pinhole_inline:
                                        assert pin_ro is not None
                                        dm0 = arith.subf(pin_ro[0], m0)
                                        dm1 = arith.subf(pin_ro[1], m1)
                                        dm2 = arith.subf(pin_ro[2], m2)
                                        _st_attr(
                                            9,
                                            math_d.fma(
                                                rs00,
                                                dm0,
                                                math_d.fma(rs01, dm1, arith.mulf(rs02, dm2)),
                                            ),
                                        )
                                        _st_attr(
                                            10,
                                            math_d.fma(
                                                rs10,
                                                dm0,
                                                math_d.fma(rs11, dm1, arith.mulf(rs12, dm2)),
                                            ),
                                        )
                                        _st_attr(
                                            11,
                                            math_d.fma(
                                                rs20,
                                                dm0,
                                                math_d.fma(rs21, dm1, arith.mulf(rs22, dm2)),
                                            ),
                                        )
                                    else:
                                        _st_attr(9, m0)
                                        _st_attr(10, m1)
                                        _st_attr(11, m2)

                                    _st_attr(12, memref_d.load(opa_ir, [flat_g_idx]))
                                    gc_b = (
                                        flat_g_idx
                                        if cdim == 1
                                        else arith.muli(flat_g_idx, arith.constant(idx_ty, cdim))
                                    )
                                    for c in range(n_col_stored):
                                        _st_attr(
                                            13 + c,
                                            memref_d.load(
                                                col_ir,
                                                [
                                                    gc_b
                                                    if c == 0
                                                    else arith.addi(gc_b, arith.constant(idx_ty, c))
                                                ],
                                            ),
                                        )
                                    if return_normals:
                                        _st_attr(nor_off, r02)
                                        _st_attr(nor_off + 1, r12)
                                        _st_attr(nor_off + 2, r22)
                                    if use_hit_distance:
                                        _st_attr(sc_off, s0)
                                        _st_attr(sc_off + 1, s1)
                                        _st_attr(sc_off + 2, s2)
                                    scf.yield_([])
                                scf.yield_([])

                            if is_t8:
                                _ptx_bar_warp_sync()
                            else:
                                gpu_d.barrier()
                            k_res = _emit_k_loop(
                                w_pix_init, batch_len, arith.subi(b_start, start), None
                            )
                            if is_t8:
                                _ptx_bar_warp_sync()
                                next_active = _ptx_vote_any(_thr_alive(k_res))
                            else:
                                next_active = _ptx_bar_red_or_cta(_thr_alive(k_res))
                            scf.yield_([arith.addi(b_start, c_chunk_i32), next_active, *k_res])
                        scf.yield_(list(w_loop.results[2:]))
                with ir.InsertionPoint(if_work.else_block):
                    scf.yield_(init_st)
                final_all_st = list(if_work.results)
            else:
                final_all_st = init_st

            bg_vals: list[ir.Value] = []
            if has_bg:
                bg_base = (
                    arith.index_cast(idx_ty, img_id)
                    if cdim == 1
                    else arith.muli(arith.index_cast(idx_ty, img_id), arith.constant(idx_ty, cdim))
                )
                bg_vals = [
                    memref_d.load(
                        bg_ir,
                        [bg_base if c == 0 else arith.addi(bg_base, arith.constant(idx_ty, c))],
                    )
                    for c in range(cdim)
                ]

            for p in range(n_pix):
                if_st = scf.IfOp(pix_ins[p])
                with ir.InsertionPoint(if_st.then_block):
                    pst = final_all_st[p * pix_st_len : (p + 1) * pix_st_len]
                    T_f, last_f, cnt_f = pst[0], pst[1], pst[2]
                    acc_f = pst[4 : 4 + cdim]
                    nor_f = pst[4 + cdim :]
                    pix_p = pix_idxs[p]
                    base_c = pix_p if cdim == 1 else arith.muli(pix_p, arith.constant(idx_ty, cdim))
                    for c in range(cdim):
                        val_c = math_d.fma(T_f, bg_vals[c], acc_f[c]) if has_bg else acc_f[c]
                        memref_d.store(
                            val_c,
                            out_rgb_ir,
                            [base_c if c == 0 else arith.addi(base_c, arith.constant(idx_ty, c))],
                        )
                    memref_d.store(arith.subf(c1_f32, T_f), out_alpha_ir, [pix_p])
                    if return_normals:
                        p3 = arith.muli(pix_p, arith.constant(idx_ty, 3))
                        memref_d.store(nor_f[0], out_nor_ir, [p3])
                        memref_d.store(
                            nor_f[1], out_nor_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]
                        )
                        memref_d.store(
                            nor_f[2], out_nor_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]
                        )
                    if save_bwd_state:
                        memref_d.store(T_f, out_ft_ir, [pix_p])
                    memref_d.store(last_f, out_ll_ir, [pix_p])
                    memref_d.store(cnt_f, out_cnt_ir, [pix_p])
                    scf.yield_([])

            if use_split:
                assert tile_lseg_ir is not None and s_ckpt_ir is not None
                if_lseg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_lseg.then_block):
                    memref_d.store(
                        memref_d.load(s_ckpt_ir, [arith.constant(idx_ty, 1)]),
                        tile_lseg_ir,
                        [arith.index_cast(idx_ty, tile_global)],
                    )
                    scf.yield_([])

            if not return_normals or not save_bwd_state:
                is_t0 = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.eq, bid_val, c0_i32),
                    arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32),
                )
                if_z0 = scf.IfOp(is_t0)
                with ir.InsertionPoint(if_z0.then_block):
                    z0 = arith.constant(idx_ty, 0)
                    if not return_normals:
                        memref_d.store(c0_f32, out_nor_ir, [z0])
                    if not save_bwd_state:
                        memref_d.store(c0_f32, out_ft_ir, [z0])
                    scf.yield_([])

        _run_fwd_eval3d(*ro_refs, *out_refs, *scratch_refs, tile_global_arg)

    call_inputs = (
        (packed_fwd_1d, ro_1d, rd_1d, rv_1d, off_1d, fid_1d, bg_1d, msk_1d, pc_1d)
        if use_aos
        else (
            m_1d,
            q_1d,
            s_1d,
            col_1d,
            opa_1d,
            ro_1d,
            rd_1d,
            rv_1d,
            off_1d,
            fid_1d,
            bg_1d,
            msk_1d,
            pc_1d,
        )
    )
    if has_to:
        assert tile_order_1d is not None
        call_inputs = (*call_inputs, tile_order_1d)
    if use_split:
        call_inputs = (*call_inputs, lax.optimization_barrier(jnp.zeros((1,), dtype=jnp.int32)))
    if is_t8:
        scratch_types = (
            (
                plgpu.SMEM((4 * 2 * chunk_sz,), jnp.int32),
                plgpu.SMEM((4 * 2 * chunk_sz * smem_stride,), jnp.float32),
            )
            if use_aos
            else (
                plgpu.SMEM((4 * chunk_sz,), jnp.int32),
                plgpu.SMEM((4 * n_attr * chunk_sz,), jnp.float32),
            )
        )
    else:
        scratch_types = (
            (
                plgpu.SMEM((2 * chunk_sz,), jnp.int32),
                plgpu.SMEM((2 * chunk_sz * smem_stride,), jnp.float32),
                *((plgpu.SMEM((2,), jnp.int32),) if use_split else ()),
            )
            if use_aos
            else (
                plgpu.SMEM((chunk_sz,), jnp.int32),
                plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
            )
        )
    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels * 3 if return_normals else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels if save_bwd_state else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.int32),
            jax.ShapeDtypeStruct((pixels,), jnp.int32),
            *(
                (
                    jax.ShapeDtypeStruct((1,), jnp.int32),
                    jax.ShapeDtypeStruct((split_max_ckpts * 2,), jnp.int32),
                    jax.ShapeDtypeStruct((split_max_ckpts * n_ck_ch * 256,), jnp.float32),
                    jax.ShapeDtypeStruct((total_tiles,), jnp.int32),
                )
                if use_split
                else ()
            ),
        ),
        grid=(cdiv(total_tiles, 4),) if is_t8 else (total_tiles,),
        input_output_aliases={n_ro: 6} if use_split else {},
        scratch_types=scratch_types,
        num_threads=1 if is_t8 else 2,
        uninit_outputs=True,
        pdl_wait=True,
        pdl_launch=True,
    )(*call_inputs)
