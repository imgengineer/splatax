"""Pallas Mosaic GPU Eval3D world-space ray-Gaussian forward & analytical backward rasterizer."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.experimental.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, scf
from jaxlib.mlir.dialects import gpu as gpu_d
from jaxlib.mlir.dialects import math as math_d
from jaxlib.mlir.dialects import memref as memref_d

from .._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from .._math import _normalize_backgrounds, _normalize_tile_masks
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _extract_splat,
    _mlir_flush_chunk_grads,
    _mlir_reduce_bg_and_last,
    _mlir_warp_reduce_and_store_chunk,
    _ptx_bar_red_or,
    _ptx_ex2_approx,
    _ptx_rcp_approx,
    _ptx_rsqrt_approx,
    _ptx_vote_any,
    mgpu_any_cta,
    mgpu_arange,
    mgpu_atomic_add,
    mgpu_call,
    mgpu_flush_smem_atomics,
    mgpu_full,
    mgpu_load,
    mgpu_prefetch_chunk_to_smem,
    mgpu_program_id,
    mgpu_smem_load_scalar,
    mgpu_store,
    mgpu_warp_reduce_store_pack,
    mgpu_zero_buffers,
    mgpu_zeros,
)

_NEG_HALF_LOG2E: float = -0.7213475204444817
_FWD_CHUNK_EVAL3D: int = 32
_FWD_FUSED_CHUNK_EVAL3D: int = 64
_BWD_CHUNK_EVAL3D: int = 32


def _subtile_shape(tile_size: int, target_h: int, target_w: int) -> tuple[int, int, int, int]:
    sub_h = min(tile_size, target_h)
    sub_w = min(tile_size, target_w)
    return sub_h, sub_w, tile_size // sub_h, tile_size // sub_w


def _mlir_quat_to_rot(
    qw: ir.Value, qx: ir.Value, qy: ir.Value, qz: ir.Value
) -> tuple[ir.Value, ...]:
    """Convert unit/unnormalized quaternion (w, x, y, z) to normalized parts and 3x3 rotmat."""
    f32 = ir.F32Type.get()
    c1 = arith.constant(f32, 1.0)
    c2 = arith.constant(f32, 2.0)
    c_eps = arith.constant(f32, 1e-12)
    norm2 = arith.addf(
        arith.addf(arith.mulf(qw, qw), arith.mulf(qx, qx)),
        arith.addf(arith.mulf(qy, qy), arith.mulf(qz, qz)),
    )
    q_inv = _ptx_rsqrt_approx(
        arith.select(arith.cmpf(arith.CmpFPredicate.OGT, norm2, c_eps), norm2, c_eps)
    )
    w = arith.mulf(qw, q_inv)
    x = arith.mulf(qx, q_inv)
    y = arith.mulf(qy, q_inv)
    z = arith.mulf(qz, q_inv)
    yy = arith.mulf(y, y)
    zz = arith.mulf(z, z)
    xx = arith.mulf(x, x)
    xy = arith.mulf(x, y)
    xz = arith.mulf(x, z)
    yz = arith.mulf(y, z)
    wx = arith.mulf(w, x)
    wy = arith.mulf(w, y)
    wz = arith.mulf(w, z)
    r00 = arith.subf(c1, arith.mulf(c2, arith.addf(yy, zz)))
    r01 = arith.mulf(c2, arith.subf(xy, wz))
    r02 = arith.mulf(c2, arith.addf(xz, wy))
    r10 = arith.mulf(c2, arith.addf(xy, wz))
    r11 = arith.subf(c1, arith.mulf(c2, arith.addf(xx, zz)))
    r12 = arith.mulf(c2, arith.subf(yz, wx))
    r20 = arith.mulf(c2, arith.subf(xz, wy))
    r21 = arith.mulf(c2, arith.addf(yz, wx))
    r22 = arith.subf(c1, arith.mulf(c2, arith.addf(xx, yy)))
    return q_inv, w, x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22


def _backward_eval3d_pallas_fused(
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
    ft_1d: Array,
    ll_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    v_rnor_1d: Array,
    zero_bufs: tuple[Array, ...],
    *,
    zero_sizes: list[int],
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
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Fused MLIR per-warp 8x8 quadrant backward kernel for 16x16 Eval3D tiles and cdim <= 4."""
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    chunk_sz = _BWD_CHUNK_EVAL3D
    col_attr_chs = [c for c in range(cdim) if not (use_hit_distance and c == cdim - 1)]
    col_row_map = {c: 11 + j for j, c in enumerate(col_attr_chs)}
    n_attr = 11 + len(col_attr_chs)
    n_fields = 11 + len(col_attr_chs)
    n_ro = 17
    n_grad_bufs = len(zero_sizes)
    last_isect = max(n_isects - 1, 0)

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_grad_bufs : n_ro + 2 * n_grad_bufs]
        scratch_refs = k_args[n_ro + 2 * n_grad_bufs :]
        tile_global_arg = mgpu_program_id(0)

        arg_types: tuple[object, ...] = (
            *((_REF_RO,) * n_ro),
            *((_REF_RW,) * n_grad_bufs),
            *((plgpu.RefType(),) * len(scratch_refs)),
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_bwd_eval3d(ctx, *ir_args):
            del ctx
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
                ft_ir,
                ll_ir,
                vrgb_ir,
                va_ir,
                vnor_ir,
            ) = ir_args[:n_ro]
            g_out = ir_args[n_ro : n_ro + n_grad_bufs]
            g_m_ir, g_q_ir, g_s_ir, g_col_ir, g_opa_ir = g_out[:5]
            g_bg_ir = g_out[5] if has_bg else None

            smem_ir = ir_args[n_ro + n_grad_bufs : -1]
            s_idx_ir, s_attr_ir, s_grad_ir, s_whit_ir, s_wmax_ir = smem_ir[:5]
            s_wbg_ir = smem_ir[5] if has_bg else None
            tile_global = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            warp = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_idx = arith.index_cast(idx_ty, warp)
            lane_idx = arith.index_cast(idx_ty, lane)

            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            c32_i32 = arith.constant(i32, chunk_sz)
            c_w_idx = arith.constant(idx_ty, width)
            c_h_idx = arith.constant(idx_ty, height)

            c0_f32 = arith.constant(f32, 0.0)
            c05_f32 = arith.constant(f32, 0.5)
            c1_f32 = arith.constant(f32, 1.0)
            cm05_f32 = arith.constant(f32, -0.5)
            cm1_f32 = arith.constant(f32, -1.0)
            cm2_f32 = arith.constant(f32, -2.0)
            c2_f32 = arith.constant(f32, 2.0)
            c_neg_half_log2e = arith.constant(f32, float(_NEG_HALF_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_min_oma = arith.constant(f32, float(MIN_ONE_MINUS_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_s_eps = arith.constant(f32, 1e-8)
            c_hd_eps = arith.constant(f32, 1e-12)
            c_grd_eps = arith.constant(f32, 1e-16)

            img_id = arith.divui(tile_global, arith.constant(i32, num_tiles_per_img))
            b_idx = arith.divui(img_id, arith.constant(i32, C))
            b_off_i32 = arith.muli(b_idx, arith.constant(i32, N))
            tile_local = arith.remui(tile_global, arith.constant(i32, num_tiles_per_img))
            ty = arith.divui(tile_local, arith.constant(i32, tw))
            tx = arith.remui(tile_local, arith.constant(i32, tw))

            # Horizontal 2-pixel pairing inside 4 8x8 quadrants
            wx = arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8))
            wy = arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 8))
            lx0 = arith.muli(arith.andi(lane, arith.constant(i32, 3)), arith.constant(i32, 2))
            ly = arith.shrui(lane, arith.constant(i32, 2))
            px0_i = arith.addi(arith.addi(arith.muli(tx, arith.constant(i32, 16)), wx), lx0)
            px1_i = arith.addi(px0_i, c1_i32)
            py_i = arith.addi(arith.addi(arith.muli(ty, arith.constant(i32, 16)), wy), ly)

            in_y = arith.cmpi(arith.CmpIPredicate.slt, py_i, arith.constant(i32, height))
            in0 = arith.andi(
                in_y, arith.cmpi(arith.CmpIPredicate.slt, px0_i, arith.constant(i32, width))
            )
            in1 = arith.andi(
                in_y, arith.cmpi(arith.CmpIPredicate.slt, px1_i, arith.constant(i32, width))
            )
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
            pix1_idx = arith.addi(pix0_idx, arith.constant(idx_ty, 1))
            px0_f = arith.addf(arith.sitofp(f32, px0_i), c05_f32)
            px1_f = arith.addf(px0_f, c1_f32)
            py_f = arith.addf(arith.sitofp(f32, py_i), c05_f32)
            px_fs = (px0_f, px1_f)

            # Ray setup (shared pinhole origin + cam rotmat or per-pixel rays)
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

                pin_ro = (_ld_cam(0), _ld_cam(1), _ld_cam(2))
                cr = [_ld_cam(3 + i) for i in range(9)]
                inv_fx, inv_fy = _ld_cam(12), _ld_cam(13)
                cx_c, cy_c = _ld_cam(14), _ld_cam(15)
                dc1_raw = arith.mulf(arith.subf(py_f, cy_c), inv_fy)
                for p, in_p in enumerate((in0, in1)):
                    dc0_raw = arith.mulf(arith.subf(px_fs[p], cx_c), inv_fx)
                    inv_d = _ptx_rsqrt_approx(
                        arith.addf(
                            arith.addf(arith.mulf(dc0_raw, dc0_raw), arith.mulf(dc1_raw, dc1_raw)),
                            c1_f32,
                        )
                    )
                    dc0 = arith.mulf(dc0_raw, inv_d)
                    dc1 = arith.mulf(dc1_raw, inv_d)
                    dc2 = inv_d
                    rd0_p = arith.addf(
                        arith.addf(arith.mulf(cr[0], dc0), arith.mulf(cr[1], dc1)),
                        arith.mulf(cr[2], dc2),
                    )
                    rd1_p = arith.addf(
                        arith.addf(arith.mulf(cr[3], dc0), arith.mulf(cr[4], dc1)),
                        arith.mulf(cr[5], dc2),
                    )
                    rd2_p = arith.addf(
                        arith.addf(arith.mulf(cr[6], dc0), arith.mulf(cr[7], dc1)),
                        arith.mulf(cr[8], dc2),
                    )
                    pix_ro.append(pin_ro)
                    pix_rd.append((rd0_p, rd1_p, rd2_p))
                    pix_rok.append(in_p)
            else:
                for in_p, pix_p in ((in0, pix0_idx), (in1, pix1_idx)):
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

            tile_idx = arith.index_cast(idx_ty, tile_global)
            start = memref_d.load(off_ir, [tile_idx])
            if has_mask:
                msk_raw = memref_d.load(msk_ir, [tile_idx])
                if isinstance(msk_raw.type, ir.IntegerType) and msk_raw.type.width == 1:
                    msk_ok = msk_raw
                else:
                    msk_ok = arith.cmpi(
                        arith.CmpIPredicate.ne, msk_raw, arith.constant(msk_raw.type, 0)
                    )
            else:
                msk_ok = None

            pix_lasts: list[ir.Value] = []
            pix_tfs: list[ir.Value] = []
            pix_vas: list[ir.Value] = []
            pix_vns: list[list[ir.Value]] = []
            pix_vrs: list[list[ir.Value]] = []
            n_rn = 3 if return_normals else 0
            pix_res_tys = [f32, f32, *([f32] * (n_rn + cdim))]
            for p, (in_p, pix_p) in enumerate(((in0, pix0_idx), (in1, pix1_idx))):
                if_ll = scf.IfOp(pix_rok[p], [i32], has_else=True)
                with ir.InsertionPoint(if_ll.then_block):
                    scf.yield_([memref_d.load(ll_ir, [pix_p])])
                with ir.InsertionPoint(if_ll.else_block):
                    scf.yield_([cm1_i32])
                ml_v = if_ll.results[0]
                if msk_ok is not None:
                    ml_v = arith.select(msk_ok, ml_v, cm1_i32)
                pix_lasts.append(ml_v)

                if_in = scf.IfOp(in_p, pix_res_tys, has_else=True)
                with ir.InsertionPoint(if_in.then_block):
                    tf_p = memref_d.load(ft_ir, [pix_p])
                    va_p = memref_d.load(va_ir, [pix_p])
                    if return_normals:
                        p3 = arith.muli(pix_p, arith.constant(idx_ty, 3))
                        vn_p = [
                            memref_d.load(vnor_ir, [p3]),
                            memref_d.load(vnor_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]),
                            memref_d.load(vnor_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]),
                        ]
                    else:
                        vn_p = []
                    base_c = pix_p if cdim == 1 else arith.muli(pix_p, arith.constant(idx_ty, cdim))
                    vr_p = [
                        memref_d.load(
                            vrgb_ir,
                            [base_c if c == 0 else arith.addi(base_c, arith.constant(idx_ty, c))],
                        )
                        for c in range(cdim)
                    ]
                    scf.yield_([tf_p, va_p, *vn_p, *vr_p])
                with ir.InsertionPoint(if_in.else_block):
                    scf.yield_([c1_f32, c0_f32, *([c0_f32] * (n_rn + cdim))])
                vals = list(if_in.results)
                pix_tfs.append(vals[0])
                pix_vas.append(vals[1])
                pix_vns.append(vals[2 : 2 + n_rn] if return_normals else [c0_f32, c0_f32, c0_f32])
                pix_vrs.append(vals[2 + n_rn :])

            is_l0 = arith.cmpi(arith.CmpIPredicate.eq, lane, c0_i32)
            bg_dots, warp_max, block_max_last = _mlir_reduce_bg_and_last(
                pix_lasts=pix_lasts,
                pix_tfs=pix_tfs,
                pix_vrs=pix_vrs,
                bg_ir=bg_ir,
                g_bg_ir=g_bg_ir,
                s_wbg_ir=s_wbg_ir,
                s_wmax_ir=s_wmax_ir,
                img_id=img_id,
                tid=tid,
                tid_i32=tid_i32,
                warp_idx=warp_idx,
                is_l0=is_l0,
                cdim=cdim,
                has_bg=has_bg,
                n_isects=n_isects,
            )

            tf_vabgs = [
                arith.mulf(
                    pix_tfs[p],
                    arith.subf(pix_vas[p], bg_dots[p]) if has_bg else pix_vas[p],
                )
                for p in range(2)
            ]

            if n_isects > 0:
                assert warp_max is not None and block_max_last is not None
                flush_targets: list[tuple[bool, ir.Value, int, int]] = [
                    (True, g_m_ir, 3, 0),
                    (True, g_m_ir, 3, 1),
                    (True, g_m_ir, 3, 2),
                    (True, g_q_ir, 4, 0),
                    (True, g_q_ir, 4, 1),
                    (True, g_q_ir, 4, 2),
                    (True, g_q_ir, 4, 3),
                    (True, g_s_ir, 3, 0),
                    (True, g_s_ir, 3, 1),
                    (True, g_s_ir, 3, 2),
                    (False, g_opa_ir, 1, 0),
                    *[(False, g_col_ir, cdim, c) for c in col_attr_chs],
                ]

                n_bn_st = 6 if return_normals else 0
                st_f_cnt = 2 + 2 * cdim + n_bn_st
                iter_types = [i32, *([f32] * st_f_cnt)]
                init_vals = [
                    block_max_last,
                    pix_tfs[0],
                    pix_tfs[1],
                    *([c0_f32] * (st_f_cnt - 2)),
                ]
                w_loop = scf.WhileOp(iter_types, init_vals)
                w_before = w_loop.before.blocks.append(*iter_types)
                with ir.InsertionPoint(w_before):
                    scf.condition(
                        arith.cmpi(arith.CmpIPredicate.sge, w_before.arguments[0], c0_i32),
                        list(w_before.arguments),
                    )
                w_after = w_loop.after.blocks.append(*iter_types)
                with ir.InsertionPoint(w_after):
                    base_step = w_after.arguments[0]
                    w_floats = list(w_after.arguments[1:])

                    # 1. Clear s_whit & 4-warp cooperative prefetch (s_idx holds flat_g & g_bn)
                    memref_d.store(c0_i32, s_whit_ir, [tid])
                    p_step = arith.subi(base_step, lane)
                    g_pos = arith.addi(start, p_step)
                    p_valid = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sge, p_step, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.sle, g_pos, arith.constant(i32, last_isect)),
                    )
                    if_pvalid = scf.IfOp(p_valid, [i32], has_else=True)
                    with ir.InsertionPoint(if_pvalid.then_block):
                        scf.yield_([memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])])
                    with ir.InsertionPoint(if_pvalid.else_block):
                        scf.yield_([cm1_i32])
                    flat_g = if_pvalid.results[0]
                    p_gid_ok = arith.cmpi(arith.CmpIPredicate.sge, flat_g, c0_i32)
                    if_gbn = scf.IfOp(p_gid_ok, [i32], has_else=True)
                    with ir.InsertionPoint(if_gbn.then_block):
                        scf.yield_(
                            [arith.addi(b_off_i32, arith.remsi(flat_g, arith.constant(i32, N)))]
                        )
                    with ir.InsertionPoint(if_gbn.else_block):
                        scf.yield_([c0_i32])
                    g_bn = if_gbn.results[0]
                    flat_g_idx = arith.index_cast(idx_ty, flat_g)
                    g_bn_idx = arith.index_cast(idx_ty, g_bn)

                    def _store_attr(row: int, val: ir.Value) -> None:
                        s_off = (
                            lane_idx
                            if row == 0
                            else arith.addi(arith.constant(idx_ty, row * chunk_sz), lane_idx)
                        )
                        memref_d.store(val, s_attr_ir, [s_off])

                    # Warp 0: s_idx[0..1] + means[0..2]
                    if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32))
                    with ir.InsertionPoint(if_w0.then_block):
                        memref_d.store(flat_g, s_idx_ir, [lane_idx])
                        memref_d.store(
                            g_bn,
                            s_idx_ir,
                            [arith.addi(arith.constant(idx_ty, chunk_sz), lane_idx)],
                        )
                        if_ld0 = scf.IfOp(p_gid_ok, [f32] * 3, has_else=True)
                        with ir.InsertionPoint(if_ld0.then_block):
                            g3 = arith.muli(g_bn_idx, arith.constant(idx_ty, 3))
                            scf.yield_(
                                [
                                    memref_d.load(m_ir, [g3]),
                                    memref_d.load(
                                        m_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                    ),
                                    memref_d.load(
                                        m_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                    ),
                                ]
                            )
                        with ir.InsertionPoint(if_ld0.else_block):
                            scf.yield_([c0_f32, c0_f32, c0_f32])
                        for j in range(3):
                            _store_attr(j, if_ld0.results[j])
                        scf.yield_([])

                    # Warp 1: quats[0..3]
                    if_w1 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c1_i32))
                    with ir.InsertionPoint(if_w1.then_block):
                        if_ld1 = scf.IfOp(p_gid_ok, [f32] * 4, has_else=True)
                        with ir.InsertionPoint(if_ld1.then_block):
                            g4 = arith.muli(g_bn_idx, arith.constant(idx_ty, 4))
                            scf.yield_(
                                [
                                    memref_d.load(
                                        q_ir,
                                        [
                                            g4
                                            if j == 0
                                            else arith.addi(g4, arith.constant(idx_ty, j))
                                        ],
                                    )
                                    for j in range(4)
                                ]
                            )
                        with ir.InsertionPoint(if_ld1.else_block):
                            scf.yield_([c1_f32, c0_f32, c0_f32, c0_f32])
                        for j in range(4):
                            _store_attr(3 + j, if_ld1.results[j])
                        scf.yield_([])

                    # Warp 2: scales[0..2] + opa
                    if_w2 = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 2))
                    )
                    with ir.InsertionPoint(if_w2.then_block):
                        if_ld2 = scf.IfOp(p_gid_ok, [f32] * 4, has_else=True)
                        with ir.InsertionPoint(if_ld2.then_block):
                            g3 = arith.muli(g_bn_idx, arith.constant(idx_ty, 3))
                            scf.yield_(
                                [
                                    memref_d.load(s_ir, [g3]),
                                    memref_d.load(
                                        s_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                    ),
                                    memref_d.load(
                                        s_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                    ),
                                    memref_d.load(opa_ir, [flat_g_idx]),
                                ]
                            )
                        with ir.InsertionPoint(if_ld2.else_block):
                            scf.yield_([c1_f32, c1_f32, c1_f32, c0_f32])
                        for j in range(4):
                            _store_attr(7 + j, if_ld2.results[j])
                        scf.yield_([])

                    # Warp 3: col for col_attr_chs
                    if col_attr_chs:
                        if_w3 = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 3))
                        )
                        with ir.InsertionPoint(if_w3.then_block):
                            if_ld3 = scf.IfOp(p_gid_ok, [f32] * len(col_attr_chs), has_else=True)
                            with ir.InsertionPoint(if_ld3.then_block):
                                gc_b = (
                                    flat_g_idx
                                    if cdim == 1
                                    else arith.muli(flat_g_idx, arith.constant(idx_ty, cdim))
                                )
                                scf.yield_(
                                    [
                                        memref_d.load(
                                            col_ir,
                                            [
                                                gc_b
                                                if c == 0
                                                else arith.addi(gc_b, arith.constant(idx_ty, c))
                                            ],
                                        )
                                        for c in col_attr_chs
                                    ]
                                )
                            with ir.InsertionPoint(if_ld3.else_block):
                                scf.yield_([c0_f32] * len(col_attr_chs))
                            for j in range(len(col_attr_chs)):
                                _store_attr(11 + j, if_ld3.results[j])
                            scf.yield_([])

                    gpu_d.barrier()

                    # 2. Inner reverse loop guarded by warp_max
                    in_tys = [f32] * st_f_cnt
                    raw_low = arith.subi(base_step, arith.constant(i32, chunk_sz - 1))
                    chunk_low = arith.select(
                        arith.cmpi(arith.CmpIPredicate.sgt, raw_low, c0_i32), raw_low, c0_i32
                    )
                    if_active_w = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.sle, chunk_low, warp_max),
                        in_tys,
                        has_else=True,
                    )
                    with ir.InsertionPoint(if_active_w.then_block):
                        raw_ks = arith.subi(base_step, warp_max)
                        k_start = arith.select(
                            arith.cmpi(arith.CmpIPredicate.sgt, raw_ks, c0_i32), raw_ks, c0_i32
                        )
                        raw_ke = arith.addi(base_step, c1_i32)
                        k_end = arith.select(
                            arith.cmpi(arith.CmpIPredicate.slt, raw_ke, c32_i32),
                            raw_ke,
                            c32_i32,
                        )
                        k_loop = scf.ForOp(k_start, k_end, c1_i32, w_floats)
                        with ir.InsertionPoint(k_loop.body):
                            k_i32 = k_loop.induction_variable
                            k_idx = arith.index_cast(idx_ty, k_i32)
                            k_st = list(k_loop.inner_iter_args)
                            g_k = memref_d.load(s_idx_ir, [k_idx])
                            if_gk = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.sge, g_k, c0_i32),
                                in_tys,
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_gk.then_block):
                                step_k = arith.subi(base_step, k_i32)
                                s0_ok = arith.cmpi(arith.CmpIPredicate.sle, step_k, pix_lasts[0])
                                s1_ok = arith.cmpi(arith.CmpIPredicate.sle, step_k, pix_lasts[1])
                                any_step = arith.ori(s0_ok, s1_ok)
                                if_any_s = scf.IfOp(
                                    any_step,
                                    [i1, *in_tys, *([f32] * n_fields)],
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_any_s.then_block):

                                    def _ld_attr(row: int) -> ir.Value:
                                        off = (
                                            k_idx
                                            if row == 0
                                            else arith.addi(
                                                arith.constant(idx_ty, row * chunk_sz), k_idx
                                            )
                                        )
                                        return memref_d.load(s_attr_ir, [off])

                                    t_pair = [k_st[0], k_st[1]]
                                    b_pair = [
                                        k_st[2 : 2 + cdim],
                                        k_st[2 + cdim : 2 + 2 * cdim],
                                    ]
                                    bn_base = 2 + 2 * cdim
                                    bn_pair = (
                                        [
                                            k_st[bn_base : bn_base + 3],
                                            k_st[bn_base + 3 : bn_base + 6],
                                        ]
                                        if return_normals
                                        else [[c0_f32, c0_f32, c0_f32], [c0_f32, c0_f32, c0_f32]]
                                    )

                                    mx, my, mz = _ld_attr(0), _ld_attr(1), _ld_attr(2)
                                    (
                                        q_inv,
                                        qw,
                                        qx,
                                        qy,
                                        qz,
                                        r00,
                                        r01,
                                        r02,
                                        r10,
                                        r11,
                                        r12,
                                        r20,
                                        r21,
                                        r22,
                                    ) = _mlir_quat_to_rot(
                                        _ld_attr(3), _ld_attr(4), _ld_attr(5), _ld_attr(6)
                                    )
                                    s0, s1, s2 = _ld_attr(7), _ld_attr(8), _ld_attr(9)
                                    op_attr = _ld_attr(10)

                                    s0_cl = arith.select(
                                        arith.cmpf(arith.CmpFPredicate.OGT, s0, c_s_eps),
                                        s0,
                                        c_s_eps,
                                    )
                                    s1_cl = arith.select(
                                        arith.cmpf(arith.CmpFPredicate.OGT, s1, c_s_eps),
                                        s1,
                                        c_s_eps,
                                    )
                                    s2_cl = arith.select(
                                        arith.cmpf(arith.CmpFPredicate.OGT, s2, c_s_eps),
                                        s2,
                                        c_s_eps,
                                    )
                                    is0 = arith.divf(c1_f32, s0_cl)
                                    is1 = arith.divf(c1_f32, s1_cl)
                                    is2 = arith.divf(c1_f32, s2_cl)
                                    rs00, rs10, rs20 = (
                                        arith.mulf(r00, is0),
                                        arith.mulf(r10, is0),
                                        arith.mulf(r20, is0),
                                    )
                                    rs01, rs11, rs21 = (
                                        arith.mulf(r01, is1),
                                        arith.mulf(r11, is1),
                                        arith.mulf(r21, is1),
                                    )
                                    rs02, rs12, rs22 = (
                                        arith.mulf(r02, is2),
                                        arith.mulf(r12, is2),
                                        arith.mulf(r22, is2),
                                    )
                                    s0_m = arith.select(
                                        arith.cmpf(arith.CmpFPredicate.OGT, s0, c_s_eps),
                                        is0,
                                        c0_f32,
                                    )
                                    s1_m = arith.select(
                                        arith.cmpf(arith.CmpFPredicate.OGT, s1, c_s_eps),
                                        is1,
                                        c0_f32,
                                    )
                                    s2_m = arith.select(
                                        arith.cmpf(arith.CmpFPredicate.OGT, s2, c_s_eps),
                                        is2,
                                        c0_f32,
                                    )

                                    # Share ray origin offset & gro across p=0,1 when pinhole_inline
                                    shared_d_gro: tuple[ir.Value, ...] | None = None
                                    if pinhole_inline:
                                        assert pin_ro is not None
                                        d0_s = arith.subf(pin_ro[0], mx)
                                        d1_s = arith.subf(pin_ro[1], my)
                                        d2_s = arith.subf(pin_ro[2], mz)
                                        gro0_s = arith.addf(
                                            arith.addf(
                                                arith.mulf(rs00, d0_s), arith.mulf(rs10, d1_s)
                                            ),
                                            arith.mulf(rs20, d2_s),
                                        )
                                        gro1_s = arith.addf(
                                            arith.addf(
                                                arith.mulf(rs01, d0_s), arith.mulf(rs11, d1_s)
                                            ),
                                            arith.mulf(rs21, d2_s),
                                        )
                                        gro2_s = arith.addf(
                                            arith.addf(
                                                arith.mulf(rs02, d0_s), arith.mulf(rs12, d1_s)
                                            ),
                                            arith.mulf(rs22, d2_s),
                                        )
                                        shared_d_gro = (d0_s, d1_s, d2_s, gro0_s, gro1_s, gro2_s)

                                    any_p = c0_i1
                                    grads = [c0_f32] * n_fields
                                    pix_state_tys = [
                                        i1,
                                        f32,
                                        *([f32] * (cdim + (3 if return_normals else 0) + n_fields)),
                                    ]
                                    step_oks = (s0_ok, s1_ok)

                                    for p in range(2):
                                        cur_t = t_pair[p]
                                        cur_b = b_pair[p]
                                        cur_bn = bn_pair[p]

                                        def _unchanged() -> list[ir.Value]:
                                            bn_v = cur_bn if return_normals else []
                                            return [any_p, cur_t, *cur_b, *bn_v, *grads]

                                        if_step = scf.IfOp(
                                            step_oks[p], pix_state_tys, has_else=True
                                        )
                                        with ir.InsertionPoint(if_step.then_block):
                                            if shared_d_gro is not None:
                                                d0_p, d1_p, d2_p, gro0, gro1, gro2 = shared_d_gro
                                            else:
                                                d0_p = arith.subf(pix_ro[p][0], mx)
                                                d1_p = arith.subf(pix_ro[p][1], my)
                                                d2_p = arith.subf(pix_ro[p][2], mz)
                                                gro0 = arith.addf(
                                                    arith.addf(
                                                        arith.mulf(rs00, d0_p),
                                                        arith.mulf(rs10, d1_p),
                                                    ),
                                                    arith.mulf(rs20, d2_p),
                                                )
                                                gro1 = arith.addf(
                                                    arith.addf(
                                                        arith.mulf(rs01, d0_p),
                                                        arith.mulf(rs11, d1_p),
                                                    ),
                                                    arith.mulf(rs21, d2_p),
                                                )
                                                gro2 = arith.addf(
                                                    arith.addf(
                                                        arith.mulf(rs02, d0_p),
                                                        arith.mulf(rs12, d1_p),
                                                    ),
                                                    arith.mulf(rs22, d2_p),
                                                )

                                            rd0, rd1, rd2 = pix_rd[p]
                                            grd_r0 = arith.addf(
                                                arith.addf(
                                                    arith.mulf(rs00, rd0), arith.mulf(rs10, rd1)
                                                ),
                                                arith.mulf(rs20, rd2),
                                            )
                                            grd_r1 = arith.addf(
                                                arith.addf(
                                                    arith.mulf(rs01, rd0), arith.mulf(rs11, rd1)
                                                ),
                                                arith.mulf(rs21, rd2),
                                            )
                                            grd_r2 = arith.addf(
                                                arith.addf(
                                                    arith.mulf(rs02, rd0), arith.mulf(rs12, rd1)
                                                ),
                                                arith.mulf(rs22, rd2),
                                            )
                                            gr_norm2 = arith.addf(
                                                arith.addf(
                                                    arith.mulf(grd_r0, grd_r0),
                                                    arith.mulf(grd_r1, grd_r1),
                                                ),
                                                arith.mulf(grd_r2, grd_r2),
                                            )
                                            grd_inv = _ptx_rsqrt_approx(
                                                arith.select(
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.OGT, gr_norm2, c_grd_eps
                                                    ),
                                                    gr_norm2,
                                                    c_grd_eps,
                                                )
                                            )
                                            grd0 = arith.mulf(grd_r0, grd_inv)
                                            grd1 = arith.mulf(grd_r1, grd_inv)
                                            grd2 = arith.mulf(grd_r2, grd_inv)
                                            t_hit = arith.subf(
                                                c0_f32,
                                                arith.addf(
                                                    arith.addf(
                                                        arith.mulf(grd0, gro0),
                                                        arith.mulf(grd1, gro1),
                                                    ),
                                                    arith.mulf(grd2, gro2),
                                                ),
                                            )
                                            if_thit = scf.IfOp(
                                                arith.cmpf(arith.CmpFPredicate.OGE, t_hit, c0_f32),
                                                pix_state_tys,
                                                has_else=True,
                                            )
                                            with ir.InsertionPoint(if_thit.then_block):
                                                cx = arith.subf(
                                                    arith.mulf(grd1, gro2), arith.mulf(grd2, gro1)
                                                )
                                                cy = arith.subf(
                                                    arith.mulf(grd2, gro0), arith.mulf(grd0, gro2)
                                                )
                                                cz = arith.subf(
                                                    arith.mulf(grd0, gro1), arith.mulf(grd1, gro0)
                                                )
                                                dist2 = arith.addf(
                                                    arith.addf(
                                                        arith.mulf(cx, cx), arith.mulf(cy, cy)
                                                    ),
                                                    arith.mulf(cz, cz),
                                                )
                                                vis = _ptx_ex2_approx(
                                                    arith.mulf(c_neg_half_log2e, dist2)
                                                )
                                                raw_a = arith.mulf(op_attr, vis)
                                                alpha = arith.select(
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.OLT, raw_a, c_max_alpha
                                                    ),
                                                    raw_a,
                                                    c_max_alpha,
                                                )
                                                if_alpha = scf.IfOp(
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.OGE, alpha, c_alpha_thr
                                                    ),
                                                    pix_state_tys,
                                                    has_else=True,
                                                )
                                                with ir.InsertionPoint(if_alpha.then_block):
                                                    one_m_a = arith.subf(c1_f32, alpha)
                                                    denom = arith.select(
                                                        arith.cmpf(
                                                            arith.CmpFPredicate.OGT,
                                                            c_min_oma,
                                                            one_m_a,
                                                        ),
                                                        c_min_oma,
                                                        one_m_a,
                                                    )
                                                    ra = _ptx_rcp_approx(denom)
                                                    t_b = arith.mulf(cur_t, ra)
                                                    fac = arith.mulf(alpha, t_b)
                                                    va_t = arith.mulf(tf_vabgs[p], ra)

                                                    buf_new: list[ir.Value] = []
                                                    gcol_p: list[ir.Value] = []
                                                    hv0 = hv1 = hv2 = hd = c0_f32
                                                    for c in range(cdim):
                                                        vr_c = pix_vrs[p][c]
                                                        if use_hit_distance and c == cdim - 1:
                                                            hv0 = arith.mulf(
                                                                arith.mulf(s0, grd0), t_hit
                                                            )
                                                            hv1 = arith.mulf(
                                                                arith.mulf(s1, grd1), t_hit
                                                            )
                                                            hv2 = arith.mulf(
                                                                arith.mulf(s2, grd2), t_hit
                                                            )
                                                            hd = math_d.sqrt(
                                                                arith.addf(
                                                                    arith.addf(
                                                                        arith.mulf(hv0, hv0),
                                                                        arith.mulf(hv1, hv1),
                                                                    ),
                                                                    arith.mulf(hv2, hv2),
                                                                )
                                                            )
                                                            va_t = arith.addf(
                                                                va_t,
                                                                arith.mulf(
                                                                    arith.subf(
                                                                        arith.mulf(hd, t_b),
                                                                        arith.mulf(cur_b[c], ra),
                                                                    ),
                                                                    vr_c,
                                                                ),
                                                            )
                                                            buf_new.append(
                                                                arith.addf(
                                                                    cur_b[c], arith.mulf(hd, fac)
                                                                )
                                                            )
                                                        else:
                                                            col_c = _ld_attr(col_row_map[c])
                                                            gcol_p.append(arith.mulf(fac, vr_c))
                                                            va_t = arith.addf(
                                                                va_t,
                                                                arith.mulf(
                                                                    arith.subf(
                                                                        arith.mulf(col_c, t_b),
                                                                        arith.mulf(cur_b[c], ra),
                                                                    ),
                                                                    vr_c,
                                                                ),
                                                            )
                                                            buf_new.append(
                                                                arith.addf(
                                                                    cur_b[c], arith.mulf(col_c, fac)
                                                                )
                                                            )

                                                    sign_n = c1_f32
                                                    bn_new: list[ir.Value] = []
                                                    if return_normals:
                                                        n_dot = arith.addf(
                                                            arith.addf(
                                                                arith.mulf(r02, rd0),
                                                                arith.mulf(r12, rd1),
                                                            ),
                                                            arith.mulf(r22, rd2),
                                                        )
                                                        sign_n = arith.select(
                                                            arith.cmpf(
                                                                arith.CmpFPredicate.OGT,
                                                                n_dot,
                                                                c0_f32,
                                                            ),
                                                            cm1_f32,
                                                            c1_f32,
                                                        )
                                                        nvs = [
                                                            arith.mulf(sign_n, r02),
                                                            arith.mulf(sign_n, r12),
                                                            arith.mulf(sign_n, r22),
                                                        ]
                                                        for j in range(3):
                                                            va_t = arith.addf(
                                                                va_t,
                                                                arith.mulf(
                                                                    arith.subf(
                                                                        arith.mulf(nvs[j], t_b),
                                                                        arith.mulf(cur_bn[j], ra),
                                                                    ),
                                                                    pix_vns[p][j],
                                                                ),
                                                            )
                                                            bn_new.append(
                                                                arith.addf(
                                                                    cur_bn[j],
                                                                    arith.mulf(nvs[j], fac),
                                                                )
                                                            )

                                                    unclamped = arith.cmpf(
                                                        arith.CmpFPredicate.OLE, raw_a, c_max_alpha
                                                    )
                                                    va_m = arith.select(unclamped, va_t, c0_f32)
                                                    gop_p = arith.mulf(vis, va_m)

                                                    v_d2 = arith.mulf(
                                                        cm05_f32, arith.mulf(raw_a, va_m)
                                                    )
                                                    vc_mul = arith.mulf(c2_f32, v_d2)
                                                    vcx = arith.mulf(vc_mul, cx)
                                                    vcy = arith.mulf(vc_mul, cy)
                                                    vcz = arith.mulf(vc_mul, cz)

                                                    v_grd0 = arith.subf(
                                                        arith.mulf(gro1, vcz), arith.mulf(gro2, vcy)
                                                    )
                                                    v_grd1 = arith.subf(
                                                        arith.mulf(gro2, vcx), arith.mulf(gro0, vcz)
                                                    )
                                                    v_grd2 = arith.subf(
                                                        arith.mulf(gro0, vcy), arith.mulf(gro1, vcx)
                                                    )
                                                    v_gro0 = arith.subf(
                                                        arith.mulf(vcy, grd2), arith.mulf(vcz, grd1)
                                                    )
                                                    v_gro1 = arith.subf(
                                                        arith.mulf(vcz, grd0), arith.mulf(vcx, grd2)
                                                    )
                                                    v_gro2 = arith.subf(
                                                        arith.mulf(vcx, grd1), arith.mulf(vcy, grd0)
                                                    )

                                                    gs_hd = [c0_f32, c0_f32, c0_f32]
                                                    if use_hit_distance:
                                                        v_hd = arith.mulf(fac, pix_vrs[p][cdim - 1])
                                                        inv_hd = arith.select(
                                                            arith.cmpf(
                                                                arith.CmpFPredicate.OGT,
                                                                hd,
                                                                c_hd_eps,
                                                            ),
                                                            arith.divf(v_hd, hd),
                                                            c0_f32,
                                                        )
                                                        vhv0 = arith.mulf(hv0, inv_hd)
                                                        vhv1 = arith.mulf(hv1, inv_hd)
                                                        vhv2 = arith.mulf(hv2, inv_hd)
                                                        gs_hd = [
                                                            arith.mulf(
                                                                arith.mulf(vhv0, grd0), t_hit
                                                            ),
                                                            arith.mulf(
                                                                arith.mulf(vhv1, grd1), t_hit
                                                            ),
                                                            arith.mulf(
                                                                arith.mulf(vhv2, grd2), t_hit
                                                            ),
                                                        ]
                                                        v_grd0 = arith.addf(
                                                            v_grd0,
                                                            arith.mulf(arith.mulf(vhv0, s0), t_hit),
                                                        )
                                                        v_grd1 = arith.addf(
                                                            v_grd1,
                                                            arith.mulf(arith.mulf(vhv1, s1), t_hit),
                                                        )
                                                        v_grd2 = arith.addf(
                                                            v_grd2,
                                                            arith.mulf(arith.mulf(vhv2, s2), t_hit),
                                                        )
                                                        v_thit = arith.addf(
                                                            arith.addf(
                                                                arith.mulf(
                                                                    arith.mulf(vhv0, s0), grd0
                                                                ),
                                                                arith.mulf(
                                                                    arith.mulf(vhv1, s1), grd1
                                                                ),
                                                            ),
                                                            arith.mulf(arith.mulf(vhv2, s2), grd2),
                                                        )
                                                        v_grd0 = arith.subf(
                                                            v_grd0, arith.mulf(v_thit, gro0)
                                                        )
                                                        v_grd1 = arith.subf(
                                                            v_grd1, arith.mulf(v_thit, gro1)
                                                        )
                                                        v_grd2 = arith.subf(
                                                            v_grd2, arith.mulf(v_thit, gro2)
                                                        )
                                                        v_gro0 = arith.subf(
                                                            v_gro0, arith.mulf(v_thit, grd0)
                                                        )
                                                        v_gro1 = arith.subf(
                                                            v_gro1, arith.mulf(v_thit, grd1)
                                                        )
                                                        v_gro2 = arith.subf(
                                                            v_gro2, arith.mulf(v_thit, grd2)
                                                        )

                                                    dot_vg = arith.addf(
                                                        arith.addf(
                                                            arith.mulf(v_grd0, grd0),
                                                            arith.mulf(v_grd1, grd1),
                                                        ),
                                                        arith.mulf(v_grd2, grd2),
                                                    )
                                                    v_grdr0 = arith.mulf(
                                                        arith.subf(
                                                            v_grd0, arith.mulf(dot_vg, grd0)
                                                        ),
                                                        grd_inv,
                                                    )
                                                    v_grdr1 = arith.mulf(
                                                        arith.subf(
                                                            v_grd1, arith.mulf(dot_vg, grd1)
                                                        ),
                                                        grd_inv,
                                                    )
                                                    v_grdr2 = arith.mulf(
                                                        arith.subf(
                                                            v_grd2, arith.mulf(dot_vg, grd2)
                                                        ),
                                                        grd_inv,
                                                    )

                                                    vrtr0 = arith.mulf(v_grdr0, is0)
                                                    vrtr1 = arith.mulf(v_grdr1, is1)
                                                    vrtr2 = arith.mulf(v_grdr2, is2)

                                                    gs0_p = arith.subf(
                                                        gs_hd[0],
                                                        arith.mulf(
                                                            s0_m,
                                                            arith.addf(
                                                                arith.mulf(v_gro0, gro0),
                                                                arith.mulf(v_grdr0, grd_r0),
                                                            ),
                                                        ),
                                                    )
                                                    gs1_p = arith.subf(
                                                        gs_hd[1],
                                                        arith.mulf(
                                                            s1_m,
                                                            arith.addf(
                                                                arith.mulf(v_gro1, gro1),
                                                                arith.mulf(v_grdr1, grd_r1),
                                                            ),
                                                        ),
                                                    )
                                                    gs2_p = arith.subf(
                                                        gs_hd[2],
                                                        arith.mulf(
                                                            s2_m,
                                                            arith.addf(
                                                                arith.mulf(v_gro2, gro2),
                                                                arith.mulf(v_grdr2, grd_r2),
                                                            ),
                                                        ),
                                                    )

                                                    vrtd0 = arith.mulf(v_gro0, is0)
                                                    vrtd1 = arith.mulf(v_gro1, is1)
                                                    vrtd2 = arith.mulf(v_gro2, is2)
                                                    gm0_p = arith.subf(
                                                        c0_f32,
                                                        arith.addf(
                                                            arith.addf(
                                                                arith.mulf(r00, vrtd0),
                                                                arith.mulf(r01, vrtd1),
                                                            ),
                                                            arith.mulf(r02, vrtd2),
                                                        ),
                                                    )
                                                    gm1_p = arith.subf(
                                                        c0_f32,
                                                        arith.addf(
                                                            arith.addf(
                                                                arith.mulf(r10, vrtd0),
                                                                arith.mulf(r11, vrtd1),
                                                            ),
                                                            arith.mulf(r12, vrtd2),
                                                        ),
                                                    )
                                                    gm2_p = arith.subf(
                                                        c0_f32,
                                                        arith.addf(
                                                            arith.addf(
                                                                arith.mulf(r20, vrtd0),
                                                                arith.mulf(r21, vrtd1),
                                                            ),
                                                            arith.mulf(r22, vrtd2),
                                                        ),
                                                    )

                                                    vr00 = arith.addf(
                                                        arith.mulf(d0_p, vrtd0),
                                                        arith.mulf(rd0, vrtr0),
                                                    )
                                                    vr01 = arith.addf(
                                                        arith.mulf(d0_p, vrtd1),
                                                        arith.mulf(rd0, vrtr1),
                                                    )
                                                    vr02 = arith.addf(
                                                        arith.mulf(d0_p, vrtd2),
                                                        arith.mulf(rd0, vrtr2),
                                                    )
                                                    vr10 = arith.addf(
                                                        arith.mulf(d1_p, vrtd0),
                                                        arith.mulf(rd1, vrtr0),
                                                    )
                                                    vr11 = arith.addf(
                                                        arith.mulf(d1_p, vrtd1),
                                                        arith.mulf(rd1, vrtr1),
                                                    )
                                                    vr12 = arith.addf(
                                                        arith.mulf(d1_p, vrtd2),
                                                        arith.mulf(rd1, vrtr2),
                                                    )
                                                    vr20 = arith.addf(
                                                        arith.mulf(d2_p, vrtd0),
                                                        arith.mulf(rd2, vrtr0),
                                                    )
                                                    vr21 = arith.addf(
                                                        arith.mulf(d2_p, vrtd1),
                                                        arith.mulf(rd2, vrtr1),
                                                    )
                                                    vr22 = arith.addf(
                                                        arith.mulf(d2_p, vrtd2),
                                                        arith.mulf(rd2, vrtr2),
                                                    )
                                                    if return_normals:
                                                        sn_fac = arith.mulf(sign_n, fac)
                                                        vr02 = arith.addf(
                                                            vr02, arith.mulf(sn_fac, pix_vns[p][0])
                                                        )
                                                        vr12 = arith.addf(
                                                            vr12, arith.mulf(sn_fac, pix_vns[p][1])
                                                        )
                                                        vr22 = arith.addf(
                                                            vr22, arith.mulf(sn_fac, pix_vns[p][2])
                                                        )

                                                    vw_p = arith.mulf(
                                                        c2_f32,
                                                        arith.subf(
                                                            arith.addf(
                                                                arith.addf(
                                                                    arith.mulf(qy, vr02),
                                                                    arith.mulf(qz, vr10),
                                                                ),
                                                                arith.mulf(qx, vr21),
                                                            ),
                                                            arith.addf(
                                                                arith.addf(
                                                                    arith.mulf(qz, vr01),
                                                                    arith.mulf(qx, vr12),
                                                                ),
                                                                arith.mulf(qy, vr20),
                                                            ),
                                                        ),
                                                    )
                                                    vx_p = arith.mulf(
                                                        c2_f32,
                                                        arith.addf(
                                                            arith.addf(
                                                                arith.subf(
                                                                    arith.addf(
                                                                        arith.mulf(qy, vr01),
                                                                        arith.mulf(qz, vr02),
                                                                    ),
                                                                    arith.mulf(qw, vr12),
                                                                ),
                                                                arith.addf(
                                                                    arith.mulf(qy, vr10),
                                                                    arith.mulf(
                                                                        cm2_f32,
                                                                        arith.mulf(qx, vr11),
                                                                    ),
                                                                ),
                                                            ),
                                                            arith.addf(
                                                                arith.addf(
                                                                    arith.mulf(qz, vr20),
                                                                    arith.mulf(qw, vr21),
                                                                ),
                                                                arith.mulf(
                                                                    cm2_f32, arith.mulf(qx, vr22)
                                                                ),
                                                            ),
                                                        ),
                                                    )
                                                    vy_p = arith.mulf(
                                                        c2_f32,
                                                        arith.addf(
                                                            arith.addf(
                                                                arith.addf(
                                                                    arith.mulf(
                                                                        cm2_f32,
                                                                        arith.mulf(qy, vr00),
                                                                    ),
                                                                    arith.mulf(qx, vr01),
                                                                ),
                                                                arith.addf(
                                                                    arith.mulf(qw, vr02),
                                                                    arith.mulf(qx, vr10),
                                                                ),
                                                            ),
                                                            arith.addf(
                                                                arith.subf(
                                                                    arith.mulf(qz, vr12),
                                                                    arith.mulf(qw, vr20),
                                                                ),
                                                                arith.addf(
                                                                    arith.mulf(qz, vr21),
                                                                    arith.mulf(
                                                                        cm2_f32,
                                                                        arith.mulf(qy, vr22),
                                                                    ),
                                                                ),
                                                            ),
                                                        ),
                                                    )
                                                    vz_p = arith.mulf(
                                                        c2_f32,
                                                        arith.addf(
                                                            arith.addf(
                                                                arith.subf(
                                                                    arith.mulf(
                                                                        cm2_f32,
                                                                        arith.mulf(qz, vr00),
                                                                    ),
                                                                    arith.mulf(qw, vr01),
                                                                ),
                                                                arith.addf(
                                                                    arith.mulf(qx, vr02),
                                                                    arith.mulf(qw, vr10),
                                                                ),
                                                            ),
                                                            arith.addf(
                                                                arith.addf(
                                                                    arith.mulf(
                                                                        cm2_f32,
                                                                        arith.mulf(qz, vr11),
                                                                    ),
                                                                    arith.mulf(qy, vr12),
                                                                ),
                                                                arith.addf(
                                                                    arith.mulf(qx, vr20),
                                                                    arith.mulf(qy, vr21),
                                                                ),
                                                            ),
                                                        ),
                                                    )
                                                    dot_p = arith.addf(
                                                        arith.addf(
                                                            arith.mulf(vw_p, qw),
                                                            arith.mulf(vx_p, qx),
                                                        ),
                                                        arith.addf(
                                                            arith.mulf(vy_p, qy),
                                                            arith.mulf(vz_p, qz),
                                                        ),
                                                    )
                                                    gq0_p = arith.mulf(
                                                        arith.subf(vw_p, arith.mulf(dot_p, qw)),
                                                        q_inv,
                                                    )
                                                    gq1_p = arith.mulf(
                                                        arith.subf(vx_p, arith.mulf(dot_p, qx)),
                                                        q_inv,
                                                    )
                                                    gq2_p = arith.mulf(
                                                        arith.subf(vy_p, arith.mulf(dot_p, qy)),
                                                        q_inv,
                                                    )
                                                    gq3_p = arith.mulf(
                                                        arith.subf(vz_p, arith.mulf(dot_p, qz)),
                                                        q_inv,
                                                    )

                                                    contrib = [
                                                        gm0_p,
                                                        gm1_p,
                                                        gm2_p,
                                                        gq0_p,
                                                        gq1_p,
                                                        gq2_p,
                                                        gq3_p,
                                                        gs0_p,
                                                        gs1_p,
                                                        gs2_p,
                                                        gop_p,
                                                        *gcol_p,
                                                    ]
                                                    new_grads = [
                                                        arith.addf(grads[i], contrib[i])
                                                        for i in range(n_fields)
                                                    ]
                                                    scf.yield_(
                                                        [
                                                            c1_i1,
                                                            t_b,
                                                            *buf_new,
                                                            *bn_new,
                                                            *new_grads,
                                                        ]
                                                    )
                                                with ir.InsertionPoint(if_alpha.else_block):
                                                    scf.yield_(_unchanged())
                                                scf.yield_(list(if_alpha.results))
                                            with ir.InsertionPoint(if_thit.else_block):
                                                scf.yield_(_unchanged())
                                            scf.yield_(list(if_thit.results))
                                        with ir.InsertionPoint(if_step.else_block):
                                            scf.yield_(_unchanged())

                                        pr = list(if_step.results)
                                        ri = 0
                                        any_p = pr[ri]
                                        ri += 1
                                        t_pair[p] = pr[ri]
                                        ri += 1
                                        b_pair[p] = pr[ri : ri + cdim]
                                        ri += cdim
                                        if return_normals:
                                            bn_pair[p] = pr[ri : ri + 3]
                                            ri += 3
                                        grads = pr[ri:]

                                    bn_out = [*bn_pair[0], *bn_pair[1]] if return_normals else []
                                    scf.yield_(
                                        [
                                            any_p,
                                            t_pair[0],
                                            t_pair[1],
                                            *b_pair[0],
                                            *b_pair[1],
                                            *bn_out,
                                            *grads,
                                        ]
                                    )
                                with ir.InsertionPoint(if_any_s.else_block):
                                    scf.yield_([c0_i1, *k_st, *([c0_f32] * n_fields)])

                                ar = list(if_any_s.results)
                                any_w_p = ar[0]
                                st_next = ar[1 : 1 + st_f_cnt]
                                grads_k = ar[1 + st_f_cnt :]
                                _mlir_warp_reduce_and_store_chunk(
                                    any_w_p,
                                    grads_k,
                                    s_grad_ir,
                                    s_whit_ir,
                                    warp_idx,
                                    k_idx,
                                    is_l0,
                                    chunk_sz,
                                    c1_i32,
                                )
                                scf.yield_(st_next)
                            with ir.InsertionPoint(if_gk.else_block):
                                scf.yield_(k_st)
                            scf.yield_(list(if_gk.results))
                        scf.yield_(list(k_loop.results))
                    with ir.InsertionPoint(if_active_w.else_block):
                        scf.yield_(w_floats)

                    _mlir_flush_chunk_grads(
                        s_idx_ir,
                        s_grad_ir,
                        s_whit_ir,
                        flush_targets,
                        warp,
                        lane_idx,
                        chunk_sz,
                        need_idx2=True,
                    )
                    scf.yield_([arith.subi(base_step, c32_i32), *list(if_active_w.results)])

        _run_bwd_eval3d(*ro_refs, *out_refs, *scratch_refs, tile_global_arg)

    scratch_list = [
        plgpu.SMEM((2 * chunk_sz,), jnp.int32),
        plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
        plgpu.SMEM((4 * n_fields * chunk_sz,), jnp.float32),
        plgpu.SMEM((4 * chunk_sz,), jnp.int32),
        plgpu.SMEM((4,), jnp.int32),
    ]
    if has_bg:
        scratch_list.append(plgpu.SMEM((4 * cdim,), jnp.float32))

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in zero_sizes),
        grid=(total_tiles,),
        input_output_aliases={n_ro + i: i for i in range(n_grad_bufs)},
        scratch_types=tuple(scratch_list),
    )(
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
        ft_1d,
        ll_1d,
        v_rgb_1d,
        v_alpha_1d,
        v_rnor_1d,
        *zero_bufs,
    )
    gm, gq, gs, gcol, gop = res[:5]
    gbg = res[5] if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    return gm, gq, gs, gcol, gop, gbg


def _load_rays(
    ro_ref,
    rd_ref,
    rv_ref,
    img_id,
    xs,
    ys,
    pix_idx,
    in_img,
    pinhole_inline: bool,
):
    if pinhole_inline:
        cb = img_id * jnp.int32(16)
        ro0 = ro_ref[cb]
        ro1 = ro_ref[cb + jnp.int32(1)]
        ro2 = ro_ref[cb + jnp.int32(2)]
        dc0 = (xs.astype(jnp.float32) + jnp.float32(0.5) - ro_ref[cb + jnp.int32(14)]) * ro_ref[
            cb + jnp.int32(12)
        ]
        dc1 = (ys.astype(jnp.float32) + jnp.float32(0.5) - ro_ref[cb + jnp.int32(15)]) * ro_ref[
            cb + jnp.int32(13)
        ]
        inv_d = lax.rsqrt(dc0 * dc0 + dc1 * dc1 + jnp.float32(1.0))
        dc0 = dc0 * inv_d
        dc1 = dc1 * inv_d
        dc2 = inv_d
        rd0 = (
            ro_ref[cb + jnp.int32(3)] * dc0
            + ro_ref[cb + jnp.int32(4)] * dc1
            + ro_ref[cb + jnp.int32(5)] * dc2
        )
        rd1 = (
            ro_ref[cb + jnp.int32(6)] * dc0
            + ro_ref[cb + jnp.int32(7)] * dc1
            + ro_ref[cb + jnp.int32(8)] * dc2
        )
        rd2 = (
            ro_ref[cb + jnp.int32(9)] * dc0
            + ro_ref[cb + jnp.int32(10)] * dc1
            + ro_ref[cb + jnp.int32(11)] * dc2
        )
        r_ok = in_img
        return ro0, ro1, ro2, rd0, rd1, rd2, r_ok
    ro0 = mgpu_load(ro_ref, pix_idx * jnp.int32(3), mask=in_img, other=jnp.float32(0.0))
    ro1 = mgpu_load(
        ro_ref, pix_idx * jnp.int32(3) + jnp.int32(1), mask=in_img, other=jnp.float32(0.0)
    )
    ro2 = mgpu_load(
        ro_ref, pix_idx * jnp.int32(3) + jnp.int32(2), mask=in_img, other=jnp.float32(0.0)
    )
    rd0 = mgpu_load(rd_ref, pix_idx * jnp.int32(3), mask=in_img, other=jnp.float32(0.0))
    rd1 = mgpu_load(
        rd_ref, pix_idx * jnp.int32(3) + jnp.int32(1), mask=in_img, other=jnp.float32(0.0)
    )
    rd2 = mgpu_load(
        rd_ref, pix_idx * jnp.int32(3) + jnp.int32(2), mask=in_img, other=jnp.float32(1.0)
    )
    rv = mgpu_load(rv_ref, pix_idx, mask=in_img, other=jnp.int32(0), upcast_i8_to_i32=True)
    return ro0, ro1, ro2, rd0, rd1, rd2, in_img & (rv != jnp.int32(0))


def _quat_to_rot(qw, qx, qy, qz):
    q_inv = lax.rsqrt(jnp.maximum(qw * qw + qx * qx + qy * qy + qz * qz, jnp.float32(1e-12)))
    w, x, y, z = qw * q_inv, qx * q_inv, qy * q_inv, qz * q_inv
    r00 = jnp.float32(1.0) - jnp.float32(2.0) * (y * y + z * z)
    r01 = jnp.float32(2.0) * (x * y - w * z)
    r02 = jnp.float32(2.0) * (x * z + w * y)
    r10 = jnp.float32(2.0) * (x * y + w * z)
    r11 = jnp.float32(1.0) - jnp.float32(2.0) * (x * x + z * z)
    r12 = jnp.float32(2.0) * (y * z - w * x)
    r20 = jnp.float32(2.0) * (x * z - w * y)
    r21 = jnp.float32(2.0) * (y * z + w * x)
    r22 = jnp.float32(1.0) - jnp.float32(2.0) * (x * x + y * y)
    return q_inv, w, x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22


def _forward_eval3d_pallas_fused(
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
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Fused MLIR per-warp 8x8 quadrant forward kernel for 16x16 Eval3D tiles and cdim <= 4."""
    pixels = n_imgs * height * width
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    chunk_sz = _FWD_FUSED_CHUNK_EVAL3D

    col_attr_chs = [c for c in range(cdim) if not (use_hit_distance and c == cdim - 1)]
    col_row_map = {c: 13 + j for j, c in enumerate(col_attr_chs)}
    next_row = 13 + len(col_attr_chs)
    r2_row = next_row if return_normals else -1
    if return_normals:
        next_row += 3
    s_row = next_row if use_hit_distance else -1
    if use_hit_distance:
        next_row += 3
    n_attr = next_row
    n_ro = 13
    n_out = 6

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro : n_ro + n_out]
        scratch_refs = k_args[n_ro + n_out :]
        tile_global_arg = mgpu_program_id(0)

        arg_types: tuple[object, ...] = (
            *((_REF_RO,) * n_ro),
            *((_REF_WO,) * n_out),
            *((plgpu.RefType(),) * len(scratch_refs)),
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_fwd_eval3d(ctx, *ir_args):
            del ctx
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
            ) = ir_args[:n_ro]
            out_rgb_ir, out_alpha_ir, out_nor_ir, out_ft_ir, out_ll_ir, out_cnt_ir = ir_args[
                n_ro : n_ro + n_out
            ]
            s_idx_ir, s_attr_ir = ir_args[n_ro + n_out : n_ro + n_out + 2]
            tile_global = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            warp = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane = arith.andi(tid_i32, arith.constant(i32, 31))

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

            img_id = arith.divui(tile_global, arith.constant(i32, num_tiles_per_img))
            b_idx = arith.divui(img_id, arith.constant(i32, C))
            b_off_i32 = arith.muli(b_idx, arith.constant(i32, N))
            tile_local = arith.remui(tile_global, arith.constant(i32, num_tiles_per_img))
            ty = arith.divui(tile_local, arith.constant(i32, tw))
            tx = arith.remui(tile_local, arith.constant(i32, tw))

            # Horizontal 2-pixel pairing inside 4 8x8 quadrants
            wx = arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8))
            wy = arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 8))
            lx0 = arith.muli(arith.andi(lane, arith.constant(i32, 3)), arith.constant(i32, 2))
            ly = arith.shrui(lane, arith.constant(i32, 2))
            px0_i = arith.addi(arith.addi(arith.muli(tx, arith.constant(i32, 16)), wx), lx0)
            px1_i = arith.addi(px0_i, c1_i32)
            py_i = arith.addi(arith.addi(arith.muli(ty, arith.constant(i32, 16)), wy), ly)

            in_y = arith.cmpi(arith.CmpIPredicate.slt, py_i, arith.constant(i32, height))
            in0 = arith.andi(
                in_y, arith.cmpi(arith.CmpIPredicate.slt, px0_i, arith.constant(i32, width))
            )
            in1 = arith.andi(
                in_y, arith.cmpi(arith.CmpIPredicate.slt, px1_i, arith.constant(i32, width))
            )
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
            pix1_idx = arith.addi(pix0_idx, arith.constant(idx_ty, 1))
            px0_f = arith.addf(arith.sitofp(f32, px0_i), c05_f32)
            px1_f = arith.addf(px0_f, c1_f32)
            py_f = arith.addf(arith.sitofp(f32, py_i), c05_f32)
            px_fs = (px0_f, px1_f)
            pix_ins = (in0, in1)
            pix_idxs = (pix0_idx, pix1_idx)

            # Ray setup (shared pinhole origin + cam rotmat or per-pixel dense rays)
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

                pin_ro = (_ld_cam(0), _ld_cam(1), _ld_cam(2))
                cr = [_ld_cam(3 + i) for i in range(9)]
                inv_fx, inv_fy = _ld_cam(12), _ld_cam(13)
                cx_c, cy_c = _ld_cam(14), _ld_cam(15)
                dc1_raw = arith.mulf(arith.subf(py_f, cy_c), inv_fy)
                for p, in_p in enumerate(pix_ins):
                    dc0_raw = arith.mulf(arith.subf(px_fs[p], cx_c), inv_fx)
                    inv_d = _ptx_rsqrt_approx(
                        arith.addf(
                            arith.addf(arith.mulf(dc0_raw, dc0_raw), arith.mulf(dc1_raw, dc1_raw)),
                            c1_f32,
                        )
                    )
                    dc0 = arith.mulf(dc0_raw, inv_d)
                    dc1 = arith.mulf(dc1_raw, inv_d)
                    dc2 = inv_d
                    rd0_p = arith.addf(
                        arith.addf(arith.mulf(cr[0], dc0), arith.mulf(cr[1], dc1)),
                        arith.mulf(cr[2], dc2),
                    )
                    rd1_p = arith.addf(
                        arith.addf(arith.mulf(cr[3], dc0), arith.mulf(cr[4], dc1)),
                        arith.mulf(cr[5], dc2),
                    )
                    rd2_p = arith.addf(
                        arith.addf(arith.mulf(cr[6], dc0), arith.mulf(cr[7], dc1)),
                        arith.mulf(cr[8], dc2),
                    )
                    pix_ro.append(pin_ro)
                    pix_rd.append((rd0_p, rd1_p, rd2_p))
                    pix_rok.append(in_p)
            else:
                for in_p, pix_p in zip(pix_ins, pix_idxs, strict=True):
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

            # Per-pixel state: [T, last, cnt, alive, *acc, *(nor0, nor1, nor2 if return_normals)]
            n_nor_st = 3 if return_normals else 0
            pix_state_tys = [f32, i32, i32, i1, *([f32] * (cdim + n_nor_st))]
            pix_st_len = len(pix_state_tys)
            init_p0 = [c1_f32, cm1_i32, c0_i32, pix_rok[0], *([c0_f32] * (cdim + n_nor_st))]
            init_p1 = [c1_f32, cm1_i32, c0_i32, pix_rok[1], *([c0_f32] * (cdim + n_nor_st))]

            if n_isects > 0:
                init_active = _ptx_bar_red_or(arith.ori(pix_rok[0], pix_rok[1]))
                w_types = [i32, i1, *pix_state_tys, *pix_state_tys]
                w_loop = scf.WhileOp(w_types, [start, init_active, *init_p0, *init_p1])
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
                        arith.cmpi(arith.CmpIPredicate.slt, rem, c_chunk_i32), rem, c_chunk_i32
                    )

                    # 1. Cooperative SMEM prefetch & R^T * inv_s / gro precompute (64 threads active)
                    def _st_attr(row: int, val: ir.Value) -> None:
                        s_off = (
                            tid
                            if row == 0
                            else arith.addi(arith.constant(idx_ty, row * chunk_sz), tid)
                        )
                        memref_d.store(val, s_attr_ir, [s_off])

                    if_pf = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, batch_len))
                    with ir.InsertionPoint(if_pf.then_block):
                        flat_g = memref_d.load(
                            fid_ir, [arith.index_cast(idx_ty, arith.addi(b_start, tid_i32))]
                        )
                        memref_d.store(flat_g, s_idx_ir, [tid])
                        if_pg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, flat_g, c0_i32))
                        with ir.InsertionPoint(if_pg.then_block):
                            g_bn_idx = arith.index_cast(
                                idx_ty,
                                arith.addi(b_off_i32, arith.remui(flat_g, arith.constant(i32, N))),
                            )
                            flat_g_idx = arith.index_cast(idx_ty, flat_g)
                            q4 = arith.muli(g_bn_idx, arith.constant(idx_ty, 4))
                            qw = memref_d.load(q_ir, [q4])
                            qx = memref_d.load(q_ir, [arith.addi(q4, arith.constant(idx_ty, 1))])
                            qy = memref_d.load(q_ir, [arith.addi(q4, arith.constant(idx_ty, 2))])
                            qz = memref_d.load(q_ir, [arith.addi(q4, arith.constant(idx_ty, 3))])
                            _, _, _, _, _, r00, r01, r02, r10, r11, r12, r20, r21, r22 = (
                                _mlir_quat_to_rot(qw, qx, qy, qz)
                            )

                            g3 = arith.muli(g_bn_idx, arith.constant(idx_ty, 3))
                            s0 = memref_d.load(s_ir, [g3])
                            s1 = memref_d.load(s_ir, [arith.addi(g3, arith.constant(idx_ty, 1))])
                            s2 = memref_d.load(s_ir, [arith.addi(g3, arith.constant(idx_ty, 2))])
                            is0 = _ptx_rcp_approx(
                                arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, s0, c_s_eps), s0, c_s_eps
                                )
                            )
                            is1 = _ptx_rcp_approx(
                                arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, s1, c_s_eps), s1, c_s_eps
                                )
                            )
                            is2 = _ptx_rcp_approx(
                                arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, s2, c_s_eps), s2, c_s_eps
                                )
                            )
                            rs00, rs10, rs20 = (
                                arith.mulf(r00, is0),
                                arith.mulf(r10, is0),
                                arith.mulf(r20, is0),
                            )
                            rs01, rs11, rs21 = (
                                arith.mulf(r01, is1),
                                arith.mulf(r11, is1),
                                arith.mulf(r21, is1),
                            )
                            rs02, rs12, rs22 = (
                                arith.mulf(r02, is2),
                                arith.mulf(r12, is2),
                                arith.mulf(r22, is2),
                            )
                            for row_i, val_rs in enumerate(
                                (rs00, rs10, rs20, rs01, rs11, rs21, rs02, rs12, rs22)
                            ):
                                _st_attr(row_i, val_rs)

                            m0 = memref_d.load(m_ir, [g3])
                            m1 = memref_d.load(m_ir, [arith.addi(g3, arith.constant(idx_ty, 1))])
                            m2 = memref_d.load(m_ir, [arith.addi(g3, arith.constant(idx_ty, 2))])
                            if pinhole_inline:
                                assert pin_ro is not None
                                dm0 = arith.subf(pin_ro[0], m0)
                                dm1 = arith.subf(pin_ro[1], m1)
                                dm2 = arith.subf(pin_ro[2], m2)
                                gro0_s = arith.addf(
                                    arith.addf(arith.mulf(rs00, dm0), arith.mulf(rs10, dm1)),
                                    arith.mulf(rs20, dm2),
                                )
                                gro1_s = arith.addf(
                                    arith.addf(arith.mulf(rs01, dm0), arith.mulf(rs11, dm1)),
                                    arith.mulf(rs21, dm2),
                                )
                                gro2_s = arith.addf(
                                    arith.addf(arith.mulf(rs02, dm0), arith.mulf(rs12, dm1)),
                                    arith.mulf(rs22, dm2),
                                )
                                _st_attr(9, gro0_s)
                                _st_attr(10, gro1_s)
                                _st_attr(11, gro2_s)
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
                            for c in col_attr_chs:
                                _st_attr(
                                    col_row_map[c],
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
                                _st_attr(r2_row, r02)
                                _st_attr(r2_row + 1, r12)
                                _st_attr(r2_row + 2, r22)
                            if use_hit_distance:
                                _st_attr(s_row, s0)
                                _st_attr(s_row + 1, s1)
                                _st_attr(s_row + 2, s2)
                            scf.yield_([])
                        scf.yield_([])

                    # 2. Barrier + warp-early-exit forward evaluation loop
                    gpu_d.barrier()
                    batch_off = arith.subi(b_start, start)
                    k_types = [i32, *pix_state_tys, *pix_state_tys]
                    k_loop = scf.WhileOp(k_types, [c0_i32, *w_pix_init])
                    k_before = k_loop.before.blocks.append(*k_types)
                    with ir.InsertionPoint(k_before):
                        k_cur = k_before.arguments[0]
                        st_k = list(k_before.arguments[1:])
                        any_w = _ptx_vote_any(arith.ori(st_k[3], st_k[pix_st_len + 3]))
                        scf.condition(
                            arith.andi(
                                arith.cmpi(arith.CmpIPredicate.slt, k_cur, batch_len), any_w
                            ),
                            list(k_before.arguments),
                        )

                    k_after = k_loop.after.blocks.append(*k_types)
                    with ir.InsertionPoint(k_after):
                        k_cur = k_after.arguments[0]
                        k_idx = arith.index_cast(idx_ty, k_cur)
                        p_states_in = [
                            list(k_after.arguments[1 : 1 + pix_st_len]),
                            list(k_after.arguments[1 + pix_st_len : 1 + 2 * pix_st_len]),
                        ]

                        def _ld_attr(row: int) -> ir.Value:
                            s_off = (
                                k_idx
                                if row == 0
                                else arith.addi(arith.constant(idx_ty, row * chunk_sz), k_idx)
                            )
                            return memref_d.load(s_attr_ir, [s_off])

                        flat_gk = memref_d.load(s_idx_ir, [k_idx])
                        if_gk = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.sge, flat_gk, c0_i32),
                            [*pix_state_tys, *pix_state_tys],
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_gk.then_block):
                            rs00, rs10, rs20 = _ld_attr(0), _ld_attr(1), _ld_attr(2)
                            rs01, rs11, rs21 = _ld_attr(3), _ld_attr(4), _ld_attr(5)
                            rs02, rs12, rs22 = _ld_attr(6), _ld_attr(7), _ld_attr(8)
                            v9, v10, v11 = _ld_attr(9), _ld_attr(10), _ld_attr(11)
                            op_attr = _ld_attr(12)

                            p_states_out: list[ir.Value] = []
                            for p in range(2):
                                pst = p_states_in[p]
                                cur_T, cur_last, cur_cnt, cur_alive = pst[:4]
                                cur_acc = pst[4 : 4 + cdim]
                                cur_nor = pst[4 + cdim :]

                                if_al = scf.IfOp(cur_alive, pix_state_tys, has_else=True)
                                with ir.InsertionPoint(if_al.then_block):
                                    if pinhole_inline:
                                        gro0, gro1, gro2 = v9, v10, v11
                                    else:
                                        d0_p = arith.subf(pix_ro[p][0], v9)
                                        d1_p = arith.subf(pix_ro[p][1], v10)
                                        d2_p = arith.subf(pix_ro[p][2], v11)
                                        gro0 = arith.addf(
                                            arith.addf(
                                                arith.mulf(rs00, d0_p), arith.mulf(rs10, d1_p)
                                            ),
                                            arith.mulf(rs20, d2_p),
                                        )
                                        gro1 = arith.addf(
                                            arith.addf(
                                                arith.mulf(rs01, d0_p), arith.mulf(rs11, d1_p)
                                            ),
                                            arith.mulf(rs21, d2_p),
                                        )
                                        gro2 = arith.addf(
                                            arith.addf(
                                                arith.mulf(rs02, d0_p), arith.mulf(rs12, d1_p)
                                            ),
                                            arith.mulf(rs22, d2_p),
                                        )

                                    rd0, rd1, rd2 = pix_rd[p]
                                    grd_r0 = arith.addf(
                                        arith.addf(arith.mulf(rs00, rd0), arith.mulf(rs10, rd1)),
                                        arith.mulf(rs20, rd2),
                                    )
                                    grd_r1 = arith.addf(
                                        arith.addf(arith.mulf(rs01, rd0), arith.mulf(rs11, rd1)),
                                        arith.mulf(rs21, rd2),
                                    )
                                    grd_r2 = arith.addf(
                                        arith.addf(arith.mulf(rs02, rd0), arith.mulf(rs12, rd1)),
                                        arith.mulf(rs22, rd2),
                                    )
                                    gr_norm2 = arith.addf(
                                        arith.addf(
                                            arith.mulf(grd_r0, grd_r0), arith.mulf(grd_r1, grd_r1)
                                        ),
                                        arith.mulf(grd_r2, grd_r2),
                                    )
                                    grd_inv = _ptx_rsqrt_approx(
                                        arith.select(
                                            arith.cmpf(
                                                arith.CmpFPredicate.OGT, gr_norm2, c_grd_eps
                                            ),
                                            gr_norm2,
                                            c_grd_eps,
                                        )
                                    )
                                    grd0 = arith.mulf(grd_r0, grd_inv)
                                    grd1 = arith.mulf(grd_r1, grd_inv)
                                    grd2 = arith.mulf(grd_r2, grd_inv)
                                    t_hit = arith.subf(
                                        c0_f32,
                                        arith.addf(
                                            arith.addf(
                                                arith.mulf(grd0, gro0), arith.mulf(grd1, gro1)
                                            ),
                                            arith.mulf(grd2, gro2),
                                        ),
                                    )
                                    if_thit = scf.IfOp(
                                        arith.cmpf(arith.CmpFPredicate.OGE, t_hit, c0_f32),
                                        pix_state_tys,
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_thit.then_block):
                                        cx = arith.subf(
                                            arith.mulf(grd1, gro2), arith.mulf(grd2, gro1)
                                        )
                                        cy = arith.subf(
                                            arith.mulf(grd2, gro0), arith.mulf(grd0, gro2)
                                        )
                                        cz = arith.subf(
                                            arith.mulf(grd0, gro1), arith.mulf(grd1, gro0)
                                        )
                                        dist2 = arith.addf(
                                            arith.addf(arith.mulf(cx, cx), arith.mulf(cy, cy)),
                                            arith.mulf(cz, cz),
                                        )
                                        raw_a = arith.mulf(
                                            op_attr,
                                            _ptx_ex2_approx(arith.mulf(c_neg_half_log2e, dist2)),
                                        )
                                        alpha = arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OLT, raw_a, c_max_alpha),
                                            raw_a,
                                            c_max_alpha,
                                        )
                                        if_alpha = scf.IfOp(
                                            arith.cmpf(arith.CmpFPredicate.OGE, alpha, c_alpha_thr),
                                            pix_state_tys,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_alpha.then_block):
                                            next_T = arith.mulf(cur_T, arith.subf(c1_f32, alpha))
                                            if_keep = scf.IfOp(
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OGT, next_T, c_trans_thr
                                                ),
                                                pix_state_tys,
                                                has_else=True,
                                            )
                                            with ir.InsertionPoint(if_keep.then_block):
                                                fac = arith.mulf(alpha, cur_T)
                                                acc_new: list[ir.Value] = []
                                                for c in range(cdim):
                                                    if use_hit_distance and c == cdim - 1:
                                                        hv0 = arith.mulf(
                                                            arith.mulf(_ld_attr(s_row), grd0),
                                                            t_hit,
                                                        )
                                                        hv1 = arith.mulf(
                                                            arith.mulf(_ld_attr(s_row + 1), grd1),
                                                            t_hit,
                                                        )
                                                        hv2 = arith.mulf(
                                                            arith.mulf(_ld_attr(s_row + 2), grd2),
                                                            t_hit,
                                                        )
                                                        cv = math_d.sqrt(
                                                            arith.addf(
                                                                arith.addf(
                                                                    arith.mulf(hv0, hv0),
                                                                    arith.mulf(hv1, hv1),
                                                                ),
                                                                arith.mulf(hv2, hv2),
                                                            )
                                                        )
                                                    else:
                                                        cv = _ld_attr(col_row_map[c])
                                                    acc_new.append(
                                                        arith.addf(cur_acc[c], arith.mulf(fac, cv))
                                                    )
                                                nor_new: list[ir.Value] = []
                                                if return_normals:
                                                    nr02 = _ld_attr(r2_row)
                                                    nr12 = _ld_attr(r2_row + 1)
                                                    nr22 = _ld_attr(r2_row + 2)
                                                    ndot = arith.addf(
                                                        arith.addf(
                                                            arith.mulf(nr02, rd0),
                                                            arith.mulf(nr12, rd1),
                                                        ),
                                                        arith.mulf(nr22, rd2),
                                                    )
                                                    sign_n = arith.select(
                                                        arith.cmpf(
                                                            arith.CmpFPredicate.OGT, ndot, c0_f32
                                                        ),
                                                        cm1_f32,
                                                        c1_f32,
                                                    )
                                                    fs = arith.mulf(fac, sign_n)
                                                    nor_new = [
                                                        arith.addf(
                                                            cur_nor[0], arith.mulf(fs, nr02)
                                                        ),
                                                        arith.addf(
                                                            cur_nor[1], arith.mulf(fs, nr12)
                                                        ),
                                                        arith.addf(
                                                            cur_nor[2], arith.mulf(fs, nr22)
                                                        ),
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
                                                scf.yield_(
                                                    [
                                                        cur_T,
                                                        cur_last,
                                                        cur_cnt,
                                                        c0_i1,
                                                        *cur_acc,
                                                        *cur_nor,
                                                    ]
                                                )
                                            scf.yield_(list(if_keep.results))
                                        with ir.InsertionPoint(if_alpha.else_block):
                                            scf.yield_(pst)
                                        scf.yield_(list(if_alpha.results))
                                    with ir.InsertionPoint(if_thit.else_block):
                                        scf.yield_(pst)
                                    scf.yield_(list(if_thit.results))
                                with ir.InsertionPoint(if_al.else_block):
                                    scf.yield_(pst)
                                p_states_out.extend(if_al.results)

                            scf.yield_(p_states_out)
                        with ir.InsertionPoint(if_gk.else_block):
                            scf.yield_(
                                [
                                    p_states_in[0][0],
                                    p_states_in[0][1],
                                    p_states_in[0][2],
                                    c0_i1,
                                    *p_states_in[0][4:],
                                    p_states_in[1][0],
                                    p_states_in[1][1],
                                    p_states_in[1][2],
                                    c0_i1,
                                    *p_states_in[1][4:],
                                ]
                            )
                        scf.yield_([arith.addi(k_cur, c1_i32), *list(if_gk.results)])

                    k_res = list(k_loop.results[1:])
                    p0_res = k_res[:pix_st_len]
                    p1_res = k_res[pix_st_len:]
                    # 3. CTA barrier + block-level early-exit OR reduction across 128 threads
                    next_active = _ptx_bar_red_or(arith.ori(p0_res[3], p1_res[3]))
                    scf.yield_([arith.addi(b_start, c_chunk_i32), next_active, *p0_res, *p1_res])

                w_res = list(w_loop.results[2:])
                final_states = [w_res[:pix_st_len], w_res[pix_st_len:]]
            else:
                final_states = [init_p0, init_p1]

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

            for p in range(2):
                if_st = scf.IfOp(pix_ins[p])
                with ir.InsertionPoint(if_st.then_block):
                    pst = final_states[p]
                    T_f, last_f, cnt_f = pst[0], pst[1], pst[2]
                    acc_f = pst[4 : 4 + cdim]
                    nor_f = pst[4 + cdim :]
                    pix_p = pix_idxs[p]
                    base_c = pix_p if cdim == 1 else arith.muli(pix_p, arith.constant(idx_ty, cdim))
                    for c in range(cdim):
                        val_c = (
                            arith.addf(acc_f[c], arith.mulf(T_f, bg_vals[c]))
                            if has_bg
                            else acc_f[c]
                        )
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

        _run_fwd_eval3d(*ro_refs, *out_refs, *scratch_refs, tile_global_arg)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels * 3 if return_normals else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels if save_bwd_state else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.int32),
            jax.ShapeDtypeStruct((pixels,), jnp.int32),
        ),
        grid=(total_tiles,),
        scratch_types=(
            plgpu.SMEM((chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
        ),
    )(m_1d, q_1d, s_1d, col_1d, opa_1d, ro_1d, rd_1d, rv_1d, off_1d, fid_1d, bg_1d, msk_1d, pc_1d)


def _forward_eval3d_pallas(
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
    tile_size: int,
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
):
    if tile_size == 16 and cdim <= 4:
        return _forward_eval3d_pallas_fused(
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
            n_imgs=n_imgs,
            C=C,
            N=N,
            width=width,
            height=height,
            tw=tw,
            th=th,
            n_isects=n_isects,
            cdim=cdim,
            has_bg=has_bg,
            has_mask=has_mask,
            use_hit_distance=use_hit_distance,
            return_normals=return_normals,
            pinhole_inline=pinhole_inline,
            has_pair_count=has_pair_count,
            save_bwd_state=save_bwd_state,
        )
    pixels = n_imgs * height * width
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_w = 16
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, ((n_pix + 127) // 128) * 128)
    chunk_sz = _FWD_CHUNK_EVAL3D
    prefetch_col = cdim <= 8

    def kernel(
        m_ref,
        q_ref,
        s_ref,
        col_ref,
        opa_ref,
        ro_ref,
        rd_ref,
        rv_ref,
        off_ref,
        fid_ref,
        bg_ref,
        msk_ref,
        pc_ref,
        out_rgb_ref,
        out_alpha_ref,
        out_nor_ref,
        out_ft_ref,
        out_ll_ref,
        out_cnt_ref,
        s_idx_ref,
        s_attr_ref,
    ):
        tile_global = mgpu_program_id(0)
        sub_id = mgpu_program_id(1)
        sub_y = sub_id // jnp.int32(subs_x)
        sub_x = sub_id % jnp.int32(subs_x)
        img_id = tile_global // jnp.int32(num_tiles_per_img)
        b_idx = img_id // jnp.int32(C)
        tile_local = tile_global % jnp.int32(num_tiles_per_img)
        ty = tile_local // jnp.int32(tw)
        tx = tile_local % jnp.int32(tw)

        start = off_ref[tile_global]
        next_t = jnp.minimum(tile_global + jnp.int32(1), jnp.int32(total_tiles - 1))
        next_off = off_ref[next_t]
        last_end = (
            jnp.clip(pc_ref[jnp.int32(0)], jnp.int32(0), jnp.int32(n_isects))
            if has_pair_count
            else jnp.int32(n_isects)
        )
        end = jnp.where(tile_global + jnp.int32(1) < jnp.int32(total_tiles), next_off, last_end)
        if has_mask:
            end = jnp.where(
                mgpu_load(msk_ref, tile_global, upcast_i8_to_i32=True) != jnp.int32(0),
                end,
                start,
            )

        idx_flat = mgpu_arange(vec_n, jnp.int32)
        ly = idx_flat // jnp.int32(sub_w)
        lx = idx_flat % jnp.int32(sub_w)
        ys = ty * jnp.int32(tile_size) + sub_y * jnp.int32(sub_h) + ly
        xs = tx * jnp.int32(tile_size) + sub_x * jnp.int32(sub_w) + lx
        in_img = (idx_flat < jnp.int32(n_pix)) & (ys < jnp.int32(height)) & (xs < jnp.int32(width))
        pix_idx = (img_id * jnp.int32(height) + ys) * jnp.int32(width) + xs

        ro0, ro1, ro2, rd0, rd1, rd2, r_ok = _load_rays(
            ro_ref, rd_ref, rv_ref, img_id, xs, ys, pix_idx, in_img, pinhole_inline
        )

        z1d = mgpu_zeros(vec_n, jnp.float32)
        acc0 = tuple(z1d for _ in range(cdim))
        t0 = mgpu_full(vec_n, jnp.float32(1.0), jnp.float32)
        alive0 = r_ok
        last0 = mgpu_full(vec_n, jnp.int32(-1), jnp.int32)
        cnt0 = mgpu_zeros(vec_n, jnp.int32)
        n_init = z1d if return_normals else jnp.float32(0.0)

        fwd_fields: list[tuple[bool, object, int, int, float]] = [
            (True, m_ref, 3, 0, 0.0),
            (True, m_ref, 3, 1, 0.0),
            (True, m_ref, 3, 2, 0.0),
            (True, q_ref, 4, 0, 1.0),
            (True, q_ref, 4, 1, 0.0),
            (True, q_ref, 4, 2, 0.0),
            (True, q_ref, 4, 3, 0.0),
            (True, s_ref, 3, 0, 1.0),
            (True, s_ref, 3, 1, 1.0),
            (True, s_ref, 3, 2, 1.0),
            (False, opa_ref, 1, 0, 0.0),
        ]
        col_row: list[int] = []
        if prefetch_col:
            for c in range(cdim):
                if not (use_hit_distance and c == cdim - 1):
                    col_row.append(len(fwd_fields))
                    fwd_fields.append((False, col_ref, cdim, c, 0.0))
                else:
                    col_row.append(-1)

        def cond(carry):
            idx = carry[0]
            alive = carry[6]
            return (idx < end) & mgpu_any_cta(alive)

        def body(carry):
            idx, acc, n0, n1, n2, T, alive, last_local, cnt = carry
            mgpu_prefetch_chunk_to_smem(
                fid_ref,
                s_idx_ref,
                s_attr_ref,
                base_step=idx,
                start=start,
                end_or_last=end,
                chunk_sz=chunk_sz,
                reverse=False,
                field_specs=fwd_fields,
                b_offset=b_idx * jnp.int32(N),
                mod_n_gauss=N,
            )

            def step_k(k, st):
                acc_s, n0_s, n1_s, n2_s, T_s, alive_s, last_s, cnt_s = st
                cur = idx + jnp.int32(k)
                k_i32 = jnp.int32(k)
                flat_g = mgpu_smem_load_scalar(s_idx_ref, k_i32)
                g_ok = flat_g >= jnp.int32(0)
                fg = jnp.maximum(flat_g, jnp.int32(0))

                qw = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(3 * chunk_sz) + k_i32)
                qx = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(4 * chunk_sz) + k_i32)
                qy = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(5 * chunk_sz) + k_i32)
                qz = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(6 * chunk_sz) + k_i32)
                _, _, _, _, _, r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_rot(
                    qw, qx, qy, qz
                )
                s0 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(7 * chunk_sz) + k_i32)
                s1 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(8 * chunk_sz) + k_i32)
                s2 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(9 * chunk_sz) + k_i32)
                is0 = jnp.float32(1.0) / jnp.maximum(s0, jnp.float32(1e-8))
                is1 = jnp.float32(1.0) / jnp.maximum(s1, jnp.float32(1e-8))
                is2 = jnp.float32(1.0) / jnp.maximum(s2, jnp.float32(1e-8))
                rs00, rs10, rs20 = r00 * is0, r10 * is0, r20 * is0
                rs01, rs11, rs21 = r01 * is1, r11 * is1, r21 * is1
                rs02, rs12, rs22 = r02 * is2, r12 * is2, r22 * is2

                mx = mgpu_smem_load_scalar(s_attr_ref, k_i32)
                my = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(chunk_sz) + k_i32)
                mz = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(2 * chunk_sz) + k_i32)
                d0 = ro0 - mx
                d1 = ro1 - my
                d2_v = ro2 - mz

                gro0 = rs00 * d0 + rs10 * d1 + rs20 * d2_v
                gro1 = rs01 * d0 + rs11 * d1 + rs21 * d2_v
                gro2 = rs02 * d0 + rs12 * d1 + rs22 * d2_v
                grd_r0 = rs00 * rd0 + rs10 * rd1 + rs20 * rd2
                grd_r1 = rs01 * rd0 + rs11 * rd1 + rs21 * rd2
                grd_r2 = rs02 * rd0 + rs12 * rd1 + rs22 * rd2
                grd_inv = lax.rsqrt(
                    jnp.maximum(
                        grd_r0 * grd_r0 + grd_r1 * grd_r1 + grd_r2 * grd_r2, jnp.float32(1e-16)
                    )
                )
                grd0 = grd_r0 * grd_inv
                grd1 = grd_r1 * grd_inv
                grd2 = grd_r2 * grd_inv
                t_hit = jnp.float32(0.0) - (grd0 * gro0 + grd1 * gro1 + grd2 * gro2)

                cx = grd1 * gro2 - grd2 * gro1
                cy = grd2 * gro0 - grd0 * gro2
                cz = grd0 * gro1 - grd1 * gro0
                dist2 = cx * cx + cy * cy + cz * cz
                op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(10 * chunk_sz) + k_i32)
                alpha = jnp.minimum(
                    jnp.float32(MAX_ALPHA),
                    op * jnp.exp2(jnp.float32(_NEG_HALF_LOG2E) * dist2),
                )
                hit = (
                    alive_s
                    & g_ok
                    & (t_hit >= jnp.float32(0.0))
                    & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                )
                next_T = T_s * (jnp.float32(1.0) - alpha)
                keep = next_T > jnp.float32(TRANSMITTANCE_THRESHOLD)
                contrib = hit & keep
                fac = jnp.where(contrib, alpha * T_s, jnp.float32(0.0))

                base_c = fg * jnp.int32(cdim)
                acc_list = []
                for c in range(cdim):
                    if use_hit_distance and c == cdim - 1:
                        hv0 = s0 * grd0 * t_hit
                        hv1 = s1 * grd1 * t_hit
                        hv2 = s2 * grd2 * t_hit
                        hd = jnp.sqrt(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
                        acc_list.append(acc_s[c] + fac * hd)
                    else:
                        cv = (
                            mgpu_smem_load_scalar(
                                s_attr_ref, jnp.int32(col_row[c] * chunk_sz) + k_i32
                            )
                            if prefetch_col
                            else col_ref[base_c + jnp.int32(c)]
                        )
                        acc_list.append(acc_s[c] + fac * cv)

                if return_normals:
                    n_dot = r02 * rd0 + r12 * rd1 + r22 * rd2
                    sign_n = jnp.where(
                        n_dot > jnp.float32(0.0), jnp.float32(-1.0), jnp.float32(1.0)
                    )
                    n0_n = n0_s + fac * (sign_n * r02)
                    n1_n = n1_s + fac * (sign_n * r12)
                    n2_n = n2_s + fac * (sign_n * r22)
                else:
                    n0_n, n1_n, n2_n = n0_s, n1_s, n2_s

                T_n = jnp.where(contrib, next_T, T_s)
                last_n = jnp.where(contrib, cur - start, last_s)
                cnt_n = jnp.where(contrib, cnt_s + jnp.int32(1), cnt_s)
                alive_n = jnp.where(hit, keep, alive_s & g_ok)
                return (tuple(acc_list), n0_n, n1_n, n2_n, T_n, alive_n, last_n, cnt_n)

            st_n = lax.fori_loop(
                0,
                chunk_sz,
                step_k,
                (acc, n0, n1, n2, T, alive, last_local, cnt),
            )
            return (idx + jnp.int32(chunk_sz), *st_n)

        if n_isects > 0:
            _, acc, n0, n1, n2, T, _, last_local, cnt = lax.while_loop(
                cond, body, (start, acc0, n_init, n_init, n_init, t0, alive0, last0, cnt0)
            )
        else:
            acc, n0, n1, n2, T, last_local, cnt = acc0, n_init, n_init, n_init, t0, last0, cnt0

        for c in range(cdim):
            val = acc[c]
            if has_bg:
                val = val + T * bg_ref[img_id * jnp.int32(cdim) + jnp.int32(c)]
            mgpu_store(out_rgb_ref, pix_idx * jnp.int32(cdim) + jnp.int32(c), val, mask=in_img)
        mgpu_store(out_alpha_ref, pix_idx, jnp.float32(1.0) - T, mask=in_img)
        if return_normals:
            mgpu_store(out_nor_ref, pix_idx * jnp.int32(3), n0, mask=in_img)
            mgpu_store(out_nor_ref, pix_idx * jnp.int32(3) + jnp.int32(1), n1, mask=in_img)
            mgpu_store(out_nor_ref, pix_idx * jnp.int32(3) + jnp.int32(2), n2, mask=in_img)
        if save_bwd_state:
            mgpu_store(out_ft_ref, pix_idx, T, mask=in_img)
        mgpu_store(out_ll_ref, pix_idx, last_local, mask=in_img)
        mgpu_store(out_cnt_ref, pix_idx, cnt, mask=in_img)

    n_attr = 11 + (
        len([x for x in range(cdim) if not (use_hit_distance and x == cdim - 1)])
        if prefetch_col
        else 0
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
        ),
        grid=(total_tiles, subs_per_tile),
        scratch_types=(
            plgpu.SMEM((2 * chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
        ),
    )(m_1d, q_1d, s_1d, col_1d, opa_1d, ro_1d, rd_1d, rv_1d, off_1d, fid_1d, bg_1d, msk_1d, pc_1d)


def _backward_eval3d_pallas(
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
    ft_1d: Array,
    ll_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    v_rnor_1d: Array,
    *,
    B: int,
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    pinhole_inline: bool,
):
    bn_alloc = max(B * N, 1)
    in_alloc = max(n_imgs * N, 1)
    bg_alloc = n_imgs * cdim if has_bg else 1

    if n_isects == 0 and not has_bg:
        return (
            jnp.zeros((bn_alloc * 3,), dtype=jnp.float32),
            jnp.zeros((bn_alloc * 4,), dtype=jnp.float32),
            jnp.zeros((bn_alloc * 3,), dtype=jnp.float32),
            jnp.zeros((in_alloc * cdim,), dtype=jnp.float32),
            jnp.zeros((in_alloc,), dtype=jnp.float32),
            jnp.zeros((bg_alloc,), dtype=jnp.float32),
        )

    zero_sizes = [bn_alloc * 3, bn_alloc * 4, bn_alloc * 3, in_alloc * cdim, in_alloc]
    if has_bg:
        zero_sizes.append(bg_alloc)
    zero_bufs = mgpu_zero_buffers(zero_sizes)

    if tile_size == 16 and cdim <= 4:
        return _backward_eval3d_pallas_fused(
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
            ft_1d,
            ll_1d,
            v_rgb_1d,
            v_alpha_1d,
            v_rnor_1d,
            zero_bufs,
            zero_sizes=zero_sizes,
            n_imgs=n_imgs,
            C=C,
            N=N,
            width=width,
            height=height,
            tw=tw,
            th=th,
            n_isects=n_isects,
            cdim=cdim,
            has_bg=has_bg,
            has_mask=has_mask,
            use_hit_distance=use_hit_distance,
            return_normals=return_normals,
            pinhole_inline=pinhole_inline,
        )

    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_w = 16
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, ((n_pix + 127) // 128) * 128)
    chunk_sz = _BWD_CHUNK_EVAL3D
    prefetch_col = cdim <= 8
    batch_col = cdim <= 8
    n_ro = 17
    n_grad_bufs = len(zero_sizes)

    def kernel(*k_args):
        (
            m_ref,
            q_ref,
            s_ref,
            col_ref,
            opa_ref,
            ro_ref,
            rd_ref,
            rv_ref,
            off_ref,
            fid_ref,
            bg_ref,
            msk_ref,
            ft_ref,
            ll_ref,
            vrgb_ref,
            va_ref,
            vnor_ref,
        ) = k_args[:n_ro]
        out_refs = k_args[n_ro + n_grad_bufs : n_ro + 2 * n_grad_bufs]
        s_idx_ref, s_attr_ref, s_grad_ref = k_args[n_ro + 2 * n_grad_bufs :]
        g_m_ref, g_q_ref, g_s_ref, g_col_ref, g_opa_ref = out_refs[:5]
        g_bg_ref = out_refs[5] if has_bg else None
        tile_global = mgpu_program_id(0)
        sub_id = mgpu_program_id(1)
        sub_y = sub_id // jnp.int32(subs_x)
        sub_x = sub_id % jnp.int32(subs_x)
        img_id = tile_global // jnp.int32(num_tiles_per_img)
        b_idx = img_id // jnp.int32(C)
        tile_local = tile_global % jnp.int32(num_tiles_per_img)
        ty = tile_local // jnp.int32(tw)
        tx = tile_local % jnp.int32(tw)

        idx_flat = mgpu_arange(vec_n, jnp.int32)
        ly = idx_flat // jnp.int32(sub_w)
        lx = idx_flat % jnp.int32(sub_w)
        ys = ty * jnp.int32(tile_size) + sub_y * jnp.int32(sub_h) + ly
        xs = tx * jnp.int32(tile_size) + sub_x * jnp.int32(sub_w) + lx
        in_img = (idx_flat < jnp.int32(n_pix)) & (ys < jnp.int32(height)) & (xs < jnp.int32(width))
        pix_idx = (img_id * jnp.int32(height) + ys) * jnp.int32(width) + xs

        ro0, ro1, ro2, rd0, rd1, rd2, r_ok = _load_rays(
            ro_ref, rd_ref, rv_ref, img_id, xs, ys, pix_idx, in_img, pinhole_inline
        )

        start = off_ref[tile_global]
        my_last = mgpu_load(ll_ref, pix_idx, mask=r_ok, other=jnp.int32(-1))
        if has_mask:
            msk_ok = mgpu_load(msk_ref, tile_global, upcast_i8_to_i32=True) != jnp.int32(0)
            my_last = lax.cond(
                msk_ok,
                lambda x: x,
                lambda _: mgpu_full(vec_n, jnp.int32(-1), jnp.int32),
                my_last,
            )
        T_final = mgpu_load(ft_ref, pix_idx, mask=in_img, other=jnp.float32(1.0))
        v_a = mgpu_load(va_ref, pix_idx, mask=in_img, other=jnp.float32(0.0))
        vr = tuple(
            mgpu_load(
                vrgb_ref,
                pix_idx * jnp.int32(cdim) + jnp.int32(c),
                mask=in_img,
                other=jnp.float32(0.0),
            )
            for c in range(cdim)
        )
        z1d = mgpu_zeros(vec_n, jnp.float32)
        if return_normals:
            vn0 = mgpu_load(vnor_ref, pix_idx * jnp.int32(3), mask=in_img, other=jnp.float32(0.0))
            vn1 = mgpu_load(
                vnor_ref,
                pix_idx * jnp.int32(3) + jnp.int32(1),
                mask=in_img,
                other=jnp.float32(0.0),
            )
            vn2 = mgpu_load(
                vnor_ref,
                pix_idx * jnp.int32(3) + jnp.int32(2),
                mask=in_img,
                other=jnp.float32(0.0),
            )
            bn_init = z1d
        else:
            vn0 = vn1 = vn2 = jnp.float32(0.0)
            bn_init = jnp.float32(0.0)

        bg_dot = z1d
        if has_bg:
            for c in range(cdim):
                bg_c = bg_ref[img_id * jnp.int32(cdim) + jnp.int32(c)]
                bg_dot = bg_dot + bg_c * vr[c]
                bg_grad = jnp.sum(jnp.where(in_img, T_final * vr[c], jnp.float32(0.0)))
                mgpu_atomic_add(
                    g_bg_ref,
                    img_id * jnp.int32(cdim) + jnp.int32(c),
                    bg_grad,
                    mask=(bg_grad != jnp.float32(0.0)),
                )
        tf_vabg = T_final * (v_a - bg_dot) if has_bg else T_final * v_a

        bwd_fields: list[tuple[bool, object, int, int, float]] = [
            (True, m_ref, 3, 0, 0.0),
            (True, m_ref, 3, 1, 0.0),
            (True, m_ref, 3, 2, 0.0),
            (True, q_ref, 4, 0, 1.0),
            (True, q_ref, 4, 1, 0.0),
            (True, q_ref, 4, 2, 0.0),
            (True, q_ref, 4, 3, 0.0),
            (True, s_ref, 3, 0, 1.0),
            (True, s_ref, 3, 1, 1.0),
            (True, s_ref, 3, 2, 1.0),
            (False, opa_ref, 1, 0, 0.0),
        ]
        col_row: list[int] = []
        if prefetch_col:
            for c in range(cdim):
                if not (use_hit_distance and c == cdim - 1):
                    col_row.append(len(bwd_fields))
                    bwd_fields.append((False, col_ref, cdim, c, 0.0))
                else:
                    col_row.append(-1)

        flush_specs: list[tuple[int, bool, object, int, int]] = [
            (0, True, g_m_ref, 3, 0),
            (1, True, g_m_ref, 3, 1),
            (2, True, g_m_ref, 3, 2),
            (3, True, g_q_ref, 4, 0),
            (4, True, g_q_ref, 4, 1),
            (5, True, g_q_ref, 4, 2),
            (6, True, g_q_ref, 4, 3),
            (7, True, g_s_ref, 3, 0),
            (8, True, g_s_ref, 3, 1),
            (9, True, g_s_ref, 3, 2),
            (10, False, g_opa_ref, 1, 0),
        ]
        if batch_col:
            row_c = 11
            for c in range(cdim):
                if not (use_hit_distance and c == cdim - 1):
                    flush_specs.append((row_c, False, g_col_ref, cdim, c))
                    row_c += 1

        if n_isects > 0:
            block_max_last = jnp.max(my_last)
            buf0 = tuple(z1d for _ in range(cdim))
            last_isect = max(n_isects - 1, 0)

            def cond(carry):
                return carry[0] >= jnp.int32(0)

            def body(carry):
                base_step, T, buf, bn0, bn1, bn2 = carry
                mgpu_prefetch_chunk_to_smem(
                    fid_ref,
                    s_idx_ref,
                    s_attr_ref,
                    base_step=base_step,
                    start=start,
                    end_or_last=jnp.int32(last_isect),
                    chunk_sz=chunk_sz,
                    reverse=True,
                    field_specs=bwd_fields,
                    s_grad=s_grad_ref,
                    n_grad_rows=len(flush_specs),
                    grad_warps=4,
                    b_offset=b_idx * jnp.int32(N),
                    mod_n_gauss=N,
                )

                def inner(k, st):
                    T_s, buf_s, bn0_s, bn1_s, bn2_s, any_c = st
                    step = base_step - jnp.int32(k)
                    k_i32 = jnp.int32(k)
                    flat_g = mgpu_smem_load_scalar(s_idx_ref, k_i32)
                    fg = jnp.maximum(flat_g, jnp.int32(0))

                    qw = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(3 * chunk_sz) + k_i32)
                    qx = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(4 * chunk_sz) + k_i32)
                    qy = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(5 * chunk_sz) + k_i32)
                    qz = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(6 * chunk_sz) + k_i32)
                    q_inv, w, x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_rot(
                        qw, qx, qy, qz
                    )
                    s0 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(7 * chunk_sz) + k_i32)
                    s1 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(8 * chunk_sz) + k_i32)
                    s2 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(9 * chunk_sz) + k_i32)
                    is0 = jnp.float32(1.0) / jnp.maximum(s0, jnp.float32(1e-8))
                    is1 = jnp.float32(1.0) / jnp.maximum(s1, jnp.float32(1e-8))
                    is2 = jnp.float32(1.0) / jnp.maximum(s2, jnp.float32(1e-8))
                    rs00, rs10, rs20 = r00 * is0, r10 * is0, r20 * is0
                    rs01, rs11, rs21 = r01 * is1, r11 * is1, r21 * is1
                    rs02, rs12, rs22 = r02 * is2, r12 * is2, r22 * is2

                    mx = mgpu_smem_load_scalar(s_attr_ref, k_i32)
                    my = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(chunk_sz) + k_i32)
                    mz = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(2 * chunk_sz) + k_i32)
                    d0 = ro0 - mx
                    d1 = ro1 - my
                    d2_v = ro2 - mz

                    gro0 = rs00 * d0 + rs10 * d1 + rs20 * d2_v
                    gro1 = rs01 * d0 + rs11 * d1 + rs21 * d2_v
                    gro2 = rs02 * d0 + rs12 * d1 + rs22 * d2_v
                    grd_r0 = rs00 * rd0 + rs10 * rd1 + rs20 * rd2
                    grd_r1 = rs01 * rd0 + rs11 * rd1 + rs21 * rd2
                    grd_r2 = rs02 * rd0 + rs12 * rd1 + rs22 * rd2
                    grd_inv = lax.rsqrt(
                        jnp.maximum(
                            grd_r0 * grd_r0 + grd_r1 * grd_r1 + grd_r2 * grd_r2, jnp.float32(1e-16)
                        )
                    )
                    grd0 = grd_r0 * grd_inv
                    grd1 = grd_r1 * grd_inv
                    grd2 = grd_r2 * grd_inv
                    t_hit = jnp.float32(0.0) - (grd0 * gro0 + grd1 * gro1 + grd2 * gro2)

                    cx = grd1 * gro2 - grd2 * gro1
                    cy = grd2 * gro0 - grd0 * gro2
                    cz = grd0 * gro1 - grd1 * gro0
                    dist2 = cx * cx + cy * cy + cz * cz
                    vis = jnp.exp2(jnp.float32(_NEG_HALF_LOG2E) * dist2)
                    op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(10 * chunk_sz) + k_i32)
                    raw_alpha = op * vis
                    alpha = jnp.minimum(jnp.float32(MAX_ALPHA), raw_alpha)
                    hit = (
                        (flat_g >= jnp.int32(0))
                        & r_ok
                        & (step <= my_last)
                        & (t_hit >= jnp.float32(0.0))
                        & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                    )
                    any_hit = mgpu_any_cta(hit)

                    def _do_hit(_):
                        ra = jnp.float32(1.0) / jnp.maximum(
                            jnp.float32(MIN_ONE_MINUS_ALPHA), jnp.float32(1.0) - alpha
                        )
                        T_b = jnp.where(hit, T_s * ra, T_s)
                        fac = jnp.where(hit, alpha * T_b, jnp.float32(0.0))
                        va_term = tf_vabg * ra

                        base_c = fg * jnp.int32(cdim)
                        buf_list = []
                        col_grad_vecs = []
                        hv0 = hv1 = hv2 = hd = z1d
                        for c in range(cdim):
                            if use_hit_distance and c == cdim - 1:
                                hv0 = s0 * grd0 * t_hit
                                hv1 = s1 * grd1 * t_hit
                                hv2 = s2 * grd2 * t_hit
                                hd = jnp.sqrt(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
                                va_term = va_term + (hd * T_b - buf_s[c] * ra) * vr[c]
                                buf_list.append(buf_s[c] + hd * fac)
                            else:
                                col_c = (
                                    mgpu_smem_load_scalar(
                                        s_attr_ref, jnp.int32(col_row[c] * chunk_sz) + k_i32
                                    )
                                    if prefetch_col
                                    else col_ref[base_c + jnp.int32(c)]
                                )
                                gc_pix = fac * vr[c]
                                if batch_col:
                                    col_grad_vecs.append(gc_pix)
                                else:
                                    gc_sum = jnp.sum(gc_pix)
                                    mgpu_atomic_add(
                                        g_col_ref,
                                        base_c + jnp.int32(c),
                                        gc_sum,
                                        mask=(gc_sum != jnp.float32(0.0)),
                                    )
                                va_term = va_term + (col_c * T_b - buf_s[c] * ra) * vr[c]
                                buf_list.append(buf_s[c] + col_c * fac)

                        sign_n = jnp.float32(1.0)
                        if return_normals:
                            n_dot = r02 * rd0 + r12 * rd1 + r22 * rd2
                            sign_n = jnp.where(
                                n_dot > jnp.float32(0.0), jnp.float32(-1.0), jnp.float32(1.0)
                            )
                            nv0 = sign_n * r02
                            nv1 = sign_n * r12
                            nv2 = sign_n * r22
                            va_term = (
                                va_term
                                + (nv0 * T_b - bn0_s * ra) * vn0
                                + (nv1 * T_b - bn1_s * ra) * vn1
                                + (nv2 * T_b - bn2_s * ra) * vn2
                            )
                            bn0_n = bn0_s + nv0 * fac
                            bn1_n = bn1_s + nv1 * fac
                            bn2_n = bn2_s + nv2 * fac
                        else:
                            bn0_n, bn1_n, bn2_n = bn0_s, bn1_s, bn2_s

                        unclamped = hit & (raw_alpha <= jnp.float32(MAX_ALPHA))
                        va_m = jnp.where(unclamped, va_term, jnp.float32(0.0))
                        gop_p = vis * va_m

                        v_d2 = jnp.float32(-0.5) * raw_alpha * va_m
                        vcx = jnp.float32(2.0) * v_d2 * cx
                        vcy = jnp.float32(2.0) * v_d2 * cy
                        vcz = jnp.float32(2.0) * v_d2 * cz
                        v_grd0 = gro1 * vcz - gro2 * vcy
                        v_grd1 = gro2 * vcx - gro0 * vcz
                        v_grd2 = gro0 * vcy - gro1 * vcx
                        v_gro0 = vcy * grd2 - vcz * grd1
                        v_gro1 = vcz * grd0 - vcx * grd2
                        v_gro2 = vcx * grd1 - vcy * grd0

                        gs0_hd = z1d
                        gs1_hd = z1d
                        gs2_hd = z1d
                        if use_hit_distance:
                            v_hd = fac * vr[cdim - 1]
                            hd_ok = hd > jnp.float32(1e-12)
                            inv_hd = jnp.where(
                                hd_ok,
                                v_hd / jnp.where(hd_ok, hd, jnp.float32(1.0)),
                                jnp.float32(0.0),
                            )
                            vhv0 = hv0 * inv_hd
                            vhv1 = hv1 * inv_hd
                            vhv2 = hv2 * inv_hd
                            gs0_hd = vhv0 * grd0 * t_hit
                            gs1_hd = vhv1 * grd1 * t_hit
                            gs2_hd = vhv2 * grd2 * t_hit
                            v_grd0 = v_grd0 + vhv0 * s0 * t_hit
                            v_grd1 = v_grd1 + vhv1 * s1 * t_hit
                            v_grd2 = v_grd2 + vhv2 * s2 * t_hit
                            v_thit = vhv0 * s0 * grd0 + vhv1 * s1 * grd1 + vhv2 * s2 * grd2
                            v_grd0 = v_grd0 - v_thit * gro0
                            v_grd1 = v_grd1 - v_thit * gro1
                            v_grd2 = v_grd2 - v_thit * gro2
                            v_gro0 = v_gro0 - v_thit * grd0
                            v_gro1 = v_gro1 - v_thit * grd1
                            v_gro2 = v_gro2 - v_thit * grd2

                        dot_vg = v_grd0 * grd0 + v_grd1 * grd1 + v_grd2 * grd2
                        v_grdr0 = (v_grd0 - dot_vg * grd0) * grd_inv
                        v_grdr1 = (v_grd1 - dot_vg * grd1) * grd_inv
                        v_grdr2 = (v_grd2 - dot_vg * grd2) * grd_inv

                        s0_m = (s0 > jnp.float32(1e-8)).astype(jnp.float32) * is0
                        s1_m = (s1 > jnp.float32(1e-8)).astype(jnp.float32) * is1
                        s2_m = (s2 > jnp.float32(1e-8)).astype(jnp.float32) * is2

                        vrtr0 = v_grdr0 * is0
                        vrtr1 = v_grdr1 * is1
                        vrtr2 = v_grdr2 * is2

                        if use_hit_distance:
                            gs0_p = gs0_hd - s0_m * (v_gro0 * gro0 + v_grdr0 * grd_r0)
                            gs1_p = gs1_hd - s1_m * (v_gro1 * gro1 + v_grdr1 * grd_r1)
                            gs2_p = gs2_hd - s2_m * (v_gro2 * gro2 + v_grdr2 * grd_r2)
                        else:
                            gs0_p = jnp.float32(-1.0) * s0_m * (v_gro0 * gro0 + v_grdr0 * grd_r0)
                            gs1_p = jnp.float32(-1.0) * s1_m * (v_gro1 * gro1 + v_grdr1 * grd_r1)
                            gs2_p = jnp.float32(-1.0) * s2_m * (v_gro2 * gro2 + v_grdr2 * grd_r2)

                        vrtd0 = v_gro0 * is0
                        vrtd1 = v_gro1 * is1
                        vrtd2 = v_gro2 * is2

                        gm0_p = jnp.float32(-1.0) * (r00 * vrtd0 + r01 * vrtd1 + r02 * vrtd2)
                        gm1_p = jnp.float32(-1.0) * (r10 * vrtd0 + r11 * vrtd1 + r12 * vrtd2)
                        gm2_p = jnp.float32(-1.0) * (r20 * vrtd0 + r21 * vrtd1 + r22 * vrtd2)

                        vr00 = d0 * vrtd0 + rd0 * vrtr0
                        vr01 = d0 * vrtd1 + rd0 * vrtr1
                        vr02 = d0 * vrtd2 + rd0 * vrtr2
                        vr10 = d1 * vrtd0 + rd1 * vrtr0
                        vr11 = d1 * vrtd1 + rd1 * vrtr1
                        vr12 = d1 * vrtd2 + rd1 * vrtr2
                        vr20 = d2_v * vrtd0 + rd2 * vrtr0
                        vr21 = d2_v * vrtd1 + rd2 * vrtr1
                        vr22 = d2_v * vrtd2 + rd2 * vrtr2
                        if return_normals:
                            vr02 = vr02 + sign_n * fac * vn0
                            vr12 = vr12 + sign_n * fac * vn1
                            vr22 = vr22 + sign_n * fac * vn2

                        vw_p = jnp.float32(2.0) * (
                            y * vr02 + z * vr10 + x * vr21 - z * vr01 - x * vr12 - y * vr20
                        )
                        vx_p = jnp.float32(2.0) * (
                            y * vr01
                            + z * vr02
                            + y * vr10
                            - jnp.float32(2.0) * x * vr11
                            - w * vr12
                            + z * vr20
                            + w * vr21
                            - jnp.float32(2.0) * x * vr22
                        )
                        vy_p = jnp.float32(2.0) * (
                            jnp.float32(-2.0) * y * vr00
                            + x * vr01
                            + w * vr02
                            + x * vr10
                            + z * vr12
                            - w * vr20
                            + z * vr21
                            - jnp.float32(2.0) * y * vr22
                        )
                        vz_p = jnp.float32(2.0) * (
                            jnp.float32(-2.0) * z * vr00
                            - w * vr01
                            + x * vr02
                            + w * vr10
                            - jnp.float32(2.0) * z * vr11
                            + y * vr12
                            + x * vr20
                            + y * vr21
                        )
                        dot_p = vw_p * w + vx_p * x + vy_p * y + vz_p * z
                        gq0_p = (vw_p - dot_p * w) * q_inv
                        gq1_p = (vx_p - dot_p * x) * q_inv
                        gq2_p = (vy_p - dot_p * y) * q_inv
                        gq3_p = (vz_p - dot_p * z) * q_inv

                        pack_vecs = [
                            gm0_p,
                            gm1_p,
                            gm2_p,
                            gq0_p,
                            gq1_p,
                            gq2_p,
                            gq3_p,
                            gs0_p,
                            gs1_p,
                            gs2_p,
                            gop_p,
                            *col_grad_vecs,
                        ]
                        mgpu_warp_reduce_store_pack(
                            s_grad_ref, k, chunk_sz, pack_vecs, active_mask=hit
                        )

                        return (T_b, tuple(buf_list), bn0_n, bn1_n, bn2_n, any_c | any_hit)

                    return lax.cond(any_hit, _do_hit, lambda _: st, None)

                init_st = (T, buf, bn0, bn1, bn2, jnp.bool_(False))
                T_n, buf_n, bn0_n, bn1_n, bn2_n, chunk_any = lax.fori_loop(
                    0, chunk_sz, inner, init_st
                )

                def _flush(_):
                    mgpu_flush_smem_atomics(
                        s_idx_ref,
                        s_grad_ref,
                        chunk_sz=chunk_sz,
                        flush_specs=flush_specs,
                        grad_warps=4,
                    )
                    return None

                lax.cond(chunk_any, _flush, lambda _: None, None)
                return (base_step - jnp.int32(chunk_sz), T_n, buf_n, bn0_n, bn1_n, bn2_n)

            lax.while_loop(cond, body, (block_max_last, T_final, buf0, bn_init, bn_init, bn_init))

    n_attr = len(
        bwd_fields_count := [0]
        * (
            11
            + (
                len([x for x in range(cdim) if not (use_hit_distance and x == cdim - 1)])
                if prefetch_col
                else 0
            )
        )
    )
    n_grad = 11 + (
        len([x for x in range(cdim) if not (use_hit_distance and x == cdim - 1)])
        if batch_col
        else 0
    )
    del bwd_fields_count
    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in zero_sizes),
        grid=(total_tiles, subs_per_tile),
        input_output_aliases={n_ro + i: i for i in range(n_grad_bufs)},
        scratch_types=(
            plgpu.SMEM((2 * chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
            plgpu.SMEM((4 * n_grad * chunk_sz,), jnp.float32),
        ),
    )(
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
        ft_1d,
        ll_1d,
        v_rgb_1d,
        v_alpha_1d,
        v_rnor_1d,
        *zero_bufs,
    )
    gm, gq, gs, gcol, gop = res[:5]
    gbg = res[5] if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    return gm, gq, gs, gcol, gop, gbg


def _backward_eval3d_ray_grads_pallas(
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
    ft_1d: Array,
    ll_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    v_rnor_1d: Array,
    *,
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    pinhole_inline: bool,
) -> tuple[Array, Array]:
    """Dedicated Pallas kernel for Eval3D camera/ray gradients (DCE'd when unused)."""
    if n_isects == 0:
        return jnp.zeros_like(ro_1d), jnp.zeros_like(rd_1d)

    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_w = 16
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, ((n_pix + 127) // 128) * 128)
    chunk_sz = _BWD_CHUNK_EVAL3D
    prefetch_col = cdim <= 8
    ro_sz = int(ro_1d.size)
    rd_sz = int(rd_1d.size)
    zero_bufs = (
        mgpu_zero_buffers([ro_sz, rd_sz])
        if pinhole_inline
        else [
            jnp.zeros((ro_sz,), dtype=jnp.float32),
            jnp.zeros((rd_sz,), dtype=jnp.float32),
        ]
    )
    n_ro = 17

    def kernel(*k_args):
        (
            m_ref,
            q_ref,
            s_ref,
            col_ref,
            opa_ref,
            ro_ref,
            rd_ref,
            rv_ref,
            off_ref,
            fid_ref,
            bg_ref,
            msk_ref,
            ft_ref,
            ll_ref,
            vrgb_ref,
            va_ref,
            vnor_ref,
        ) = k_args[:n_ro]
        g_ro_ref, g_rd_ref = k_args[n_ro + 2 : n_ro + 4]
        s_idx_ref, s_attr_ref = k_args[n_ro + 4 :]

        tile_global = mgpu_program_id(0)
        sub_id = mgpu_program_id(1)
        sub_y = sub_id // jnp.int32(subs_x)
        sub_x = sub_id % jnp.int32(subs_x)
        img_id = tile_global // jnp.int32(num_tiles_per_img)
        b_idx = img_id // jnp.int32(C)
        tile_local = tile_global % jnp.int32(num_tiles_per_img)
        ty = tile_local // jnp.int32(tw)
        tx = tile_local % jnp.int32(tw)

        idx_flat = mgpu_arange(vec_n, jnp.int32)
        ly = idx_flat // jnp.int32(sub_w)
        lx = idx_flat % jnp.int32(sub_w)
        ys = ty * jnp.int32(tile_size) + sub_y * jnp.int32(sub_h) + ly
        xs = tx * jnp.int32(tile_size) + sub_x * jnp.int32(sub_w) + lx
        in_img = (idx_flat < jnp.int32(n_pix)) & (ys < jnp.int32(height)) & (xs < jnp.int32(width))
        pix_idx = (img_id * jnp.int32(height) + ys) * jnp.int32(width) + xs

        ro0, ro1, ro2, rd0, rd1, rd2, r_ok = _load_rays(
            ro_ref, rd_ref, rv_ref, img_id, xs, ys, pix_idx, in_img, pinhole_inline
        )

        start = off_ref[tile_global]
        my_last = mgpu_load(ll_ref, pix_idx, mask=r_ok, other=jnp.int32(-1))
        if has_mask:
            msk_ok = mgpu_load(msk_ref, tile_global, upcast_i8_to_i32=True) != jnp.int32(0)
            my_last = lax.cond(
                msk_ok,
                lambda x: x,
                lambda _: mgpu_full(vec_n, jnp.int32(-1), jnp.int32),
                my_last,
            )
        T_final = mgpu_load(ft_ref, pix_idx, mask=in_img, other=jnp.float32(1.0))
        v_a = mgpu_load(va_ref, pix_idx, mask=in_img, other=jnp.float32(0.0))
        vr = tuple(
            mgpu_load(
                vrgb_ref,
                pix_idx * jnp.int32(cdim) + jnp.int32(c),
                mask=in_img,
                other=jnp.float32(0.0),
            )
            for c in range(cdim)
        )
        z1d = mgpu_zeros(vec_n, jnp.float32)
        if return_normals:
            vn0 = mgpu_load(vnor_ref, pix_idx * jnp.int32(3), mask=in_img, other=jnp.float32(0.0))
            vn1 = mgpu_load(
                vnor_ref, pix_idx * jnp.int32(3) + jnp.int32(1), mask=in_img, other=jnp.float32(0.0)
            )
            vn2 = mgpu_load(
                vnor_ref, pix_idx * jnp.int32(3) + jnp.int32(2), mask=in_img, other=jnp.float32(0.0)
            )
            bn_init = z1d
        else:
            vn0 = vn1 = vn2 = jnp.float32(0.0)
            bn_init = jnp.float32(0.0)

        bg_dot = z1d
        if has_bg:
            for c in range(cdim):
                bg_c = bg_ref[img_id * jnp.int32(cdim) + jnp.int32(c)]
                bg_dot = bg_dot + bg_c * vr[c]
        tf_vabg = T_final * (v_a - bg_dot) if has_bg else T_final * v_a

        bwd_fields: list[tuple[bool, object, int, int, float]] = [
            (True, m_ref, 3, 0, 0.0),
            (True, m_ref, 3, 1, 0.0),
            (True, m_ref, 3, 2, 0.0),
            (True, q_ref, 4, 0, 1.0),
            (True, q_ref, 4, 1, 0.0),
            (True, q_ref, 4, 2, 0.0),
            (True, q_ref, 4, 3, 0.0),
            (True, s_ref, 3, 0, 1.0),
            (True, s_ref, 3, 1, 1.0),
            (True, s_ref, 3, 2, 1.0),
            (False, opa_ref, 1, 0, 0.0),
        ]
        col_row: list[int] = []
        if prefetch_col:
            for c in range(cdim):
                if not (use_hit_distance and c == cdim - 1):
                    col_row.append(len(bwd_fields))
                    bwd_fields.append((False, col_ref, cdim, c, 0.0))
                else:
                    col_row.append(-1)

        block_max_last = jnp.max(my_last)
        buf0 = tuple(z1d for _ in range(cdim))
        last_isect = max(n_isects - 1, 0)

        def cond(carry):
            return carry[0] >= jnp.int32(0)

        def body(carry):
            base_step, T, buf, bn0, bn1, bn2, gro_a0, gro_a1, gro_a2, grd_a0, grd_a1, grd_a2 = carry
            mgpu_prefetch_chunk_to_smem(
                fid_ref,
                s_idx_ref,
                s_attr_ref,
                base_step=base_step,
                start=start,
                end_or_last=jnp.int32(last_isect),
                chunk_sz=chunk_sz,
                reverse=True,
                field_specs=bwd_fields,
                s_grad=None,
                n_grad_rows=0,
                grad_warps=4,
                b_offset=b_idx * jnp.int32(N),
                mod_n_gauss=N,
            )

            def inner(k, st):
                T_s, buf_s, bn0_s, bn1_s, bn2_s, roa0, roa1, roa2, rda0, rda1, rda2 = st
                step = base_step - jnp.int32(k)
                k_i32 = jnp.int32(k)
                flat_g = mgpu_smem_load_scalar(s_idx_ref, k_i32)
                fg = jnp.maximum(flat_g, jnp.int32(0))

                qw = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(3 * chunk_sz) + k_i32)
                qx = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(4 * chunk_sz) + k_i32)
                qy = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(5 * chunk_sz) + k_i32)
                qz = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(6 * chunk_sz) + k_i32)
                _, _, _, _, _, r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_rot(
                    qw, qx, qy, qz
                )
                s0 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(7 * chunk_sz) + k_i32)
                s1 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(8 * chunk_sz) + k_i32)
                s2 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(9 * chunk_sz) + k_i32)
                is0 = jnp.float32(1.0) / jnp.maximum(s0, jnp.float32(1e-8))
                is1 = jnp.float32(1.0) / jnp.maximum(s1, jnp.float32(1e-8))
                is2 = jnp.float32(1.0) / jnp.maximum(s2, jnp.float32(1e-8))
                rs00, rs10, rs20 = r00 * is0, r10 * is0, r20 * is0
                rs01, rs11, rs21 = r01 * is1, r11 * is1, r21 * is1
                rs02, rs12, rs22 = r02 * is2, r12 * is2, r22 * is2

                mx = mgpu_smem_load_scalar(s_attr_ref, k_i32)
                my = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(chunk_sz) + k_i32)
                mz = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(2 * chunk_sz) + k_i32)
                d0 = ro0 - mx
                d1 = ro1 - my
                d2_v = ro2 - mz

                gro0 = rs00 * d0 + rs10 * d1 + rs20 * d2_v
                gro1 = rs01 * d0 + rs11 * d1 + rs21 * d2_v
                gro2 = rs02 * d0 + rs12 * d1 + rs22 * d2_v
                grd_r0 = rs00 * rd0 + rs10 * rd1 + rs20 * rd2
                grd_r1 = rs01 * rd0 + rs11 * rd1 + rs21 * rd2
                grd_r2 = rs02 * rd0 + rs12 * rd1 + rs22 * rd2
                grd_inv = lax.rsqrt(
                    jnp.maximum(
                        grd_r0 * grd_r0 + grd_r1 * grd_r1 + grd_r2 * grd_r2, jnp.float32(1e-16)
                    )
                )
                grd0 = grd_r0 * grd_inv
                grd1 = grd_r1 * grd_inv
                grd2 = grd_r2 * grd_inv
                t_hit = jnp.float32(0.0) - (grd0 * gro0 + grd1 * gro1 + grd2 * gro2)

                cx = grd1 * gro2 - grd2 * gro1
                cy = grd2 * gro0 - grd0 * gro2
                cz = grd0 * gro1 - grd1 * gro0
                dist2 = cx * cx + cy * cy + cz * cz
                vis = jnp.exp2(jnp.float32(_NEG_HALF_LOG2E) * dist2)
                op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(10 * chunk_sz) + k_i32)
                raw_alpha = op * vis
                alpha = jnp.minimum(jnp.float32(MAX_ALPHA), raw_alpha)
                hit = (
                    (flat_g >= jnp.int32(0))
                    & r_ok
                    & (step <= my_last)
                    & (t_hit >= jnp.float32(0.0))
                    & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                )
                any_hit = mgpu_any_cta(hit)

                def _do_hit(_):
                    ra = jnp.float32(1.0) / jnp.maximum(
                        jnp.float32(MIN_ONE_MINUS_ALPHA), jnp.float32(1.0) - alpha
                    )
                    T_b = jnp.where(hit, T_s * ra, T_s)
                    fac = jnp.where(hit, alpha * T_b, jnp.float32(0.0))
                    va_term = tf_vabg * ra
                    base_c = fg * jnp.int32(cdim)
                    buf_list = []
                    hv0 = hv1 = hv2 = hd = z1d
                    for c in range(cdim):
                        if use_hit_distance and c == cdim - 1:
                            hv0 = s0 * grd0 * t_hit
                            hv1 = s1 * grd1 * t_hit
                            hv2 = s2 * grd2 * t_hit
                            hd = jnp.sqrt(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
                            va_term = va_term + (hd * T_b - buf_s[c] * ra) * vr[c]
                            buf_list.append(buf_s[c] + hd * fac)
                        else:
                            col_c = (
                                mgpu_smem_load_scalar(
                                    s_attr_ref, jnp.int32(col_row[c] * chunk_sz) + k_i32
                                )
                                if prefetch_col
                                else col_ref[base_c + jnp.int32(c)]
                            )
                            va_term = va_term + (col_c * T_b - buf_s[c] * ra) * vr[c]
                            buf_list.append(buf_s[c] + col_c * fac)

                    if return_normals:
                        n_dot = r02 * rd0 + r12 * rd1 + r22 * rd2
                        sign_n = jnp.where(
                            n_dot > jnp.float32(0.0), jnp.float32(-1.0), jnp.float32(1.0)
                        )
                        nv0 = sign_n * r02
                        nv1 = sign_n * r12
                        nv2 = sign_n * r22
                        va_term = (
                            va_term
                            + (nv0 * T_b - bn0_s * ra) * vn0
                            + (nv1 * T_b - bn1_s * ra) * vn1
                            + (nv2 * T_b - bn2_s * ra) * vn2
                        )
                        bn0_n = bn0_s + nv0 * fac
                        bn1_n = bn1_s + nv1 * fac
                        bn2_n = bn2_s + nv2 * fac
                    else:
                        bn0_n, bn1_n, bn2_n = bn0_s, bn1_s, bn2_s

                    unclamped = hit & (raw_alpha <= jnp.float32(MAX_ALPHA))
                    va_m = jnp.where(unclamped, va_term, jnp.float32(0.0))
                    v_d2 = jnp.float32(-0.5) * raw_alpha * va_m
                    vcx = jnp.float32(2.0) * v_d2 * cx
                    vcy = jnp.float32(2.0) * v_d2 * cy
                    vcz = jnp.float32(2.0) * v_d2 * cz
                    v_grd0 = gro1 * vcz - gro2 * vcy
                    v_grd1 = gro2 * vcx - gro0 * vcz
                    v_grd2 = gro0 * vcy - gro1 * vcx
                    v_gro0 = vcy * grd2 - vcz * grd1
                    v_gro1 = vcz * grd0 - vcx * grd2
                    v_gro2 = vcx * grd1 - vcy * grd0

                    if use_hit_distance:
                        v_hd = fac * vr[cdim - 1]
                        hd_ok = hd > jnp.float32(1e-12)
                        inv_hd = jnp.where(
                            hd_ok,
                            v_hd / jnp.where(hd_ok, hd, jnp.float32(1.0)),
                            jnp.float32(0.0),
                        )
                        vhv0 = hv0 * inv_hd
                        vhv1 = hv1 * inv_hd
                        vhv2 = hv2 * inv_hd
                        v_grd0 = v_grd0 + vhv0 * s0 * t_hit
                        v_grd1 = v_grd1 + vhv1 * s1 * t_hit
                        v_grd2 = v_grd2 + vhv2 * s2 * t_hit
                        v_thit = vhv0 * s0 * grd0 + vhv1 * s1 * grd1 + vhv2 * s2 * grd2
                        v_grd0 = v_grd0 - v_thit * gro0
                        v_grd1 = v_grd1 - v_thit * gro1
                        v_grd2 = v_grd2 - v_thit * gro2
                        v_gro0 = v_gro0 - v_thit * grd0
                        v_gro1 = v_gro1 - v_thit * grd1
                        v_gro2 = v_gro2 - v_thit * grd2

                    dot_vg = v_grd0 * grd0 + v_grd1 * grd1 + v_grd2 * grd2
                    v_grdr0 = (v_grd0 - dot_vg * grd0) * grd_inv
                    v_grdr1 = (v_grd1 - dot_vg * grd1) * grd_inv
                    v_grdr2 = (v_grd2 - dot_vg * grd2) * grd_inv

                    vrtr0 = v_grdr0 * is0
                    vrtr1 = v_grdr1 * is1
                    vrtr2 = v_grdr2 * is2
                    vrtd0 = v_gro0 * is0
                    vrtd1 = v_gro1 * is1
                    vrtd2 = v_gro2 * is2

                    gro_p0 = jnp.where(
                        hit, r00 * vrtd0 + r01 * vrtd1 + r02 * vrtd2, jnp.float32(0.0)
                    )
                    gro_p1 = jnp.where(
                        hit, r10 * vrtd0 + r11 * vrtd1 + r12 * vrtd2, jnp.float32(0.0)
                    )
                    gro_p2 = jnp.where(
                        hit, r20 * vrtd0 + r21 * vrtd1 + r22 * vrtd2, jnp.float32(0.0)
                    )
                    grd_p0 = jnp.where(
                        hit, r00 * vrtr0 + r01 * vrtr1 + r02 * vrtr2, jnp.float32(0.0)
                    )
                    grd_p1 = jnp.where(
                        hit, r10 * vrtr0 + r11 * vrtr1 + r12 * vrtr2, jnp.float32(0.0)
                    )
                    grd_p2 = jnp.where(
                        hit, r20 * vrtr0 + r21 * vrtr1 + r22 * vrtr2, jnp.float32(0.0)
                    )

                    return (
                        T_b,
                        tuple(buf_list),
                        bn0_n,
                        bn1_n,
                        bn2_n,
                        roa0 + gro_p0,
                        roa1 + gro_p1,
                        roa2 + gro_p2,
                        rda0 + grd_p0,
                        rda1 + grd_p1,
                        rda2 + grd_p2,
                    )

                return lax.cond(any_hit, _do_hit, lambda _: st, None)

            T_n, buf_n, bn0_n, bn1_n, bn2_n, ra0, ra1, ra2, da0, da1, da2 = lax.fori_loop(
                0,
                chunk_sz,
                inner,
                (T, buf, bn0, bn1, bn2, gro_a0, gro_a1, gro_a2, grd_a0, grd_a1, grd_a2),
            )
            return (
                base_step - jnp.int32(chunk_sz),
                T_n,
                buf_n,
                bn0_n,
                bn1_n,
                bn2_n,
                ra0,
                ra1,
                ra2,
                da0,
                da1,
                da2,
            )

        out_carry = lax.while_loop(
            cond,
            body,
            (
                block_max_last,
                T_final,
                buf0,
                bn_init,
                bn_init,
                bn_init,
                z1d,
                z1d,
                z1d,
                z1d,
                z1d,
                z1d,
            ),
        )
        gro_acc0, gro_acc1, gro_acc2, grd_acc0, grd_acc1, grd_acc2 = out_carry[6:12]
        valid_out = in_img & r_ok
        if pinhole_inline:
            cb = img_id * jnp.int32(16)
            inv_fx_c = ro_ref[cb + jnp.int32(12)]
            inv_fy_c = ro_ref[cb + jnp.int32(13)]
            cx_c = ro_ref[cb + jnp.int32(14)]
            cy_c = ro_ref[cb + jnp.int32(15)]
            dx_p = xs.astype(jnp.float32) + jnp.float32(0.5) - cx_c
            dy_p = ys.astype(jnp.float32) + jnp.float32(0.5) - cy_c
            u0 = dx_p * inv_fx_c
            u1 = dy_p * inv_fy_c
            inv_d = lax.rsqrt(u0 * u0 + u1 * u1 + jnp.float32(1.0))
            dc0 = u0 * inv_d
            dc1 = u1 * inv_d
            dc2 = inv_d
            cr0_c = ro_ref[cb + jnp.int32(3)]
            cr1_c = ro_ref[cb + jnp.int32(4)]
            cr2_c = ro_ref[cb + jnp.int32(5)]
            cr3_c = ro_ref[cb + jnp.int32(6)]
            cr4_c = ro_ref[cb + jnp.int32(7)]
            cr5_c = ro_ref[cb + jnp.int32(8)]
            cr6_c = ro_ref[cb + jnp.int32(9)]
            cr7_c = ro_ref[cb + jnp.int32(10)]
            cr8_c = ro_ref[cb + jnp.int32(11)]
            g_dc0 = cr0_c * grd_acc0 + cr3_c * grd_acc1 + cr6_c * grd_acc2
            g_dc1 = cr1_c * grd_acc0 + cr4_c * grd_acc1 + cr7_c * grd_acc2
            g_dc2 = cr2_c * grd_acc0 + cr5_c * grd_acc1 + cr8_c * grd_acc2
            dot_gdc = g_dc0 * dc0 + g_dc1 * dc1 + g_dc2 * dc2
            g_u0 = (g_dc0 - dot_gdc * dc0) * inv_d
            g_u1 = (g_dc1 - dot_gdc * dc1) * inv_d
            gp_vals = (
                gro_acc0,
                gro_acc1,
                gro_acc2,
                grd_acc0 * dc0,
                grd_acc0 * dc1,
                grd_acc0 * dc2,
                grd_acc1 * dc0,
                grd_acc1 * dc1,
                grd_acc1 * dc2,
                grd_acc2 * dc0,
                grd_acc2 * dc1,
                grd_acc2 * dc2,
                g_u0 * dx_p,
                g_u1 * dy_p,
                jnp.float32(-1.0) * g_u0 * inv_fx_c,
                jnp.float32(-1.0) * g_u1 * inv_fy_c,
            )
            for idx_p, gv in enumerate(gp_vals):
                s_val = jnp.sum(jnp.where(valid_out, gv, jnp.float32(0.0)))
                mgpu_atomic_add(
                    g_ro_ref, cb + jnp.int32(idx_p), s_val, mask=(s_val != jnp.float32(0.0))
                )
        else:
            mgpu_store(
                g_ro_ref, pix_idx * jnp.int32(3), jnp.where(valid_out, gro_acc0, z1d), mask=in_img
            )
            mgpu_store(
                g_ro_ref,
                pix_idx * jnp.int32(3) + jnp.int32(1),
                jnp.where(valid_out, gro_acc1, z1d),
                mask=in_img,
            )
            mgpu_store(
                g_ro_ref,
                pix_idx * jnp.int32(3) + jnp.int32(2),
                jnp.where(valid_out, gro_acc2, z1d),
                mask=in_img,
            )
            mgpu_store(
                g_rd_ref, pix_idx * jnp.int32(3), jnp.where(valid_out, grd_acc0, z1d), mask=in_img
            )
            mgpu_store(
                g_rd_ref,
                pix_idx * jnp.int32(3) + jnp.int32(1),
                jnp.where(valid_out, grd_acc1, z1d),
                mask=in_img,
            )
            mgpu_store(
                g_rd_ref,
                pix_idx * jnp.int32(3) + jnp.int32(2),
                jnp.where(valid_out, grd_acc2, z1d),
                mask=in_img,
            )

    n_attr = 11 + (
        len([x for x in range(cdim) if not (use_hit_distance and x == cdim - 1)])
        if prefetch_col
        else 0
    )
    res_rg = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((ro_sz,), jnp.float32),
            jax.ShapeDtypeStruct((rd_sz,), jnp.float32),
        ),
        grid=(total_tiles, subs_per_tile),
        input_output_aliases={n_ro: 0, n_ro + 1: 1},
        scratch_types=(
            plgpu.SMEM((2 * chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
        ),
    )(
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
        ft_1d,
        ll_1d,
        v_rgb_1d,
        v_alpha_1d,
        v_rnor_1d,
        *zero_bufs,
    )
    return res_rg[0], res_rg[1]


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30),
)
def _eval3d_pallas_op(
    m_bn,
    q_bn,
    s_bn,
    col_in,
    opa_in,
    bg,
    ro_a,
    rd_a,
    rv_a,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    B: int,
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    tile_size: int,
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
    compute_ray_grad: bool,
):
    del B, compute_ray_grad
    rgb, alpha, rnor, _, last_local, cnt = _forward_eval3d_pallas(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        n_imgs=n_imgs,
        C=C,
        N=N,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        pinhole_inline=pinhole_inline,
        has_pair_count=has_pair_count,
        save_bwd_state=False,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3) if return_normals else rnor,
        last_local,
        cnt,
    )


def _eval3d_pallas_fwd(
    m_bn,
    q_bn,
    s_bn,
    col_in,
    opa_in,
    bg,
    ro_a,
    rd_a,
    rv_a,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    B,
    n_imgs,
    C,
    N,
    width,
    height,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    use_hit_distance,
    return_normals,
    pinhole_inline,
    has_pair_count,
    compute_ray_grad,
):
    del B, compute_ray_grad
    rgb, alpha, rnor, final_t, last_local, cnt = _forward_eval3d_pallas(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        n_imgs=n_imgs,
        C=C,
        N=N,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        pinhole_inline=pinhole_inline,
        has_pair_count=has_pair_count,
        save_bwd_state=True,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3) if return_normals else rnor,
        last_local,
        cnt,
    ), (
        m_bn,
        q_bn,
        s_bn,
        col_in,
        opa_in,
        bg,
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
    )


def _eval3d_pallas_bwd(
    B,
    n_imgs,
    C,
    N,
    width,
    height,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    use_hit_distance,
    return_normals,
    pinhole_inline,
    has_pair_count,
    compute_ray_grad,
    res,
    cotangents,
):
    del has_pair_count
    (
        m_bn,
        q_bn,
        s_bn,
        col_in,
        opa_in,
        bg,
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
    ) = res
    v_rgb, v_alpha, v_rnor, _, _ = cotangents
    v_rgb_f = v_rgb.astype(jnp.float32).reshape(-1)
    v_alpha_f = v_alpha.astype(jnp.float32).reshape(-1)
    v_rnor_f = v_rnor.astype(jnp.float32).reshape(-1)
    gm, gq, gs, gcol, gop, gbg = _backward_eval3d_pallas(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        bg,
        msk_a,
        final_t,
        last_local,
        v_rgb_f,
        v_alpha_f,
        v_rnor_f,
        B=B,
        n_imgs=n_imgs,
        C=C,
        N=N,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        pinhole_inline=pinhole_inline,
    )
    if compute_ray_grad:
        g_ro, g_rd = _backward_eval3d_ray_grads_pallas(
            m_bn.reshape(-1),
            q_bn.reshape(-1),
            s_bn.reshape(-1),
            col_in.reshape(-1),
            opa_in.reshape(-1),
            ro_a,
            rd_a,
            rv_a,
            off_a,
            fid_a,
            bg,
            msk_a,
            final_t,
            last_local,
            v_rgb_f,
            v_alpha_f,
            v_rnor_f,
            n_imgs=n_imgs,
            C=C,
            N=N,
            width=width,
            height=height,
            tile_size=tile_size,
            tw=tw,
            th=th,
            n_isects=n_isects,
            cdim=cdim,
            has_bg=has_bg,
            has_mask=has_mask,
            use_hit_distance=use_hit_distance,
            return_normals=return_normals,
            pinhole_inline=pinhole_inline,
        )
    else:
        g_ro = jnp.zeros_like(ro_a)
        g_rd = jnp.zeros_like(rd_a)
    return (
        gm[: B * N * 3].reshape(B, N, 3),
        gq[: B * N * 4].reshape(B, N, 4),
        gs[: B * N * 3].reshape(B, N, 3),
        gcol[: n_imgs * N * cdim].reshape(n_imgs * N, cdim),
        gop[: n_imgs * N],
        gbg if has_bg else jnp.zeros_like(bg),
        g_ro,
        g_rd,
        None,
        None,
        None,
        None,
        None,
    )


_eval3d_pallas_op.defvjp(_eval3d_pallas_fwd, _eval3d_pallas_bwd)


def rasterize_eval3d_pallas(
    means: Array,
    quats: Array,
    scales: Array,
    colors: Array,
    opacities: Array,
    ray_o: Array | None,
    ray_d: Array | None,
    ray_valid: Array | None,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    use_hit_distance: bool = False,
    return_normals: bool = False,
    return_sample_counts: bool = False,
    return_last_ids: bool = True,
    pinhole_cam: Array | None = None,
    *,
    pair_count: Array | None = None,
    compute_ray_grad: bool = False,
) -> tuple[Array, Array, Array | None, Array | None, Array | None]:
    """Pallas Mosaic GPU Eval3D ray-Gaussian rasterizer with exact custom_vjp."""
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(isect_offsets.shape[-3])
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = B * C
    D = int(colors.shape[-1])
    n_isects = int(flatten_ids.shape[0])
    out_shape = (*batch_shape, C, image_height, image_width)
    if n_imgs == 0 or image_width == 0 or image_height == 0 or TH == 0 or TW == 0:
        return (
            jnp.zeros((*out_shape, D), dtype=jnp.float32),
            jnp.zeros((*out_shape, 1), dtype=jnp.float32),
            jnp.zeros((*out_shape, 3), dtype=jnp.float32) if return_normals else None,
            jnp.zeros((n_imgs * image_height * image_width,), dtype=jnp.int32)
            if return_last_ids
            else None,
            jnp.zeros(out_shape, dtype=jnp.int32) if return_sample_counts else None,
        )

    means_bn = means.astype(jnp.float32).reshape(B, N, 3)
    quats_bn = quats.astype(jnp.float32).reshape(B, N, 4)
    scales_bn = scales.astype(jnp.float32).reshape(B, N, 3)
    colors_in = colors.astype(jnp.float32).reshape(n_imgs * N, D)
    opas_in = opacities.astype(jnp.float32).reshape(n_imgs * N)
    pinhole_inline = pinhole_cam is not None
    if pinhole_inline:
        ro_raw = pinhole_cam.astype(jnp.float32).reshape(-1)
        ro_1d = ro_raw if compute_ray_grad else jax.lax.stop_gradient(ro_raw)
        rd_1d = jnp.zeros((1,), dtype=jnp.float32)
        rv_1d = jnp.zeros((1,), dtype=jnp.int8)
    else:
        assert ray_o is not None and ray_d is not None and ray_valid is not None
        ro_raw = (
            jnp.broadcast_to(ray_o, (n_imgs, image_height, image_width, 3))
            .astype(jnp.float32)
            .reshape(-1)
        )
        rd_raw = (
            jnp.broadcast_to(ray_d, (n_imgs, image_height, image_width, 3))
            .astype(jnp.float32)
            .reshape(-1)
        )
        ro_1d = ro_raw if compute_ray_grad else jax.lax.stop_gradient(ro_raw)
        rd_1d = rd_raw if compute_ray_grad else jax.lax.stop_gradient(rd_raw)
        rv_1d = jax.lax.stop_gradient(
            jnp.broadcast_to(ray_valid, (n_imgs, image_height, image_width))
            .astype(jnp.int8)
            .reshape(-1)
        )
    offsets_1d = isect_offsets.astype(jnp.int32).reshape(-1)
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    has_bg = backgrounds is not None
    bg_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_bg
        else _normalize_backgrounds(backgrounds, (*batch_shape, C), n_imgs, D, jnp.float32).reshape(
            -1
        )
    )
    has_mask = masks is not None
    mask_arg = (
        jnp.zeros((1,), dtype=jnp.int8)
        if not has_mask
        else _normalize_tile_masks(masks, (*batch_shape, C), n_imgs, TH, TW, jnp.int8).reshape(-1)
    )
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )

    rgb, alpha, rnor, last_local, cnt = _eval3d_pallas_op(
        means_bn,
        quats_bn,
        scales_bn,
        colors_in,
        opas_in,
        bg_arg,
        ro_1d,
        rd_1d,
        rv_1d,
        offsets_1d,
        fids_safe,
        mask_arg,
        pc_arg,
        B,
        n_imgs,
        C,
        N,
        image_width,
        image_height,
        tile_size,
        TW,
        TH,
        n_isects,
        D,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        pinhole_inline,
        has_pc,
        bool(compute_ray_grad),
    )
    out_shape = (*batch_shape, C, image_height, image_width)
    return (
        rgb.reshape(*out_shape, D),
        alpha.reshape(*out_shape, 1),
        last_local.reshape(*out_shape) if return_last_ids else None,
        cnt.reshape(*out_shape) if return_sample_counts else None,
        rnor.reshape(*out_shape, 3) if return_normals else None,
    )


__all__ = ["rasterize_eval3d_pallas"]
