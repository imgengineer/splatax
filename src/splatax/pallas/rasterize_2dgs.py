"""Pallas Mosaic GPU 2DGS surfel tile-sorted forward & analytical backward rasterizer."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, scf
from jaxlib.mlir.dialects import gpu as gpu_d
from jaxlib.mlir.dialects import math as math_d
from jaxlib.mlir.dialects import memref as memref_d

from .._constants import (
    ALPHA_THRESHOLD,
    FILTER_INV_SQUARE_2DGS,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from .._math import _normalize_backgrounds, _normalize_tile_masks
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _emit_atomic_add_elem,
    _extract_splat,
    _mlir_reduce_bg_and_last,
    _mlir_warp_reduce_store_packed,
    _ptx_abs,
    _ptx_bar_red_or_cta,
    _ptx_cp_async_16,
    _ptx_cp_async_commit,
    _ptx_cp_async_wait_all,
    _ptx_ex2_approx,
    _ptx_rcp_approx,
    _ptx_st_global_v4_f32,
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

_NEG_LOG2E: float = -1.4426950408889634
_FWD_CHUNK_2DGS: int = 64
_FWD_FUSED_SOA_CHUNK_2DGS: int = 64
_BWD_CHUNK_2DGS: int = 32
_NO_REDUCE = plgpu.CompilerParams(reduction_scratch_bytes=0)


def _mlir_compute_cofactors(
    m00: ir.Value,
    m01: ir.Value,
    m02: ir.Value,
    m10: ir.Value,
    m11: ir.Value,
    m12: ir.Value,
    m20: ir.Value,
    m21: ir.Value,
    m22: ir.Value,
    mx: ir.Value,
    my: ir.Value,
) -> tuple[ir.Value, ...]:
    """Compute (mx, my)-centered 2DGS cofactors so z(px,py) = c0 + dx*c1 - dy*c2."""
    hu0 = math_d.fma(mx, m20, arith.negf(m00))
    hu1 = math_d.fma(mx, m21, arith.negf(m01))
    hu2 = math_d.fma(mx, m22, arith.negf(m02))
    hv0 = math_d.fma(my, m20, arith.negf(m10))
    hv1 = math_d.fma(my, m21, arith.negf(m11))
    hv2 = math_d.fma(my, m22, arith.negf(m12))
    return (
        math_d.fma(hu1, hv2, arith.negf(arith.mulf(hu2, hv1))),
        math_d.fma(hu2, hv0, arith.negf(arith.mulf(hu0, hv2))),
        math_d.fma(hu0, hv1, arith.negf(arith.mulf(hu1, hv0))),
        math_d.fma(hv1, m22, arith.negf(arith.mulf(hv2, m21))),
        math_d.fma(hv2, m20, arith.negf(arith.mulf(hv0, m22))),
        math_d.fma(hv0, m21, arith.negf(arith.mulf(hv1, m20))),
        math_d.fma(hu1, m22, arith.negf(arith.mulf(hu2, m21))),
        math_d.fma(hu2, m20, arith.negf(arith.mulf(hu0, m22))),
        math_d.fma(hu0, m21, arith.negf(arith.mulf(hu1, m20))),
    )


def _subtile_shape(tile_size: int, target_h: int, target_w: int) -> tuple[int, int, int, int]:
    sub_h = min(tile_size, target_h)
    sub_w = min(tile_size, target_w)
    return (
        sub_h,
        sub_w,
        (tile_size + sub_h - 1) // sub_h,
        (tile_size + sub_w - 1) // sub_w,
    )


def _aos_stride_2dgs(cdim: int) -> int:
    return 16 if cdim <= 1 else 20


def _should_use_aos_2dgs(
    tile_size: int, cdim: int, m_count: int, n_isects: int, save_bwd_state: bool
) -> bool:
    """Gate AoS packing for 16x16 2DGS tiles with cdim <= 4 when reused or dense (>= 2x)."""
    return (
        tile_size == 16
        and cdim <= 4
        and m_count > 0
        and n_isects > 0
        and (save_bwd_state or n_isects >= 2 * m_count)
    )


def _pack_aos_2dgs_pallas(
    m2d_1d: Array,
    rt_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    nor_1d: Array,
    *,
    m_count: int,
    cdim: int,
    aos_stride: int,
    precompute_cofactors: bool = False,
) -> Array:
    """Pack SoA 2DGS attributes into 16B-aligned AoS tuples (16 or 20 f32s) via v4 stores."""
    if m_count <= 0:
        return jnp.zeros((1,), dtype=jnp.float32)

    def kernel(m2d_ref, rt_ref, col_ref, opa_ref, nor_ref, out_ref):
        block_id_arg = mgpu_program_id(0)

        @plgpu.inline_mgpu(
            arg_types=(_REF_RO, _REF_RO, _REF_RO, _REF_RO, _REF_RO, _REF_WO, plgpu.Layout.WG_SPLAT),
            return_type=(),
        )
        def _pack(ctx, m2d_ir, rt_ir, col_ir, opa_ir, nor_ir, out_ir, bid_fa):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            bid = _extract_splat(bid_fa)
            i_i32 = arith.addi(
                arith.muli(bid, arith.constant(i32, 256)), arith.index_cast(i32, tid)
            )
            c0_f32 = arith.constant(f32, 0.0)
            if_in = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, i_i32, arith.constant(i32, m_count))
            )
            with ir.InsertionPoint(if_in.then_block):
                gi = arith.index_cast(idx_ty, i_i32)
                gb_i64 = arith.muli(arith.extsi(i64, i_i32), arith.constant(i64, aos_stride))
                g9 = arith.muli(gi, arith.constant(idx_ty, 9))
                g2 = arith.muli(gi, arith.constant(idx_ty, 2))
                g3 = arith.muli(gi, arith.constant(idx_ty, 3))
                gc = gi if cdim == 1 else arith.muli(gi, arith.constant(idx_ty, cdim))

                rt_vals = [
                    memref_d.load(
                        rt_ir, [g9 if j == 0 else arith.addi(g9, arith.constant(idx_ty, j))]
                    )
                    for j in range(9)
                ]
                mx_v = memref_d.load(m2d_ir, [g2])
                my_v = memref_d.load(m2d_ir, [arith.addi(g2, arith.constant(idx_ty, 1))])
                vals: list[ir.Value] = (
                    list(_mlir_compute_cofactors(*rt_vals, mx_v, my_v))
                    if precompute_cofactors
                    else rt_vals
                )
                vals.extend(
                    (
                        mx_v,
                        my_v,
                        memref_d.load(opa_ir, [gi]),
                        memref_d.load(nor_ir, [g3]),
                        memref_d.load(nor_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]),
                        memref_d.load(nor_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]),
                    )
                )
                for c in range(cdim):
                    vals.append(
                        memref_d.load(
                            col_ir, [gc if c == 0 else arith.addi(gc, arith.constant(idx_ty, c))]
                        )
                    )
                while len(vals) < aos_stride:
                    vals.append(c0_f32)
                for v_i in range(aos_stride // 4):
                    off_i64 = (
                        gb_i64 if v_i == 0 else arith.addi(gb_i64, arith.constant(i64, v_i * 4))
                    )
                    _ptx_st_global_v4_f32(
                        vals[v_i * 4],
                        vals[v_i * 4 + 1],
                        vals[v_i * 4 + 2],
                        vals[v_i * 4 + 3],
                        out_ir,
                        off_i64,
                    )
                scf.yield_([])

        _pack(m2d_ref, rt_ref, col_ref, opa_ref, nor_ref, out_ref, block_id_arg)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m_count * aos_stride,), jnp.float32),
        grid=(pl.cdiv(m_count, 256),),
        num_threads=2,
        compiler_params=_NO_REDUCE,
    )(m2d_1d, rt_1d, col_1d, opa_1d, nor_1d)


def _backward_2dgs_pallas_fused(
    m2d_1d: Array,
    rt_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    nor_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    ft_1d: Array,
    awz_1d: Array,
    ll_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    v_rnor_1d: Array,
    v_dist_1d: Array,
    packed_1d: Array,
    zero_bufs: tuple[Array, ...],
    *,
    zero_sizes: list[int],
    n_imgs: int,
    width: int,
    height: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    distloss: bool,
    absgrad: bool,
    use_aos: bool,
    aos_stride: int,
    has_normal_grad: bool = True,
    has_alpha_grad: bool = True,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Fused MLIR 8x8 quadrant 2DGS backward with SMEM cofactors, cp.async AoS & 2-barrier flush."""
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    chunk_sz = _BWD_CHUNK_2DGS
    n_attr = 15 + cdim
    need_tf_vabg = has_alpha_grad or has_bg
    dx_off = 12 + cdim
    nor_off = dx_off + (2 if absgrad else 0)
    n_fields = nor_off + (3 if has_normal_grad else 0)
    grad_stride = n_fields | 1
    n_ro = 17
    n_grad_bufs = len(zero_sizes)
    last_isect = max(n_isects - 1, 0)
    n_vecs = aos_stride // 4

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
        def _run_bwd_2dgs(ctx, *ir_args):
            del ctx
            (
                m2d_ir,
                rt_ir,
                col_ir,
                opa_ir,
                nor_ir,
                off_ir,
                fid_ir,
                bg_ir,
                msk_ir,
                ft_ir,
                awz_ir,
                ll_ir,
                vrgb_ir,
                va_ir,
                vnor_ir,
                vdist_ir,
                packed_ir,
            ) = ir_args[:n_ro]
            g_out = ir_args[n_ro : n_ro + n_grad_bufs]
            g_m2d_ir, g_rt_ir, g_col_ir, g_opa_ir, g_nor_ir, g_den_ir = g_out[:6]
            g_bg_ir = g_out[6] if has_bg else None

            smem_ir = ir_args[n_ro + n_grad_bufs : -1]
            if use_aos:
                s_aos_ir, s_cof_ir, s_idx_ir, s_grad_ir, s_whit_ir, s_wmax_ir = smem_ir[:6]
                s_attr_ir = None
            else:
                s_idx_ir, s_attr_ir, s_cof_ir, s_grad_ir, s_whit_ir, s_wmax_ir = smem_ir[:6]
                s_aos_ir = None
            s_wbg_ir = smem_ir[6] if has_bg else None
            tile_global = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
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
            cm1_f32 = arith.constant(f32, -1.0)
            c2_f32 = arith.constant(f32, 2.0)
            c_neg_log2e = arith.constant(f32, float(_NEG_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_min_oma = arith.constant(f32, float(MIN_ONE_MINUS_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_flt_inv2 = arith.constant(f32, float(FILTER_INV_SQUARE_2DGS))
            c_zz_eps = arith.constant(f32, 1e-12)

            img_id = arith.divui(tile_global, arith.constant(i32, num_tiles_per_img))
            tile_local = arith.remui(tile_global, arith.constant(i32, num_tiles_per_img))
            ty = arith.divui(tile_local, arith.constant(i32, tw))
            tx = arith.remui(tile_local, arith.constant(i32, tw))

            # Vertical 2-pixel pairing per lane so cofactor z(p=1) = z(p=0) + c2 with 3 adds.
            wx = arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8))
            wy = arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 8))
            px_i = arith.addi(
                arith.addi(arith.muli(tx, arith.constant(i32, 16)), wx),
                arith.andi(lane, arith.constant(i32, 7)),
            )
            py0_i = arith.addi(
                arith.addi(arith.muli(ty, arith.constant(i32, 16)), wy),
                arith.muli(arith.shrui(lane, arith.constant(i32, 3)), arith.constant(i32, 2)),
            )
            py1_i = arith.addi(py0_i, c1_i32)

            in_x = arith.cmpi(arith.CmpIPredicate.slt, px_i, arith.constant(i32, width))
            in0 = arith.andi(
                in_x, arith.cmpi(arith.CmpIPredicate.slt, py0_i, arith.constant(i32, height))
            )
            in1 = arith.andi(
                in_x, arith.cmpi(arith.CmpIPredicate.slt, py1_i, arith.constant(i32, height))
            )
            pix0_idx = arith.addi(
                arith.muli(
                    arith.addi(
                        arith.muli(arith.index_cast(idx_ty, img_id), c_h_idx),
                        arith.index_cast(idx_ty, py0_i),
                    ),
                    c_w_idx,
                ),
                arith.index_cast(idx_ty, px_i),
            )
            pix1_idx = arith.addi(pix0_idx, c_w_idx)
            px_f = arith.addf(arith.sitofp(f32, px_i), c05_f32)
            py0_f = arith.addf(arith.sitofp(f32, py0_i), c05_f32)
            py1_f = arith.addf(py0_f, c1_f32)
            py_fs = (py0_f, py1_f)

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
            pix_awz: list[ir.Value] = []
            pix_vd: list[ir.Value] = []
            n_va = 1 if has_alpha_grad else 0
            n_vn = 3 if has_normal_grad else 0
            n_dl = 2 if distloss else 0
            n_f_pix = n_va + n_vn + cdim + n_dl
            pix_res_tys = [i32, f32, *([f32] * n_f_pix)]
            for in_p, pix_p in ((in0, pix0_idx), (in1, pix1_idx)):
                if_in = scf.IfOp(in_p, pix_res_tys, has_else=True)
                with ir.InsertionPoint(if_in.then_block):
                    ml_p = memref_d.load(ll_ir, [pix_p])
                    tf_p = memref_d.load(ft_ir, [pix_p])
                    va_list = [memref_d.load(va_ir, [pix_p])] if has_alpha_grad else []
                    if has_normal_grad:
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
                    extra_dl = (
                        [memref_d.load(awz_ir, [pix_p]), memref_d.load(vdist_ir, [pix_p])]
                        if distloss
                        else []
                    )
                    scf.yield_([ml_p, tf_p, *va_list, *vn_p, *vr_p, *extra_dl])
                with ir.InsertionPoint(if_in.else_block):
                    scf.yield_([cm1_i32, c1_f32, *([c0_f32] * n_f_pix)])
                vals = list(if_in.results)
                ml_masked = (
                    arith.select(msk_ok, vals[0], cm1_i32) if msk_ok is not None else vals[0]
                )
                pix_lasts.append(ml_masked)
                pix_tfs.append(vals[1])
                ri_p = 2
                if has_alpha_grad:
                    pix_vas.append(vals[ri_p])
                    ri_p += 1
                if has_normal_grad:
                    pix_vns.append(vals[ri_p : ri_p + 3])
                    ri_p += 3
                pix_vrs.append(vals[ri_p : ri_p + cdim])
                ri_p += cdim
                if distloss:
                    pix_awz.append(vals[ri_p])
                    pix_vd.append(vals[ri_p + 1])

            my_pair_max = arith.select(
                arith.cmpi(arith.CmpIPredicate.sgt, pix_lasts[0], pix_lasts[1]),
                pix_lasts[0],
                pix_lasts[1],
            )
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

            tf_vabgs: list[ir.Value] = []
            if need_tf_vabg:
                for p in range(2):
                    if has_alpha_grad and has_bg:
                        tf_vabgs.append(arith.mulf(pix_tfs[p], arith.subf(pix_vas[p], bg_dots[p])))
                    elif has_alpha_grad:
                        tf_vabgs.append(arith.mulf(pix_tfs[p], pix_vas[p]))
                    else:
                        tf_vabgs.append(arith.negf(arith.mulf(pix_tfs[p], bg_dots[p])))

            if n_isects > 0:
                assert warp_max is not None and block_max_last is not None

                def _issue_rev_aos_chunk(buf_slot: ir.Value, b_step_v: ir.Value) -> None:
                    assert s_aos_ir is not None
                    buf_off = arith.muli(buf_slot, c32_i32)
                    p_step = arith.subi(b_step_v, lane)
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
                    p_gid = if_pvalid.results[0]
                    s_idx_off = arith.index_cast(idx_ty, arith.addi(buf_off, lane))
                    is_w0 = arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32)
                    if_w0 = scf.IfOp(is_w0)
                    with ir.InsertionPoint(if_w0.then_block):
                        memref_d.store(p_gid, s_idx_ir, [s_idx_off])
                        scf.yield_([])
                    if_pg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32))
                    with ir.InsertionPoint(if_pg.then_block):
                        s_base = arith.muli(s_idx_off, arith.constant(idx_ty, aos_stride))
                        g_base = arith.muli(
                            arith.extsi(i64, p_gid), arith.constant(i64, aos_stride)
                        )
                        _ptx_cp_async_16(
                            s_aos_ir,
                            arith.addi(s_base, arith.muli(warp_idx, arith.constant(idx_ty, 4))),
                            packed_ir,
                            arith.addi(
                                g_base, arith.muli(arith.extsi(i64, warp), arith.constant(i64, 4))
                            ),
                        )
                        if n_vecs > 4:
                            if_v4 = scf.IfOp(is_w0)
                            with ir.InsertionPoint(if_v4.then_block):
                                _ptx_cp_async_16(
                                    s_aos_ir,
                                    arith.addi(s_base, arith.constant(idx_ty, 16)),
                                    packed_ir,
                                    arith.addi(g_base, arith.constant(i64, 16)),
                                )
                                scf.yield_([])
                        scf.yield_([])
                    _ptx_cp_async_commit()

                def _compute_cof_chunk(buf_slot: ir.Value) -> None:
                    if_c = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c32_i32))
                    with ir.InsertionPoint(if_c.then_block):
                        if use_aos:
                            assert s_aos_ir is not None
                            slot_c = arith.index_cast(
                                idx_ty, arith.addi(arith.muli(buf_slot, c32_i32), tid_i32)
                            )
                            g_c = memref_d.load(s_idx_ir, [slot_c])
                            if_gc = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_c, c0_i32))
                            with ir.InsertionPoint(if_gc.then_block):
                                sb_c = arith.muli(slot_c, arith.constant(idx_ty, aos_stride))
                                m_vals = [
                                    memref_d.load(
                                        s_aos_ir,
                                        [
                                            sb_c
                                            if j == 0
                                            else arith.addi(sb_c, arith.constant(idx_ty, j))
                                        ],
                                    )
                                    for j in range(11)
                                ]
                                cofs = _mlir_compute_cofactors(*m_vals)
                                cb_c = arith.muli(slot_c, arith.constant(idx_ty, 9))
                                for j in range(9):
                                    memref_d.store(
                                        cofs[j],
                                        s_cof_ir,
                                        [
                                            cb_c
                                            if j == 0
                                            else arith.addi(cb_c, arith.constant(idx_ty, j))
                                        ],
                                    )
                                scf.yield_([])
                        else:
                            assert s_attr_ir is not None
                            g_c = memref_d.load(s_idx_ir, [tid])
                            if_gc = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_c, c0_i32))
                            with ir.InsertionPoint(if_gc.then_block):
                                m_vals = [
                                    memref_d.load(
                                        s_attr_ir,
                                        [
                                            tid
                                            if j == 0
                                            else arith.addi(
                                                arith.constant(idx_ty, j * chunk_sz), tid
                                            )
                                        ],
                                    )
                                    for j in range(11)
                                ]
                                cofs = _mlir_compute_cofactors(*m_vals)
                                cb_c = arith.muli(tid, arith.constant(idx_ty, 9))
                                for j in range(9):
                                    memref_d.store(
                                        cofs[j],
                                        s_cof_ir,
                                        [
                                            cb_c
                                            if j == 0
                                            else arith.addi(cb_c, arith.constant(idx_ty, j))
                                        ],
                                    )
                                scf.yield_([])
                        scf.yield_([])

                def _flush_2dgs_chunk(
                    cur_off_idx_v: ir.Value, cur_whit_base_v: ir.Value | None
                ) -> None:
                    idx_slot = arith.addi(cur_off_idx_v, lane_idx) if use_aos else lane_idx
                    g_flush = memref_d.load(s_idx_ir, [idx_slot])
                    if_gfl = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_flush, c0_i32))
                    with ir.InsertionPoint(if_gfl.then_block):
                        wh_lane = (
                            lane_idx
                            if cur_whit_base_v is None
                            else arith.addi(cur_whit_base_v, lane_idx)
                        )
                        hs = [
                            memref_d.load(
                                s_whit_ir,
                                [
                                    wh_lane
                                    if w == 0
                                    else arith.addi(arith.constant(idx_ty, w * chunk_sz), wh_lane)
                                ],
                            )
                            for w in range(4)
                        ]
                        any_h = arith.ori(arith.ori(hs[0], hs[1]), arith.ori(hs[2], hs[3]))
                        if_any_h = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, any_h, c0_i32))
                        with ir.InsertionPoint(if_any_h.then_block):
                            h_bools = [
                                arith.cmpi(arith.CmpIPredicate.ne, h_w, c0_i32) for h_w in hs
                            ]
                            lane_stride = arith.muli(lane_idx, arith.constant(idx_ty, grad_stride))

                            def _sum_4w(f_idx: int) -> ir.Value:
                                acc = c0_f32
                                f_base = (
                                    lane_stride
                                    if f_idx == 0
                                    else arith.addi(lane_stride, arith.constant(idx_ty, f_idx))
                                )
                                for w in range(4):
                                    s_off = (
                                        f_base
                                        if w == 0
                                        else arith.addi(
                                            arith.constant(idx_ty, w * chunk_sz * grad_stride),
                                            f_base,
                                        )
                                    )
                                    if_hw = scf.IfOp(h_bools[w], [f32], has_else=True)
                                    with ir.InsertionPoint(if_hw.then_block):
                                        scf.yield_(
                                            [arith.addf(acc, memref_d.load(s_grad_ir, [s_off]))]
                                        )
                                    with ir.InsertionPoint(if_hw.else_block):
                                        scf.yield_([acc])
                                    acc = if_hw.results[0]
                                return acc

                            def _emit_nz(
                                t_ref: ir.Value, stride: int, offset: int, val: ir.Value
                            ) -> None:
                                if_nz = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, val, c0_f32))
                                with ir.InsertionPoint(if_nz.then_block):
                                    base_i32 = (
                                        g_flush
                                        if stride == 1
                                        else arith.muli(g_flush, arith.constant(i32, stride))
                                    )
                                    out_i32 = (
                                        base_i32
                                        if offset == 0
                                        else arith.addi(base_i32, arith.constant(i32, offset))
                                    )
                                    _emit_atomic_add_elem(t_ref, out_i32, val, True)
                                    scf.yield_([])

                            def _flush_4w(
                                t_ref: ir.Value, stride: int, offset: int, f_idx: int
                            ) -> None:
                                _emit_nz(t_ref, stride, offset, _sum_4w(f_idx))

                            if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32))
                            with ir.InsertionPoint(if_w0.then_block):
                                mx_v = _sum_4w(0)
                                my_v = _sum_4w(1)
                                _emit_nz(g_m2d_ir, 2, 0, mx_v)
                                _emit_nz(g_m2d_ir, 2, 1, my_v)
                                _flush_4w(g_opa_ir, 1, 0, 2)
                                if absgrad:
                                    _flush_4w(g_den_ir, 2, 0, dx_off)
                                    _flush_4w(g_den_ir, 2, 1, dx_off + 1)
                                else:
                                    if use_aos:
                                        assert s_aos_ir is not None
                                        sb_o = arith.muli(
                                            idx_slot, arith.constant(idx_ty, aos_stride)
                                        )
                                        m20_o = memref_d.load(
                                            s_aos_ir, [arith.addi(sb_o, arith.constant(idx_ty, 6))]
                                        )
                                        m21_o = memref_d.load(
                                            s_aos_ir, [arith.addi(sb_o, arith.constant(idx_ty, 7))]
                                        )
                                        m22_o = memref_d.load(
                                            s_aos_ir, [arith.addi(sb_o, arith.constant(idx_ty, 8))]
                                        )
                                    else:
                                        assert s_attr_ir is not None
                                        m20_o = memref_d.load(
                                            s_attr_ir,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 6 * chunk_sz), lane_idx
                                                )
                                            ],
                                        )
                                        m21_o = memref_d.load(
                                            s_attr_ir,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 7 * chunk_sz), lane_idx
                                                )
                                            ],
                                        )
                                        m22_o = memref_d.load(
                                            s_attr_ir,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 8 * chunk_sz), lane_idx
                                                )
                                            ],
                                        )
                                    dx_v = math_d.fma(
                                        _sum_4w(5),
                                        m22_o,
                                        math_d.fma(
                                            _sum_4w(4),
                                            m21_o,
                                            math_d.fma(_sum_4w(3), m20_o, mx_v),
                                        ),
                                    )
                                    dy_v = math_d.fma(
                                        _sum_4w(8),
                                        m22_o,
                                        math_d.fma(
                                            _sum_4w(7),
                                            m21_o,
                                            math_d.fma(_sum_4w(6), m20_o, my_v),
                                        ),
                                    )
                                    _emit_nz(g_den_ir, 2, 0, dx_v)
                                    _emit_nz(g_den_ir, 2, 1, dy_v)
                                scf.yield_([])

                            if_w1 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c1_i32))
                            with ir.InsertionPoint(if_w1.then_block):
                                for m_i in range(5):
                                    _flush_4w(g_rt_ir, 9, m_i, 3 + m_i)
                                scf.yield_([])

                            if_w2 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 2))
                            )
                            with ir.InsertionPoint(if_w2.then_block):
                                for m_i in range(5, 9):
                                    _flush_4w(g_rt_ir, 9, m_i, 3 + m_i)
                                if has_normal_grad:
                                    for n_i in range(3):
                                        _flush_4w(g_nor_ir, 3, n_i, nor_off + n_i)
                                scf.yield_([])

                            if_w3 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 3))
                            )
                            with ir.InsertionPoint(if_w3.then_block):
                                for c in range(cdim):
                                    _flush_4w(g_col_ir, cdim, c, 12 + c)
                                scf.yield_([])
                            scf.yield_([])
                        scf.yield_([])

                # Carry: [base_step, (cur_buf if use_aos), T0, T1, *buf0, *buf1, *(bn), *(dl)]
                n_nor_st = 6 if has_normal_grad else 0
                n_dl_st = 6 if distloss else 0
                st_f_cnt = 2 + 2 * cdim + n_nor_st + n_dl_st

                def _emit_bwd_loop() -> None:
                    if use_aos:
                        iter_types = [i32, i32, *([f32] * st_f_cnt)]
                        init_vals = [
                            block_max_last,
                            c0_i32,
                            pix_tfs[0],
                            pix_tfs[1],
                            *([c0_f32] * (st_f_cnt - 2)),
                        ]
                    else:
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
                        cur_buf = w_after.arguments[1] if use_aos else c0_i32
                        w_floats = list(w_after.arguments[2 if use_aos else 1 :])
                        next_step = arith.subi(base_step, c32_i32)

                        # 1. Stage prefetch (2-barrier double-buffered cp.async+s_cof+s_whit or SoA)
                        if use_aos:
                            has_next = arith.cmpi(arith.CmpIPredicate.sge, next_step, c0_i32)
                            nxt_buf = arith.subi(c1_i32, cur_buf)
                            if_issue = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_issue.then_block):
                                _issue_rev_aos_chunk(nxt_buf, next_step)
                                nxt_wh_base = arith.index_cast(
                                    idx_ty,
                                    arith.muli(nxt_buf, arith.constant(i32, 4 * chunk_sz)),
                                )
                                memref_d.store(c0_i32, s_whit_ir, [arith.addi(nxt_wh_base, tid)])
                                scf.yield_([])
                            cur_off_idx = arith.index_cast(idx_ty, arith.muli(cur_buf, c32_i32))
                            cur_whit_base: ir.Value | None = arith.index_cast(
                                idx_ty, arith.muli(cur_buf, arith.constant(i32, 4 * chunk_sz))
                            )
                        else:
                            assert s_attr_ir is not None
                            memref_d.store(c0_i32, s_whit_ir, [tid])
                            has_next = c0_i1
                            nxt_buf = c0_i32
                            cur_off_idx = arith.constant(idx_ty, 0)
                            cur_whit_base = None
                            p_step = arith.subi(base_step, lane)
                            g_pos = arith.addi(start, p_step)
                            p_valid = arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sge, p_step, c0_i32),
                                arith.cmpi(
                                    arith.CmpIPredicate.sle, g_pos, arith.constant(i32, last_isect)
                                ),
                            )
                            if_pvalid = scf.IfOp(p_valid, [i32], has_else=True)
                            with ir.InsertionPoint(if_pvalid.then_block):
                                scf.yield_(
                                    [memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])]
                                )
                            with ir.InsertionPoint(if_pvalid.else_block):
                                scf.yield_([cm1_i32])
                            p_gid = if_pvalid.results[0]
                            p_gid_ok = arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32)
                            p_gid_idx = arith.index_cast(idx_ty, p_gid)

                            def _store_attr(row: int, val: ir.Value) -> None:
                                s_off = (
                                    lane_idx
                                    if row == 0
                                    else arith.addi(
                                        arith.constant(idx_ty, row * chunk_sz), lane_idx
                                    )
                                )
                                memref_d.store(val, s_attr_ir, [s_off])

                            if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32))
                            with ir.InsertionPoint(if_w0.then_block):
                                memref_d.store(p_gid, s_idx_ir, [lane_idx])
                                if_ld0 = scf.IfOp(p_gid_ok, [f32] * 5, has_else=True)
                                with ir.InsertionPoint(if_ld0.then_block):
                                    g9 = arith.muli(p_gid_idx, arith.constant(idx_ty, 9))
                                    scf.yield_(
                                        [
                                            memref_d.load(
                                                rt_ir,
                                                [
                                                    g9
                                                    if j == 0
                                                    else arith.addi(g9, arith.constant(idx_ty, j))
                                                ],
                                            )
                                            for j in range(5)
                                        ]
                                    )
                                with ir.InsertionPoint(if_ld0.else_block):
                                    scf.yield_([c0_f32] * 5)
                                for j in range(5):
                                    _store_attr(j, if_ld0.results[j])
                                scf.yield_([])

                            if_w1 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c1_i32))
                            with ir.InsertionPoint(if_w1.then_block):
                                if_ld1 = scf.IfOp(p_gid_ok, [f32] * 5, has_else=True)
                                with ir.InsertionPoint(if_ld1.then_block):
                                    g9 = arith.muli(p_gid_idx, arith.constant(idx_ty, 9))
                                    lds1 = [
                                        memref_d.load(
                                            rt_ir, [arith.addi(g9, arith.constant(idx_ty, j))]
                                        )
                                        for j in range(5, 9)
                                    ]
                                    lds1.append(memref_d.load(opa_ir, [p_gid_idx]))
                                    scf.yield_(lds1)
                                with ir.InsertionPoint(if_ld1.else_block):
                                    scf.yield_([c0_f32] * 5)
                                for j, m_i in enumerate(range(5, 9)):
                                    _store_attr(m_i, if_ld1.results[j])
                                _store_attr(11, if_ld1.results[4])
                                scf.yield_([])

                            if_w2 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 2))
                            )
                            with ir.InsertionPoint(if_w2.then_block):
                                if_ld2 = scf.IfOp(p_gid_ok, [f32] * 5, has_else=True)
                                with ir.InsertionPoint(if_ld2.then_block):
                                    g2 = arith.muli(p_gid_idx, arith.constant(idx_ty, 2))
                                    g3 = arith.muli(p_gid_idx, arith.constant(idx_ty, 3))
                                    scf.yield_(
                                        [
                                            memref_d.load(m2d_ir, [g2]),
                                            memref_d.load(
                                                m2d_ir, [arith.addi(g2, arith.constant(idx_ty, 1))]
                                            ),
                                            memref_d.load(nor_ir, [g3]),
                                            memref_d.load(
                                                nor_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                            ),
                                            memref_d.load(
                                                nor_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                            ),
                                        ]
                                    )
                                with ir.InsertionPoint(if_ld2.else_block):
                                    scf.yield_([c0_f32] * 5)
                                _store_attr(9, if_ld2.results[0])
                                _store_attr(10, if_ld2.results[1])
                                _store_attr(12, if_ld2.results[2])
                                _store_attr(13, if_ld2.results[3])
                                _store_attr(14, if_ld2.results[4])
                                scf.yield_([])

                            if_w3 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 3))
                            )
                            with ir.InsertionPoint(if_w3.then_block):
                                if_ld3 = scf.IfOp(p_gid_ok, [f32] * cdim, has_else=True)
                                with ir.InsertionPoint(if_ld3.then_block):
                                    gc_b = (
                                        p_gid_idx
                                        if cdim == 1
                                        else arith.muli(p_gid_idx, arith.constant(idx_ty, cdim))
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
                                            for c in range(cdim)
                                        ]
                                    )
                                with ir.InsertionPoint(if_ld3.else_block):
                                    scf.yield_([c0_f32] * cdim)
                                for c in range(cdim):
                                    _store_attr(15 + c, if_ld3.results[c])
                                scf.yield_([])

                            gpu_d.barrier()
                            _compute_cof_chunk(c0_i32)
                            gpu_d.barrier()

                        # 2. Inner reverse loop using SMEM cofactors + packed butterfly reduction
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
                                slot_k = arith.addi(cur_off_idx, k_idx) if use_aos else k_idx
                                k_st = list(k_loop.inner_iter_args)
                                g_k = memref_d.load(s_idx_ir, [slot_k])
                                if_gk = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.sge, g_k, c0_i32),
                                    in_tys,
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_gk.then_block):
                                    step_k = arith.subi(base_step, k_i32)
                                    pair_tys = [i1, *in_tys, *([f32] * n_fields)]
                                    if_pair = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.sle, step_k, my_pair_max),
                                        pair_tys,
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_pair.then_block):
                                        if use_aos:
                                            assert s_aos_ir is not None
                                            sb_k = arith.muli(
                                                slot_k, arith.constant(idx_ty, aos_stride)
                                            )

                                            def _ld_attr(row: int) -> ir.Value:
                                                off = (
                                                    sb_k
                                                    if row == 0
                                                    else arith.addi(
                                                        sb_k, arith.constant(idx_ty, row)
                                                    )
                                                )
                                                return memref_d.load(s_aos_ir, [off])
                                        else:
                                            assert s_attr_ir is not None

                                            def _ld_attr(row: int) -> ir.Value:
                                                off = (
                                                    k_idx
                                                    if row == 0
                                                    else arith.addi(
                                                        arith.constant(idx_ty, row * chunk_sz),
                                                        k_idx,
                                                    )
                                                )
                                                return memref_d.load(s_attr_ir, [off])

                                        off_s = 0
                                        t_pair = [k_st[off_s], k_st[off_s + 1]]
                                        off_s += 2
                                        b_pair = [
                                            k_st[off_s : off_s + cdim],
                                            k_st[off_s + cdim : off_s + 2 * cdim],
                                        ]
                                        off_s += 2 * cdim
                                        if has_normal_grad:
                                            bn_pair = [
                                                k_st[off_s : off_s + 3],
                                                k_st[off_s + 3 : off_s + 6],
                                            ]
                                            off_s += 6
                                        else:
                                            bn_pair = [[], []]
                                        if distloss:
                                            sw_pair = [k_st[off_s], k_st[off_s + 1]]
                                            swz_pair = [k_st[off_s + 2], k_st[off_s + 3]]
                                            bd_pair = [k_st[off_s + 4], k_st[off_s + 5]]
                                        else:
                                            sw_pair = [c0_f32, c0_f32]
                                            swz_pair = [c0_f32, c0_f32]
                                            bd_pair = [c0_f32, c0_f32]

                                        mx, my, op = _ld_attr(9), _ld_attr(10), _ld_attr(11)
                                        dx = arith.subf(mx, px_f)
                                        dx2 = arith.mulf(dx, dx)
                                        dy0 = arith.subf(my, py0_f)

                                        cb_k = arith.muli(slot_k, arith.constant(idx_ty, 9))
                                        c00 = memref_d.load(s_cof_ir, [cb_k])
                                        c01 = memref_d.load(
                                            s_cof_ir, [arith.addi(cb_k, arith.constant(idx_ty, 1))]
                                        )
                                        c02 = memref_d.load(
                                            s_cof_ir, [arith.addi(cb_k, arith.constant(idx_ty, 2))]
                                        )
                                        c10 = memref_d.load(
                                            s_cof_ir, [arith.addi(cb_k, arith.constant(idx_ty, 3))]
                                        )
                                        c11 = memref_d.load(
                                            s_cof_ir, [arith.addi(cb_k, arith.constant(idx_ty, 4))]
                                        )
                                        c12 = memref_d.load(
                                            s_cof_ir, [arith.addi(cb_k, arith.constant(idx_ty, 5))]
                                        )
                                        c20 = memref_d.load(
                                            s_cof_ir, [arith.addi(cb_k, arith.constant(idx_ty, 6))]
                                        )
                                        c21 = memref_d.load(
                                            s_cof_ir, [arith.addi(cb_k, arith.constant(idx_ty, 7))]
                                        )
                                        c22 = memref_d.load(
                                            s_cof_ir, [arith.addi(cb_k, arith.constant(idx_ty, 8))]
                                        )
                                        neg_dy0 = arith.negf(dy0)
                                        zx0 = math_d.fma(dx, c10, math_d.fma(neg_dy0, c20, c00))
                                        zy0 = math_d.fma(dx, c11, math_d.fma(neg_dy0, c21, c01))
                                        zz0 = math_d.fma(dx, c12, math_d.fma(neg_dy0, c22, c02))

                                        any_p = c0_i1
                                        grads = [c0_f32] * n_fields
                                        pix_state_tys = [
                                            i1,
                                            f32,
                                            *(
                                                [f32]
                                                * (
                                                    cdim
                                                    + (3 if has_normal_grad else 0)
                                                    + (3 if distloss else 0)
                                                    + n_fields
                                                )
                                            ),
                                        ]
                                        n_u3d_res = 11 + (2 if absgrad else 0)
                                        n_geom_res = 12 + (2 if absgrad else 0)

                                        for p in range(2):
                                            cur_t = t_pair[p]
                                            cur_b = b_pair[p]
                                            cur_bn = bn_pair[p]
                                            cur_sw, cur_swz, cur_bd = (
                                                sw_pair[p],
                                                swz_pair[p],
                                                bd_pair[p],
                                            )

                                            def _unchanged() -> list[ir.Value]:
                                                dl_v = [cur_sw, cur_swz, cur_bd] if distloss else []
                                                return [
                                                    any_p,
                                                    cur_t,
                                                    *cur_b,
                                                    *cur_bn,
                                                    *dl_v,
                                                    *grads,
                                                ]

                                            if_step = scf.IfOp(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.sle, step_k, pix_lasts[p]
                                                ),
                                                pix_state_tys,
                                                has_else=True,
                                            )
                                            with ir.InsertionPoint(if_step.then_block):
                                                py_fp = py_fs[p]
                                                if p == 0:
                                                    zx, zy, zz = zx0, zy0, zz0
                                                    dy = dy0
                                                else:
                                                    zx = arith.addf(zx0, c20)
                                                    zy = arith.addf(zy0, c21)
                                                    zz = arith.addf(zz0, c22)
                                                    dy = arith.subf(dy0, c1_f32)
                                                if_zz = scf.IfOp(
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.OGT,
                                                        _ptx_abs(zz),
                                                        c_zz_eps,
                                                    ),
                                                    pix_state_tys,
                                                    has_else=True,
                                                )
                                                with ir.InsertionPoint(if_zz.then_block):
                                                    inv_zz = _ptx_rcp_approx(zz)
                                                    u = arith.mulf(zx, inv_zz)
                                                    v = arith.mulf(zy, inv_zz)
                                                    gw_3d = math_d.fma(u, u, arith.mulf(v, v))
                                                    gw_2d = arith.mulf(
                                                        c_flt_inv2, math_d.fma(dy, dy, dx2)
                                                    )
                                                    use_3d = arith.cmpf(
                                                        arith.CmpFPredicate.OLE, gw_3d, gw_2d
                                                    )
                                                    sig = arith.mulf(
                                                        c05_f32, arith.select(use_3d, gw_3d, gw_2d)
                                                    )
                                                    if_sig = scf.IfOp(
                                                        arith.cmpf(
                                                            arith.CmpFPredicate.OGE, sig, c0_f32
                                                        ),
                                                        pix_state_tys,
                                                        has_else=True,
                                                    )
                                                    with ir.InsertionPoint(if_sig.then_block):
                                                        vis = _ptx_ex2_approx(
                                                            arith.mulf(c_neg_log2e, sig)
                                                        )
                                                        raw_a = arith.mulf(op, vis)
                                                        alpha = arith.select(
                                                            arith.cmpf(
                                                                arith.CmpFPredicate.OLT,
                                                                raw_a,
                                                                c_max_alpha,
                                                            ),
                                                            raw_a,
                                                            c_max_alpha,
                                                        )
                                                        if_alpha = scf.IfOp(
                                                            arith.cmpf(
                                                                arith.CmpFPredicate.OGE,
                                                                alpha,
                                                                c_alpha_thr,
                                                            ),
                                                            pix_state_tys,
                                                            has_else=True,
                                                        )
                                                        with ir.InsertionPoint(if_alpha.then_block):
                                                            cols = [
                                                                _ld_attr(15 + c)
                                                                for c in range(cdim)
                                                            ]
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
                                                            va_t = (
                                                                arith.mulf(tf_vabgs[p], ra)
                                                                if need_tf_vabg
                                                                else c0_f32
                                                            )

                                                            buf_new: list[ir.Value] = []
                                                            gcol_p: list[ir.Value] = []
                                                            for c in range(cdim):
                                                                cc = cols[c]
                                                                vc = pix_vrs[p][c]
                                                                gcol_p.append(arith.mulf(fac, vc))
                                                                va_t = math_d.fma(
                                                                    arith.subf(
                                                                        arith.mulf(cc, t_b),
                                                                        arith.mulf(cur_b[c], ra),
                                                                    ),
                                                                    vc,
                                                                    va_t,
                                                                )
                                                                buf_new.append(
                                                                    math_d.fma(cc, fac, cur_b[c])
                                                                )

                                                            if has_normal_grad:
                                                                nors = (
                                                                    _ld_attr(12),
                                                                    _ld_attr(13),
                                                                    _ld_attr(14),
                                                                )
                                                                gn_p = [
                                                                    arith.mulf(fac, pix_vns[p][j])
                                                                    for j in range(3)
                                                                ]
                                                                bn_new: list[ir.Value] = []
                                                                for j in range(3):
                                                                    va_t = math_d.fma(
                                                                        arith.subf(
                                                                            arith.mulf(
                                                                                nors[j], t_b
                                                                            ),
                                                                            arith.mulf(
                                                                                cur_bn[j], ra
                                                                            ),
                                                                        ),
                                                                        pix_vns[p][j],
                                                                        va_t,
                                                                    )
                                                                    bn_new.append(
                                                                        math_d.fma(
                                                                            nors[j], fac, cur_bn[j]
                                                                        )
                                                                    )
                                                            else:
                                                                gn_p = []
                                                                bn_new = []

                                                            if distloss:
                                                                z_g = cols[cdim - 1]
                                                                pref_w = arith.subf(c1_f32, t_b)
                                                                pref_wz = arith.subf(
                                                                    arith.subf(pix_awz[p], cur_swz),
                                                                    arith.mulf(fac, z_g),
                                                                )
                                                                dD_dw = arith.mulf(
                                                                    c2_f32,
                                                                    arith.subf(
                                                                        arith.addf(
                                                                            arith.subf(
                                                                                arith.mulf(
                                                                                    z_g, pref_w
                                                                                ),
                                                                                pref_wz,
                                                                            ),
                                                                            cur_swz,
                                                                        ),
                                                                        arith.mulf(z_g, cur_sw),
                                                                    ),
                                                                )
                                                                dD_dz = arith.mulf(
                                                                    c2_f32,
                                                                    arith.mulf(
                                                                        fac,
                                                                        arith.subf(pref_w, cur_sw),
                                                                    ),
                                                                )
                                                                va_t = math_d.fma(
                                                                    pix_vd[p],
                                                                    arith.subf(
                                                                        arith.mulf(t_b, dD_dw),
                                                                        arith.mulf(ra, cur_bd),
                                                                    ),
                                                                    va_t,
                                                                )
                                                                gcol_p[cdim - 1] = math_d.fma(
                                                                    pix_vd[p],
                                                                    dD_dz,
                                                                    gcol_p[cdim - 1],
                                                                )
                                                                dl_new = [
                                                                    arith.addf(cur_sw, fac),
                                                                    math_d.fma(fac, z_g, cur_swz),
                                                                    math_d.fma(fac, dD_dw, cur_bd),
                                                                ]
                                                            else:
                                                                dl_new = []

                                                            unclamped = arith.cmpf(
                                                                arith.CmpFPredicate.OLE,
                                                                raw_a,
                                                                c_max_alpha,
                                                            )
                                                            if_uncl = scf.IfOp(
                                                                unclamped,
                                                                [f32] * n_geom_res,
                                                                has_else=True,
                                                            )
                                                            with ir.InsertionPoint(
                                                                if_uncl.then_block
                                                            ):
                                                                gop_p = arith.mulf(vis, va_t)
                                                                v_sigma = arith.mulf(
                                                                    cm1_f32,
                                                                    arith.mulf(raw_a, va_t),
                                                                )
                                                                if_u3d = scf.IfOp(
                                                                    use_3d,
                                                                    [f32] * n_u3d_res,
                                                                    has_else=True,
                                                                )
                                                                with ir.InsertionPoint(
                                                                    if_u3d.then_block
                                                                ):
                                                                    m00 = _ld_attr(0)
                                                                    m01 = _ld_attr(1)
                                                                    m02 = _ld_attr(2)
                                                                    m10 = _ld_attr(3)
                                                                    m11 = _ld_attr(4)
                                                                    m12 = _ld_attr(5)
                                                                    m20 = _ld_attr(6)
                                                                    m21 = _ld_attr(7)
                                                                    m22 = _ld_attr(8)
                                                                    hu0 = math_d.fma(
                                                                        px_f, m20, arith.negf(m00)
                                                                    )
                                                                    hu1 = math_d.fma(
                                                                        px_f, m21, arith.negf(m01)
                                                                    )
                                                                    hu2 = math_d.fma(
                                                                        px_f, m22, arith.negf(m02)
                                                                    )
                                                                    hv0 = math_d.fma(
                                                                        py_fp, m20, arith.negf(m10)
                                                                    )
                                                                    hv1 = math_d.fma(
                                                                        py_fp, m21, arith.negf(m11)
                                                                    )
                                                                    hv2 = math_d.fma(
                                                                        py_fp, m22, arith.negf(m12)
                                                                    )
                                                                    v_u = arith.mulf(v_sigma, u)
                                                                    v_v = arith.mulf(v_sigma, v)
                                                                    v_zx = arith.mulf(v_u, inv_zz)
                                                                    v_zy = arith.mulf(v_v, inv_zz)
                                                                    v_zz = arith.mulf(
                                                                        arith.negf(
                                                                            math_d.fma(
                                                                                v_u,
                                                                                u,
                                                                                arith.mulf(v_v, v),
                                                                            )
                                                                        ),
                                                                        inv_zz,
                                                                    )
                                                                    v_hu0 = math_d.fma(
                                                                        hv1,
                                                                        v_zz,
                                                                        arith.negf(
                                                                            arith.mulf(hv2, v_zy)
                                                                        ),
                                                                    )
                                                                    v_hu1 = math_d.fma(
                                                                        hv2,
                                                                        v_zx,
                                                                        arith.negf(
                                                                            arith.mulf(hv0, v_zz)
                                                                        ),
                                                                    )
                                                                    v_hu2 = math_d.fma(
                                                                        hv0,
                                                                        v_zy,
                                                                        arith.negf(
                                                                            arith.mulf(hv1, v_zx)
                                                                        ),
                                                                    )
                                                                    v_hv0 = math_d.fma(
                                                                        v_zy,
                                                                        hu2,
                                                                        arith.negf(
                                                                            arith.mulf(v_zz, hu1)
                                                                        ),
                                                                    )
                                                                    v_hv1 = math_d.fma(
                                                                        v_zz,
                                                                        hu0,
                                                                        arith.negf(
                                                                            arith.mulf(v_zx, hu2)
                                                                        ),
                                                                    )
                                                                    v_hv2 = math_d.fma(
                                                                        v_zx,
                                                                        hu1,
                                                                        arith.negf(
                                                                            arith.mulf(v_zy, hu0)
                                                                        ),
                                                                    )
                                                                    grt0 = arith.negf(v_hu0)
                                                                    grt1 = arith.negf(v_hu1)
                                                                    grt2 = arith.negf(v_hu2)
                                                                    grt3 = arith.negf(v_hv0)
                                                                    grt4 = arith.negf(v_hv1)
                                                                    grt5 = arith.negf(v_hv2)
                                                                    grt6 = math_d.fma(
                                                                        px_f,
                                                                        v_hu0,
                                                                        arith.mulf(py_fp, v_hv0),
                                                                    )
                                                                    grt7 = math_d.fma(
                                                                        px_f,
                                                                        v_hu1,
                                                                        arith.mulf(py_fp, v_hv1),
                                                                    )
                                                                    grt8 = math_d.fma(
                                                                        px_f,
                                                                        v_hu2,
                                                                        arith.mulf(py_fp, v_hv2),
                                                                    )
                                                                    if absgrad:
                                                                        v_px = math_d.fma(
                                                                            v_hu2,
                                                                            m22,
                                                                            math_d.fma(
                                                                                v_hu0,
                                                                                m20,
                                                                                arith.mulf(
                                                                                    v_hu1, m21
                                                                                ),
                                                                            ),
                                                                        )
                                                                        v_py = math_d.fma(
                                                                            v_hv2,
                                                                            m22,
                                                                            math_d.fma(
                                                                                v_hv0,
                                                                                m20,
                                                                                arith.mulf(
                                                                                    v_hv1, m21
                                                                                ),
                                                                            ),
                                                                        )
                                                                        d_3d = [
                                                                            _ptx_abs(
                                                                                arith.negf(v_px)
                                                                            ),
                                                                            _ptx_abs(
                                                                                arith.negf(v_py)
                                                                            ),
                                                                        ]
                                                                    else:
                                                                        d_3d = []
                                                                    scf.yield_(
                                                                        [
                                                                            c0_f32,
                                                                            c0_f32,
                                                                            grt0,
                                                                            grt1,
                                                                            grt2,
                                                                            grt3,
                                                                            grt4,
                                                                            grt5,
                                                                            grt6,
                                                                            grt7,
                                                                            grt8,
                                                                            *d_3d,
                                                                        ]
                                                                    )
                                                                with ir.InsertionPoint(
                                                                    if_u3d.else_block
                                                                ):
                                                                    vs_flt = arith.mulf(
                                                                        v_sigma, c_flt_inv2
                                                                    )
                                                                    pmx = arith.mulf(vs_flt, dx)
                                                                    pmy = arith.mulf(vs_flt, dy)
                                                                    d_2d = (
                                                                        [
                                                                            _ptx_abs(pmx),
                                                                            _ptx_abs(pmy),
                                                                        ]
                                                                        if absgrad
                                                                        else []
                                                                    )
                                                                    scf.yield_(
                                                                        [
                                                                            pmx,
                                                                            pmy,
                                                                            *([c0_f32] * 9),
                                                                            *d_2d,
                                                                        ]
                                                                    )
                                                                u3r = list(if_u3d.results)
                                                                scf.yield_(
                                                                    [
                                                                        u3r[0],
                                                                        u3r[1],
                                                                        gop_p,
                                                                        *u3r[2:],
                                                                    ]
                                                                )
                                                            with ir.InsertionPoint(
                                                                if_uncl.else_block
                                                            ):
                                                                scf.yield_([c0_f32] * n_geom_res)

                                                            gr_v = list(if_uncl.results)
                                                            contrib = [
                                                                *gr_v[:12],
                                                                *gcol_p,
                                                                *(gr_v[12:] if absgrad else []),
                                                                *gn_p,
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
                                                                    *dl_new,
                                                                    *new_grads,
                                                                ]
                                                            )
                                                        with ir.InsertionPoint(if_alpha.else_block):
                                                            scf.yield_(_unchanged())
                                                        scf.yield_(list(if_alpha.results))
                                                    with ir.InsertionPoint(if_sig.else_block):
                                                        scf.yield_(_unchanged())
                                                    scf.yield_(list(if_sig.results))
                                                with ir.InsertionPoint(if_zz.else_block):
                                                    scf.yield_(_unchanged())
                                                scf.yield_(list(if_zz.results))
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
                                            if has_normal_grad:
                                                bn_pair[p] = pr[ri : ri + 3]
                                                ri += 3
                                            if distloss:
                                                sw_pair[p] = pr[ri]
                                                swz_pair[p] = pr[ri + 1]
                                                bd_pair[p] = pr[ri + 2]
                                                ri += 3
                                            grads = pr[ri:]

                                        bn_out = (
                                            [*bn_pair[0], *bn_pair[1]] if has_normal_grad else []
                                        )
                                        dl_out = (
                                            [
                                                sw_pair[0],
                                                sw_pair[1],
                                                swz_pair[0],
                                                swz_pair[1],
                                                bd_pair[0],
                                                bd_pair[1],
                                            ]
                                            if distloss
                                            else []
                                        )
                                        scf.yield_(
                                            [
                                                any_p,
                                                t_pair[0],
                                                t_pair[1],
                                                *b_pair[0],
                                                *b_pair[1],
                                                *bn_out,
                                                *dl_out,
                                                *grads,
                                            ]
                                        )
                                    with ir.InsertionPoint(if_pair.else_block):
                                        scf.yield_([c0_i1, *k_st, *([c0_f32] * n_fields)])

                                    p_out = list(if_pair.results)
                                    any_p_w = p_out[0]
                                    k_st_out = p_out[1 : 1 + st_f_cnt]
                                    grads_out = p_out[1 + st_f_cnt :]
                                    _mlir_warp_reduce_store_packed(
                                        any_p_w,
                                        grads_out,
                                        s_grad_ir,
                                        s_whit_ir,
                                        warp_idx,
                                        lane,
                                        k_idx,
                                        is_l0,
                                        chunk_sz,
                                        c1_i32,
                                        grad_stride,
                                        whit_base=cur_whit_base,
                                    )
                                    scf.yield_(k_st_out)
                                with ir.InsertionPoint(if_gk.else_block):
                                    scf.yield_(k_st)
                                scf.yield_(list(if_gk.results))
                            scf.yield_(list(k_loop.results))
                        with ir.InsertionPoint(if_active_w.else_block):
                            scf.yield_(w_floats)

                        # 3. 2-barrier flush + next-chunk cofactor computation
                        if use_aos:
                            if_wait = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_wait.then_block):
                                _ptx_cp_async_wait_all()
                                scf.yield_([])
                        gpu_d.barrier()
                        _flush_2dgs_chunk(cur_off_idx, cur_whit_base)
                        kr = list(if_active_w.results)
                        if use_aos:
                            if_cof = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_cof.then_block):
                                _compute_cof_chunk(nxt_buf)
                                gpu_d.barrier()
                                scf.yield_([])
                            scf.yield_([next_step, nxt_buf, *kr])
                        else:
                            gpu_d.barrier()
                            scf.yield_([next_step, *kr])

                if use_aos:
                    if_has_work = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.sge, block_max_last, c0_i32)
                    )
                    with ir.InsertionPoint(if_has_work.then_block):
                        memref_d.store(c0_i32, s_whit_ir, [tid])
                        _issue_rev_aos_chunk(c0_i32, block_max_last)
                        _ptx_cp_async_wait_all()
                        gpu_d.barrier()
                        _compute_cof_chunk(c0_i32)
                        gpu_d.barrier()
                        _emit_bwd_loop()
                        scf.yield_([])
                else:
                    _emit_bwd_loop()

        _run_bwd_2dgs(*ro_refs, *out_refs, *scratch_refs, tile_global_arg)

    if use_aos:
        scratch_list = [
            plgpu.SMEM((2 * chunk_sz * aos_stride,), jnp.float32),
            plgpu.SMEM((2 * chunk_sz * 9,), jnp.float32),
            plgpu.SMEM((2 * chunk_sz,), jnp.int32),
            plgpu.SMEM((4 * chunk_sz * grad_stride,), jnp.float32),
            plgpu.SMEM((2 * 4 * chunk_sz,), jnp.int32),
            plgpu.SMEM((4,), jnp.int32),
        ]
    else:
        scratch_list = [
            plgpu.SMEM((chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
            plgpu.SMEM((chunk_sz * 9,), jnp.float32),
            plgpu.SMEM((4 * chunk_sz * grad_stride,), jnp.float32),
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
        compiler_params=_NO_REDUCE,
    )(
        m2d_1d,
        rt_1d,
        col_1d,
        opa_1d,
        nor_1d,
        off_1d,
        fid_1d,
        bg_1d,
        msk_1d,
        ft_1d,
        awz_1d,
        ll_1d,
        v_rgb_1d,
        v_alpha_1d,
        v_rnor_1d,
        v_dist_1d,
        packed_1d,
        *zero_bufs,
    )
    gm, grt, gcol, gop, gnor, gden = res[:6]
    gbg = res[6] if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    return gm, grt, gcol, gop, gnor, gden, gbg


def _forward_2dgs_pallas_fused(
    m2d_1d: Array,
    rt_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    nor_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    pc_1d: Array,
    packed_1d: Array,
    *,
    n_imgs: int,
    width: int,
    height: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    distloss: bool,
    has_pair_count: bool,
    save_bwd_state: bool,
    use_aos: bool,
    aos_stride: int,
    precomputed_cofactors: bool = False,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Fused 256-thread (1 pix/thread, 8x4 warp tile) 2DGS forward with cofactors & 64-GS cp.async."""
    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    chunk_sz = _FWD_CHUNK_2DGS if use_aos else _FWD_FUSED_SOA_CHUNK_2DGS
    n_attr = 15 + cdim
    n_vecs = aos_stride // 4
    n_ro = 11
    n_out = 8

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
        def _run_fwd_2dgs(ctx, *ir_args):
            del ctx
            (
                m2d_ir,
                rt_ir,
                col_ir,
                opa_ir,
                nor_ir,
                off_ir,
                fid_ir,
                bg_ir,
                msk_ir,
                pc_ir,
                packed_ir,
            ) = ir_args[:n_ro]
            (
                out_rgb_ir,
                out_alpha_ir,
                out_nor_ir,
                out_dist_ir,
                out_med_ir,
                out_ft_ir,
                out_awz_ir,
                out_ll_ir,
            ) = ir_args[n_ro : n_ro + n_out]
            smem_ir = ir_args[n_ro + n_out : -1]
            if n_isects > 0:
                if use_aos:
                    s_aos_ir, s_idx_ir = smem_ir
                    s_attr_ir = None
                else:
                    s_idx_ir, s_attr_ir = smem_ir
                    s_aos_ir = None
            else:
                s_aos_ir = None
                s_idx_ir = None
                s_attr_ir = None
            tile_global = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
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
            c2_f32 = arith.constant(f32, 2.0)
            c_neg_log2e = arith.constant(f32, float(_NEG_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_trans_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))
            c_flt_inv2 = arith.constant(f32, float(FILTER_INV_SQUARE_2DGS))
            c_zz_eps = arith.constant(f32, 1e-12)

            img_id = arith.divui(tile_global, arith.constant(i32, num_tiles_per_img))
            tile_local = arith.remui(tile_global, arith.constant(i32, num_tiles_per_img))
            ty = arith.divui(tile_local, arith.constant(i32, tw))
            tx = arith.remui(tile_local, arith.constant(i32, tw))

            # 8 warps of spatially coherent 8x4 pixel blocks across the 16x16 tile
            px_i = arith.addi(
                arith.addi(
                    arith.muli(tx, arith.constant(i32, 16)),
                    arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8)),
                ),
                arith.andi(lane, arith.constant(i32, 7)),
            )
            py_i = arith.addi(
                arith.addi(
                    arith.muli(ty, arith.constant(i32, 16)),
                    arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 4)),
                ),
                arith.shrui(lane, arith.constant(i32, 3)),
            )
            in_p = arith.andi(
                arith.cmpi(arith.CmpIPredicate.slt, px_i, arith.constant(i32, width)),
                arith.cmpi(arith.CmpIPredicate.slt, py_i, arith.constant(i32, height)),
            )
            pix_idx = arith.addi(
                arith.muli(
                    arith.addi(
                        arith.muli(arith.index_cast(idx_ty, img_id), c_h_idx),
                        arith.index_cast(idx_ty, py_i),
                    ),
                    c_w_idx,
                ),
                arith.index_cast(idx_ty, px_i),
            )
            px_f = arith.addf(arith.sitofp(f32, px_i), c05_f32)
            py_f = arith.addf(arith.sitofp(f32, py_i), c05_f32)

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

            # Per-pixel state: [T, last, alive, med, *(dist, awz if distloss), n0, n1, n2, *acc]
            n_dl_st = 2 if distloss else 0
            pix_state_tys = [f32, i32, i1, f32, *([f32] * (n_dl_st + 3 + cdim))]
            n_zeros = n_dl_st + 3 + cdim
            init_p = [c1_f32, cm1_i32, in_p, c0_f32, *([c0_f32] * n_zeros)]

            if n_isects > 0:
                has_work = arith.cmpi(arith.CmpIPredicate.slt, start, end)
                if_work = scf.IfOp(has_work, pix_state_tys, has_else=True)
                with ir.InsertionPoint(if_work.then_block):

                    def _issue_fwd_aos_chunk(buf_slot: ir.Value, base_idx_v: ir.Value) -> None:
                        assert s_aos_ir is not None and s_idx_ir is not None
                        buf_off = arith.muli(buf_slot, c_chunk_i32)
                        # All 8 warps cooperate across 64 Gaussians: 2 halves x 4 sub-warps.
                        half = arith.shrui(warp, arith.constant(i32, 2))
                        sub_w = arith.andi(warp, arith.constant(i32, 3))
                        sub_w_idx = arith.index_cast(idx_ty, sub_w)
                        slot_local = arith.addi(arith.muli(half, arith.constant(i32, 32)), lane)
                        g_pos = arith.addi(base_idx_v, slot_local)
                        p_valid = arith.cmpi(arith.CmpIPredicate.slt, g_pos, end)
                        if_pv = scf.IfOp(p_valid, [i32], has_else=True)
                        with ir.InsertionPoint(if_pv.then_block):
                            scf.yield_([memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])])
                        with ir.InsertionPoint(if_pv.else_block):
                            scf.yield_([cm1_i32])
                        p_gid = if_pv.results[0]
                        s_idx_off = arith.index_cast(idx_ty, arith.addi(buf_off, slot_local))
                        is_sw0 = arith.cmpi(arith.CmpIPredicate.eq, sub_w, c0_i32)
                        if_sw0 = scf.IfOp(is_sw0)
                        with ir.InsertionPoint(if_sw0.then_block):
                            memref_d.store(p_gid, s_idx_ir, [s_idx_off])
                            scf.yield_([])
                        if_pg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32))
                        with ir.InsertionPoint(if_pg.then_block):
                            s_base = arith.muli(s_idx_off, arith.constant(idx_ty, aos_stride))
                            g_base = arith.muli(
                                arith.extsi(i64, p_gid), arith.constant(i64, aos_stride)
                            )
                            _ptx_cp_async_16(
                                s_aos_ir,
                                arith.addi(
                                    s_base, arith.muli(sub_w_idx, arith.constant(idx_ty, 4))
                                ),
                                packed_ir,
                                arith.addi(
                                    g_base,
                                    arith.muli(arith.extsi(i64, sub_w), arith.constant(i64, 4)),
                                ),
                            )
                            if n_vecs > 4:
                                if_v4 = scf.IfOp(is_sw0)
                                with ir.InsertionPoint(if_v4.then_block):
                                    _ptx_cp_async_16(
                                        s_aos_ir,
                                        arith.addi(s_base, arith.constant(idx_ty, 16)),
                                        packed_ir,
                                        arith.addi(g_base, arith.constant(i64, 16)),
                                    )
                                    scf.yield_([])
                            scf.yield_([])
                        _ptx_cp_async_commit()

                    def _convert_aos_cofactors(buf_slot: ir.Value) -> None:
                        assert s_aos_ir is not None and s_idx_ir is not None
                        if_c = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_chunk_i32))
                        with ir.InsertionPoint(if_c.then_block):
                            slot_c = arith.index_cast(
                                idx_ty, arith.addi(arith.muli(buf_slot, c_chunk_i32), tid_i32)
                            )
                            g_c = memref_d.load(s_idx_ir, [slot_c])
                            if_gc = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_c, c0_i32))
                            with ir.InsertionPoint(if_gc.then_block):
                                sb_c = arith.muli(slot_c, arith.constant(idx_ty, aos_stride))
                                m_vals = [
                                    memref_d.load(
                                        s_aos_ir,
                                        [
                                            sb_c
                                            if j == 0
                                            else arith.addi(sb_c, arith.constant(idx_ty, j))
                                        ],
                                    )
                                    for j in range(11)
                                ]
                                cofs = _mlir_compute_cofactors(*m_vals)
                                for j in range(9):
                                    memref_d.store(
                                        cofs[j],
                                        s_aos_ir,
                                        [
                                            sb_c
                                            if j == 0
                                            else arith.addi(sb_c, arith.constant(idx_ty, j))
                                        ],
                                    )
                                scf.yield_([])
                            scf.yield_([])

                    def _load_fwd_soa_chunk(base_idx_v: ir.Value) -> None:
                        assert s_idx_ir is not None and s_attr_ir is not None
                        k_off = arith.andi(tid_i32, arith.constant(i32, chunk_sz - 1))
                        k_off_idx = arith.index_cast(idx_ty, k_off)
                        grp = arith.shrui(tid_i32, arith.constant(i32, 6))
                        g_pos = arith.addi(base_idx_v, k_off)
                        p_valid = arith.cmpi(arith.CmpIPredicate.slt, g_pos, end)
                        if_pv = scf.IfOp(p_valid, [i32], has_else=True)
                        with ir.InsertionPoint(if_pv.then_block):
                            scf.yield_([memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])])
                        with ir.InsertionPoint(if_pv.else_block):
                            scf.yield_([cm1_i32])
                        p_gid = if_pv.results[0]
                        p_gid_ok = arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32)
                        p_gid_idx = arith.index_cast(idx_ty, p_gid)

                        def _st_attr(row: int, val: ir.Value) -> None:
                            s_off = (
                                k_off_idx
                                if row == 0
                                else arith.addi(arith.constant(idx_ty, row * chunk_sz), k_off_idx)
                            )
                            memref_d.store(val, s_attr_ir, [s_off])

                        if_g0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, grp, c0_i32))
                        with ir.InsertionPoint(if_g0.then_block):
                            memref_d.store(p_gid, s_idx_ir, [k_off_idx])
                            if_ld0 = scf.IfOp(p_gid_ok, [f32] * 5, has_else=True)
                            with ir.InsertionPoint(if_ld0.then_block):
                                g9 = arith.muli(p_gid_idx, arith.constant(idx_ty, 9))
                                scf.yield_(
                                    [
                                        memref_d.load(
                                            rt_ir,
                                            [
                                                g9
                                                if j == 0
                                                else arith.addi(g9, arith.constant(idx_ty, j))
                                            ],
                                        )
                                        for j in range(5)
                                    ]
                                )
                            with ir.InsertionPoint(if_ld0.else_block):
                                scf.yield_([c0_f32] * 5)
                            for j in range(5):
                                _st_attr(j, if_ld0.results[j])
                            scf.yield_([])

                        if_g1 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, grp, c1_i32))
                        with ir.InsertionPoint(if_g1.then_block):
                            if_ld1 = scf.IfOp(p_gid_ok, [f32] * 5, has_else=True)
                            with ir.InsertionPoint(if_ld1.then_block):
                                g9 = arith.muli(p_gid_idx, arith.constant(idx_ty, 9))
                                lds1 = [
                                    memref_d.load(
                                        rt_ir, [arith.addi(g9, arith.constant(idx_ty, j))]
                                    )
                                    for j in range(5, 9)
                                ]
                                lds1.append(memref_d.load(opa_ir, [p_gid_idx]))
                                scf.yield_(lds1)
                            with ir.InsertionPoint(if_ld1.else_block):
                                scf.yield_([c0_f32] * 5)
                            for j, m_i in enumerate(range(5, 9)):
                                _st_attr(m_i, if_ld1.results[j])
                            _st_attr(11, if_ld1.results[4])
                            scf.yield_([])

                        if_g2 = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.eq, grp, arith.constant(i32, 2))
                        )
                        with ir.InsertionPoint(if_g2.then_block):
                            if_ld2 = scf.IfOp(p_gid_ok, [f32] * 5, has_else=True)
                            with ir.InsertionPoint(if_ld2.then_block):
                                g2 = arith.muli(p_gid_idx, arith.constant(idx_ty, 2))
                                g3 = arith.muli(p_gid_idx, arith.constant(idx_ty, 3))
                                scf.yield_(
                                    [
                                        memref_d.load(m2d_ir, [g2]),
                                        memref_d.load(
                                            m2d_ir, [arith.addi(g2, arith.constant(idx_ty, 1))]
                                        ),
                                        memref_d.load(nor_ir, [g3]),
                                        memref_d.load(
                                            nor_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                        ),
                                        memref_d.load(
                                            nor_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                        ),
                                    ]
                                )
                            with ir.InsertionPoint(if_ld2.else_block):
                                scf.yield_([c0_f32] * 5)
                            _st_attr(9, if_ld2.results[0])
                            _st_attr(10, if_ld2.results[1])
                            _st_attr(12, if_ld2.results[2])
                            _st_attr(13, if_ld2.results[3])
                            _st_attr(14, if_ld2.results[4])
                            scf.yield_([])

                        if_g3 = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.eq, grp, arith.constant(i32, 3))
                        )
                        with ir.InsertionPoint(if_g3.then_block):
                            if_ld3 = scf.IfOp(p_gid_ok, [f32] * cdim, has_else=True)
                            with ir.InsertionPoint(if_ld3.then_block):
                                gc_b = (
                                    p_gid_idx
                                    if cdim == 1
                                    else arith.muli(p_gid_idx, arith.constant(idx_ty, cdim))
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
                                        for c in range(cdim)
                                    ]
                                )
                            with ir.InsertionPoint(if_ld3.else_block):
                                scf.yield_([c0_f32] * cdim)
                            for c in range(cdim):
                                _st_attr(15 + c, if_ld3.results[c])
                            scf.yield_([])
                        gpu_d.barrier()
                        if_cs = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_chunk_i32))
                        with ir.InsertionPoint(if_cs.then_block):
                            g_cs = memref_d.load(s_idx_ir, [tid])
                            if_gcs = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_cs, c0_i32))
                            with ir.InsertionPoint(if_gcs.then_block):
                                m_vals = [
                                    memref_d.load(
                                        s_attr_ir,
                                        [
                                            tid
                                            if j == 0
                                            else arith.addi(
                                                arith.constant(idx_ty, j * chunk_sz), tid
                                            )
                                        ],
                                    )
                                    for j in range(11)
                                ]
                                cofs = _mlir_compute_cofactors(*m_vals)
                                for j in range(9):
                                    memref_d.store(
                                        cofs[j],
                                        s_attr_ir,
                                        [
                                            tid
                                            if j == 0
                                            else arith.addi(
                                                arith.constant(idx_ty, j * chunk_sz), tid
                                            )
                                        ],
                                    )
                                scf.yield_([])
                            scf.yield_([])
                        gpu_d.barrier()

                    init_active = _ptx_bar_red_or_cta(in_p)
                    if use_aos:
                        _issue_fwd_aos_chunk(c0_i32, start)
                        _ptx_cp_async_wait_all()
                        gpu_d.barrier()
                        if not precomputed_cofactors:
                            _convert_aos_cofactors(c0_i32)
                            gpu_d.barrier()
                        w_types = [i32, i32, i1, *pix_state_tys]
                        w_init = [start, c0_i32, init_active, *init_p]
                    else:
                        w_types = [i32, i1, *pix_state_tys]
                        w_init = [start, init_active, *init_p]

                    w_loop = scf.WhileOp(w_types, w_init)
                    w_before = w_loop.before.blocks.append(*w_types)
                    with ir.InsertionPoint(w_before):
                        w_cond = arith.andi(
                            arith.cmpi(arith.CmpIPredicate.slt, w_before.arguments[0], end),
                            w_before.arguments[2 if use_aos else 1],
                        )
                        scf.condition(w_cond, list(w_before.arguments))

                    w_after = w_loop.after.blocks.append(*w_types)
                    with ir.InsertionPoint(w_after):
                        b_start = w_after.arguments[0]
                        cur_buf = w_after.arguments[1] if use_aos else c0_i32
                        w_pix_init = list(w_after.arguments[3 if use_aos else 2 :])
                        next_start = arith.addi(b_start, c_chunk_i32)

                        if use_aos:
                            has_next = arith.cmpi(arith.CmpIPredicate.slt, next_start, end)
                            nxt_buf = arith.subi(c1_i32, cur_buf)
                            if_issue = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_issue.then_block):
                                _issue_fwd_aos_chunk(nxt_buf, next_start)
                                scf.yield_([])
                            cur_off_idx = arith.index_cast(idx_ty, arith.muli(cur_buf, c_chunk_i32))
                        else:
                            _load_fwd_soa_chunk(b_start)
                            has_next = c0_i1
                            nxt_buf = c0_i32
                            cur_off_idx = arith.constant(idx_ty, 0)

                        rem = arith.subi(end, b_start)
                        batch_len = arith.select(
                            arith.cmpi(arith.CmpIPredicate.slt, rem, c_chunk_i32), rem, c_chunk_i32
                        )
                        batch_off = arith.subi(b_start, start)
                        k_types = [i32, *pix_state_tys]
                        k_loop = scf.WhileOp(k_types, [c0_i32, *w_pix_init])
                        k_before = k_loop.before.blocks.append(*k_types)
                        with ir.InsertionPoint(k_before):
                            k_cur = k_before.arguments[0]
                            any_w = _ptx_vote_any(k_before.arguments[3])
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
                            slot_k = arith.addi(cur_off_idx, k_idx) if use_aos else k_idx
                            pst = list(k_after.arguments[1:])
                            cur_T, cur_last, cur_alive, cur_med = pst[:4]
                            cur_dl = pst[4 : 4 + n_dl_st]
                            cur_n = pst[4 + n_dl_st : 4 + n_dl_st + 3]
                            cur_acc = pst[4 + n_dl_st + 3 :]

                            assert s_idx_ir is not None
                            g_k = memref_d.load(s_idx_ir, [slot_k])
                            if_gk = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.sge, g_k, c0_i32),
                                pix_state_tys,
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_gk.then_block):
                                if_al = scf.IfOp(cur_alive, pix_state_tys, has_else=True)
                                with ir.InsertionPoint(if_al.then_block):
                                    if use_aos:
                                        assert s_aos_ir is not None
                                        sb_k = arith.muli(
                                            slot_k, arith.constant(idx_ty, aos_stride)
                                        )

                                        def _ld_attr(row: int) -> ir.Value:
                                            off = (
                                                sb_k
                                                if row == 0
                                                else arith.addi(sb_k, arith.constant(idx_ty, row))
                                            )
                                            return memref_d.load(s_aos_ir, [off])
                                    else:
                                        assert s_attr_ir is not None

                                        def _ld_attr(row: int) -> ir.Value:
                                            off = (
                                                k_idx
                                                if row == 0
                                                else arith.addi(
                                                    arith.constant(idx_ty, row * chunk_sz), k_idx
                                                )
                                            )
                                            return memref_d.load(s_attr_ir, [off])

                                    c00, c01, c02 = _ld_attr(0), _ld_attr(1), _ld_attr(2)
                                    c10, c11, c12 = _ld_attr(3), _ld_attr(4), _ld_attr(5)
                                    c20, c21, c22 = _ld_attr(6), _ld_attr(7), _ld_attr(8)
                                    mx, my, op_attr = _ld_attr(9), _ld_attr(10), _ld_attr(11)

                                    dx = arith.subf(mx, px_f)
                                    dy = arith.subf(my, py_f)
                                    neg_dy = arith.negf(dy)
                                    zx = math_d.fma(dx, c10, math_d.fma(neg_dy, c20, c00))
                                    zy = math_d.fma(dx, c11, math_d.fma(neg_dy, c21, c01))
                                    zz = math_d.fma(dx, c12, math_d.fma(neg_dy, c22, c02))
                                    if_zz = scf.IfOp(
                                        arith.cmpf(arith.CmpFPredicate.OGT, _ptx_abs(zz), c_zz_eps),
                                        pix_state_tys,
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_zz.then_block):
                                        inv_zz = _ptx_rcp_approx(zz)
                                        u = arith.mulf(zx, inv_zz)
                                        v = arith.mulf(zy, inv_zz)
                                        gw_3d = math_d.fma(u, u, arith.mulf(v, v))
                                        gw_2d = arith.mulf(
                                            c_flt_inv2, math_d.fma(dx, dx, arith.mulf(dy, dy))
                                        )
                                        gw_min = arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OLT, gw_3d, gw_2d),
                                            gw_3d,
                                            gw_2d,
                                        )
                                        sigma = arith.mulf(c05_f32, gw_min)
                                        if_sig = scf.IfOp(
                                            arith.cmpf(arith.CmpFPredicate.OGE, sigma, c0_f32),
                                            pix_state_tys,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_sig.then_block):
                                            raw_a = arith.mulf(
                                                op_attr,
                                                _ptx_ex2_approx(arith.mulf(c_neg_log2e, sigma)),
                                            )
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
                                                next_T = arith.mulf(
                                                    cur_T, arith.subf(c1_f32, alpha)
                                                )
                                                if_keep = scf.IfOp(
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.OGT,
                                                        next_T,
                                                        c_trans_thr,
                                                    ),
                                                    pix_state_tys,
                                                    has_else=True,
                                                )
                                                with ir.InsertionPoint(if_keep.then_block):
                                                    fac = arith.mulf(alpha, cur_T)
                                                    acc_new: list[ir.Value] = []
                                                    z_g = c0_f32
                                                    for c in range(cdim):
                                                        cv = _ld_attr(15 + c)
                                                        acc_new.append(
                                                            math_d.fma(fac, cv, cur_acc[c])
                                                        )
                                                        if c == cdim - 1:
                                                            z_g = cv
                                                    n_new = [
                                                        math_d.fma(fac, _ld_attr(12 + i), cur_n[i])
                                                        for i in range(3)
                                                    ]
                                                    if distloss:
                                                        cur_dist, cur_awz = cur_dl
                                                        fz = arith.mulf(fac, z_g)
                                                        dist_n = math_d.fma(
                                                            c2_f32,
                                                            arith.subf(
                                                                arith.mulf(
                                                                    fz, arith.subf(c1_f32, cur_T)
                                                                ),
                                                                arith.mulf(fac, cur_awz),
                                                            ),
                                                            cur_dist,
                                                        )
                                                        awz_n = arith.addf(cur_awz, fz)
                                                        dl_new = [dist_n, awz_n]
                                                    else:
                                                        dl_new = []
                                                    med_n = arith.select(
                                                        arith.cmpf(
                                                            arith.CmpFPredicate.OGT, cur_T, c05_f32
                                                        ),
                                                        z_g,
                                                        cur_med,
                                                    )
                                                    scf.yield_(
                                                        [
                                                            next_T,
                                                            arith.addi(batch_off, k_cur),
                                                            c1_i1,
                                                            med_n,
                                                            *dl_new,
                                                            *n_new,
                                                            *acc_new,
                                                        ]
                                                    )
                                                with ir.InsertionPoint(if_keep.else_block):
                                                    scf.yield_(
                                                        [
                                                            cur_T,
                                                            cur_last,
                                                            c0_i1,
                                                            cur_med,
                                                            *cur_dl,
                                                            *cur_n,
                                                            *cur_acc,
                                                        ]
                                                    )
                                                scf.yield_(list(if_keep.results))
                                            with ir.InsertionPoint(if_alpha.else_block):
                                                scf.yield_(pst)
                                            scf.yield_(list(if_alpha.results))
                                        with ir.InsertionPoint(if_sig.else_block):
                                            scf.yield_(pst)
                                        scf.yield_(list(if_sig.results))
                                    with ir.InsertionPoint(if_zz.else_block):
                                        scf.yield_(pst)
                                    scf.yield_(list(if_zz.results))
                                with ir.InsertionPoint(if_al.else_block):
                                    scf.yield_(pst)
                                scf.yield_(list(if_al.results))
                            with ir.InsertionPoint(if_gk.else_block):
                                scf.yield_(
                                    [cur_T, cur_last, c0_i1, cur_med, *cur_dl, *cur_n, *cur_acc]
                                )
                            scf.yield_([arith.addi(k_cur, c1_i32), *list(if_gk.results)])

                        k_res = list(k_loop.results[1:])
                        if use_aos:
                            if_wait = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_wait.then_block):
                                _ptx_cp_async_wait_all()
                                scf.yield_([])
                            next_active = _ptx_bar_red_or_cta(k_res[2])
                            if not precomputed_cofactors:
                                if_conv = scf.IfOp(arith.andi(has_next, next_active))
                                with ir.InsertionPoint(if_conv.then_block):
                                    _convert_aos_cofactors(nxt_buf)
                                    gpu_d.barrier()
                                    scf.yield_([])
                            scf.yield_([next_start, nxt_buf, next_active, *k_res])
                        else:
                            next_active = _ptx_bar_red_or_cta(k_res[2])
                            scf.yield_([next_start, next_active, *k_res])

                    scf.yield_(list(w_loop.results[3 if use_aos else 2 :]))
                with ir.InsertionPoint(if_work.else_block):
                    scf.yield_(init_p)
                final_state = list(if_work.results)
            else:
                final_state = init_p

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

            if_st = scf.IfOp(in_p)
            with ir.InsertionPoint(if_st.then_block):
                T_f, last_f, _, med_f = final_state[:4]
                dl_f = final_state[4 : 4 + n_dl_st]
                n_f = final_state[4 + n_dl_st : 4 + n_dl_st + 3]
                acc_f = final_state[4 + n_dl_st + 3 :]
                base_c = pix_idx if cdim == 1 else arith.muli(pix_idx, arith.constant(idx_ty, cdim))
                for c in range(cdim):
                    val_c = math_d.fma(T_f, bg_vals[c], acc_f[c]) if has_bg else acc_f[c]
                    memref_d.store(
                        val_c,
                        out_rgb_ir,
                        [base_c if c == 0 else arith.addi(base_c, arith.constant(idx_ty, c))],
                    )
                memref_d.store(arith.subf(c1_f32, T_f), out_alpha_ir, [pix_idx])
                p3 = arith.muli(pix_idx, arith.constant(idx_ty, 3))
                memref_d.store(n_f[0], out_nor_ir, [p3])
                memref_d.store(n_f[1], out_nor_ir, [arith.addi(p3, arith.constant(idx_ty, 1))])
                memref_d.store(n_f[2], out_nor_ir, [arith.addi(p3, arith.constant(idx_ty, 2))])
                memref_d.store(dl_f[0] if distloss else c0_f32, out_dist_ir, [pix_idx])
                memref_d.store(med_f, out_med_ir, [pix_idx])
                if save_bwd_state:
                    memref_d.store(T_f, out_ft_ir, [pix_idx])
                    memref_d.store(dl_f[1] if distloss else c0_f32, out_awz_ir, [pix_idx])
                    memref_d.store(last_f, out_ll_ir, [pix_idx])
                scf.yield_([])

        _run_fwd_2dgs(*ro_refs, *out_refs, *scratch_refs, tile_global_arg)

    if n_isects > 0:
        if use_aos:
            scratch_types: tuple[object, ...] = (
                plgpu.SMEM((2 * chunk_sz * aos_stride,), jnp.float32),
                plgpu.SMEM((2 * chunk_sz,), jnp.int32),
            )
        else:
            scratch_types = (
                plgpu.SMEM((chunk_sz,), jnp.int32),
                plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
            )
    else:
        scratch_types = ()

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels * 3,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.int32),
        ),
        grid=(total_tiles,),
        scratch_types=scratch_types,
        num_threads=2,
        compiler_params=_NO_REDUCE,
    )(m2d_1d, rt_1d, col_1d, opa_1d, nor_1d, off_1d, fid_1d, bg_1d, msk_1d, pc_1d, packed_1d)


def _forward_2dgs_pallas(
    m2d_1d: Array,
    rt_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    nor_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    pc_1d: Array,
    *,
    packed_1d: Array | None = None,
    use_aos: bool = False,
    aos_stride: int = 20,
    n_imgs: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    distloss: bool,
    has_pair_count: bool,
    save_bwd_state: bool,
    precomputed_cofactors: bool = False,
):
    if tile_size == 16 and cdim <= 4:
        packed_arg = jnp.zeros((1,), dtype=jnp.float32) if packed_1d is None else packed_1d
        return _forward_2dgs_pallas_fused(
            m2d_1d,
            rt_1d,
            col_1d,
            opa_1d,
            nor_1d,
            off_1d,
            fid_1d,
            bg_1d,
            msk_1d,
            pc_1d,
            packed_arg,
            n_imgs=n_imgs,
            width=width,
            height=height,
            tw=tw,
            th=th,
            n_isects=n_isects,
            cdim=cdim,
            has_bg=has_bg,
            has_mask=has_mask,
            distloss=distloss,
            has_pair_count=has_pair_count,
            save_bwd_state=save_bwd_state,
            use_aos=use_aos,
            aos_stride=aos_stride,
            precomputed_cofactors=precomputed_cofactors,
        )
    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_w = 16
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, ((n_pix + 127) // 128) * 128)
    chunk_sz = _FWD_CHUNK_2DGS
    prefetch_col = cdim <= 8
    n_attr = 15 + (cdim if prefetch_col else 0)

    def kernel(
        m2d_ref,
        rt_ref,
        col_ref,
        opa_ref,
        nor_ref,
        off_ref,
        fid_ref,
        bg_ref,
        msk_ref,
        pc_ref,
        out_rgb_ref,
        out_alpha_ref,
        out_nor_ref,
        out_dist_ref,
        out_med_ref,
        out_ft_ref,
        out_awz_ref,
        out_ll_ref,
        s_idx_ref,
        s_attr_ref,
    ):
        tile_global = mgpu_program_id(0)
        sub_id = mgpu_program_id(1)
        sub_y = sub_id // jnp.int32(subs_x)
        sub_x = sub_id % jnp.int32(subs_x)
        img_id = tile_global // jnp.int32(num_tiles_per_img)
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
        tile_ly = sub_y * jnp.int32(sub_h) + ly
        tile_lx = sub_x * jnp.int32(sub_w) + lx
        ys = ty * jnp.int32(tile_size) + tile_ly
        xs = tx * jnp.int32(tile_size) + tile_lx
        in_img = (
            (idx_flat < jnp.int32(n_pix))
            & (tile_ly < jnp.int32(tile_size))
            & (tile_lx < jnp.int32(tile_size))
            & (ys < jnp.int32(height))
            & (xs < jnp.int32(width))
        )
        pix_idx = (img_id * jnp.int32(height) + ys) * jnp.int32(width) + xs
        px_f = xs.astype(jnp.float32) + jnp.float32(0.5)
        py_f = ys.astype(jnp.float32) + jnp.float32(0.5)

        z1d = mgpu_zeros(vec_n, jnp.float32)
        acc0 = tuple(z1d for _ in range(cdim))
        t0 = mgpu_full(vec_n, jnp.float32(1.0), jnp.float32)
        alive0 = in_img
        last0 = mgpu_full(vec_n, jnp.int32(-1), jnp.int32)
        dist0 = z1d if distloss else jnp.float32(0.0)
        awz0 = z1d if distloss else jnp.float32(0.0)

        fwd_fields: list[tuple[bool, object, int, int, float]] = [
            *((False, rt_ref, 9, m_i, 0.0) for m_i in range(9)),
            (False, m2d_ref, 2, 0, 0.0),
            (False, m2d_ref, 2, 1, 0.0),
            (False, opa_ref, 1, 0, 0.0),
            *((False, nor_ref, 3, n_i, 0.0) for n_i in range(3)),
        ]
        if prefetch_col:
            for c in range(cdim):
                fwd_fields.append((False, col_ref, cdim, c, 0.0))

        def cond(carry):
            idx = carry[0]
            alive = carry[9]
            return (idx < end) & mgpu_any_cta(alive)

        def body(carry):
            idx, acc, n0, n1, n2, T, distort, accum_wz, med_d, alive, last_local = carry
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
            )

            def step_k(k, st):
                acc_s, n0_s, n1_s, n2_s, T_s, dist_s, awz_s, med_s, alive_s, last_s = st
                cur = idx + jnp.int32(k)
                g = mgpu_smem_load_scalar(s_idx_ref, k)
                g_ok = g >= jnp.int32(0)
                gs = jnp.maximum(g, jnp.int32(0))
                k_i32 = jnp.int32(k)
                m00 = mgpu_smem_load_scalar(s_attr_ref, k_i32)
                m01 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(chunk_sz) + k_i32)
                m02 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(2 * chunk_sz) + k_i32)
                m10 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(3 * chunk_sz) + k_i32)
                m11 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(4 * chunk_sz) + k_i32)
                m12 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(5 * chunk_sz) + k_i32)
                m20 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(6 * chunk_sz) + k_i32)
                m21 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(7 * chunk_sz) + k_i32)
                m22 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(8 * chunk_sz) + k_i32)

                hu0 = px_f * m20 - m00
                hu1 = px_f * m21 - m01
                hu2 = px_f * m22 - m02
                hv0 = py_f * m20 - m10
                hv1 = py_f * m21 - m11
                hv2 = py_f * m22 - m12
                zx = hu1 * hv2 - hu2 * hv1
                zy = hu2 * hv0 - hu0 * hv2
                zz = hu0 * hv1 - hu1 * hv0
                zz_ok = jnp.abs(zz) > jnp.float32(1e-12)
                inv_zz = jnp.float32(1.0) / jnp.where(zz_ok, zz, jnp.float32(1.0))
                u = zx * inv_zz
                v = zy * inv_zz
                gw_3d = u * u + v * v

                mx = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(9 * chunk_sz) + k_i32)
                my = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(10 * chunk_sz) + k_i32)
                dx = mx - px_f
                dy = my - py_f
                gw_2d = jnp.float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                sigma = jnp.float32(0.5) * jnp.minimum(gw_3d, gw_2d)

                op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(11 * chunk_sz) + k_i32)
                alpha = jnp.minimum(
                    jnp.float32(MAX_ALPHA),
                    op * jnp.exp2(jnp.float32(_NEG_LOG2E) * jnp.maximum(sigma, jnp.float32(0.0))),
                )
                hit = (
                    alive_s
                    & g_ok
                    & zz_ok
                    & (sigma >= jnp.float32(0.0))
                    & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                )
                next_T = T_s * (jnp.float32(1.0) - alpha)
                keep = next_T > jnp.float32(TRANSMITTANCE_THRESHOLD)
                contrib = hit & keep
                fac = jnp.where(contrib, alpha * T_s, jnp.float32(0.0))

                base_c = gs * jnp.int32(cdim)
                acc_list = []
                z_g = jnp.float32(0.0)
                for c in range(cdim):
                    cv = (
                        mgpu_smem_load_scalar(s_attr_ref, jnp.int32((15 + c) * chunk_sz) + k_i32)
                        if prefetch_col
                        else col_ref[base_c + jnp.int32(c)]
                    )
                    acc_list.append(acc_s[c] + fac * cv)
                    if c == cdim - 1:
                        z_g = cv
                nor0 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(12 * chunk_sz) + k_i32)
                nor1 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(13 * chunk_sz) + k_i32)
                nor2 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(14 * chunk_sz) + k_i32)
                n0_n = n0_s + fac * nor0
                n1_n = n1_s + fac * nor1
                n2_n = n2_s + fac * nor2
                if distloss:
                    distort_n = dist_s + jnp.float32(2.0) * (
                        fac * z_g * (jnp.float32(1.0) - T_s) - fac * awz_s
                    )
                    accum_wz_n = awz_s + fac * z_g
                else:
                    distort_n = dist_s
                    accum_wz_n = awz_s
                med_n = jnp.where(contrib & (T_s > jnp.float32(0.5)), z_g, med_s)
                T_n = jnp.where(contrib, next_T, T_s)
                last_n = jnp.where(contrib, cur - start, last_s)
                alive_n = jnp.where(hit, keep, alive_s & g_ok)
                return (
                    tuple(acc_list),
                    n0_n,
                    n1_n,
                    n2_n,
                    T_n,
                    distort_n,
                    accum_wz_n,
                    med_n,
                    alive_n,
                    last_n,
                )

            st_n = lax.fori_loop(
                0,
                chunk_sz,
                step_k,
                (acc, n0, n1, n2, T, distort, accum_wz, med_d, alive, last_local),
            )
            return (idx + jnp.int32(chunk_sz), *st_n)

        if n_isects > 0:
            _, acc, n0, n1, n2, T, distort, accum_wz, med_d, _, last_local = lax.while_loop(
                cond, body, (start, acc0, z1d, z1d, z1d, t0, dist0, awz0, z1d, alive0, last0)
            )
        else:
            acc, n0, n1, n2, T, distort, accum_wz, med_d, last_local = (
                acc0,
                z1d,
                z1d,
                z1d,
                t0,
                dist0,
                awz0,
                z1d,
                last0,
            )

        for c in range(cdim):
            val = acc[c]
            if has_bg:
                val = val + T * bg_ref[img_id * jnp.int32(cdim) + jnp.int32(c)]
            mgpu_store(out_rgb_ref, pix_idx * jnp.int32(cdim) + jnp.int32(c), val, mask=in_img)
        mgpu_store(out_alpha_ref, pix_idx, jnp.float32(1.0) - T, mask=in_img)
        mgpu_store(out_nor_ref, pix_idx * jnp.int32(3), n0, mask=in_img)
        mgpu_store(out_nor_ref, pix_idx * jnp.int32(3) + jnp.int32(1), n1, mask=in_img)
        mgpu_store(out_nor_ref, pix_idx * jnp.int32(3) + jnp.int32(2), n2, mask=in_img)
        mgpu_store(out_dist_ref, pix_idx, distort if distloss else z1d, mask=in_img)
        mgpu_store(out_med_ref, pix_idx, med_d, mask=in_img)
        if save_bwd_state:
            mgpu_store(out_ft_ref, pix_idx, T, mask=in_img)
            mgpu_store(out_awz_ref, pix_idx, accum_wz if distloss else z1d, mask=in_img)
            mgpu_store(out_ll_ref, pix_idx, last_local, mask=in_img)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels * 3,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.int32),
        ),
        grid=(total_tiles, subs_per_tile),
        scratch_types=(
            plgpu.SMEM((chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
        ),
    )(m2d_1d, rt_1d, col_1d, opa_1d, nor_1d, off_1d, fid_1d, bg_1d, msk_1d, pc_1d)


def _backward_2dgs_pallas(
    m2d_1d: Array,
    rt_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    nor_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    ft_1d: Array,
    awz_1d: Array,
    ll_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    v_rnor_1d: Array,
    v_dist_1d: Array,
    *,
    packed_1d: Array | None = None,
    use_aos: bool = False,
    aos_stride: int = 20,
    m_count: int,
    n_imgs: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    distloss: bool,
    absgrad: bool,
    has_normal_grad: bool = True,
    has_alpha_grad: bool = True,
):
    m_alloc = max(m_count, 1)
    bg_alloc = n_imgs * cdim if has_bg else 1

    if n_isects == 0 and not has_bg:
        return (
            jnp.zeros((m_alloc * 2,), dtype=jnp.float32),
            jnp.zeros((m_alloc * 9,), dtype=jnp.float32),
            jnp.zeros((m_alloc * cdim,), dtype=jnp.float32),
            jnp.zeros((m_alloc,), dtype=jnp.float32),
            jnp.zeros((m_alloc * 3,), dtype=jnp.float32),
            jnp.zeros((m_alloc * 2,), dtype=jnp.float32),
            jnp.zeros((bg_alloc,), dtype=jnp.float32),
        )

    zero_sizes = [
        m_alloc * 2,
        m_alloc * 9,
        m_alloc * cdim,
        m_alloc,
        m_alloc * 3,
        m_alloc * 2,
    ]
    if has_bg:
        zero_sizes.append(bg_alloc)
    zero_bufs = mgpu_zero_buffers(zero_sizes)

    if tile_size == 16 and cdim <= 4:
        packed_arg = jnp.zeros((1,), dtype=jnp.float32) if packed_1d is None else packed_1d
        return _backward_2dgs_pallas_fused(
            m2d_1d,
            rt_1d,
            col_1d,
            opa_1d,
            nor_1d,
            off_1d,
            fid_1d,
            bg_1d,
            msk_1d,
            ft_1d,
            awz_1d,
            ll_1d,
            v_rgb_1d,
            v_alpha_1d,
            v_rnor_1d,
            v_dist_1d,
            packed_arg,
            zero_bufs,
            zero_sizes=zero_sizes,
            n_imgs=n_imgs,
            width=width,
            height=height,
            tw=tw,
            th=th,
            n_isects=n_isects,
            cdim=cdim,
            has_bg=has_bg,
            has_mask=has_mask,
            distloss=distloss,
            absgrad=absgrad,
            use_aos=use_aos,
            aos_stride=aos_stride,
            has_normal_grad=has_normal_grad,
            has_alpha_grad=has_alpha_grad,
        )

    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    # 8x16 sub-tile activates all 128 threads in the warpgroup while keeping register pressure compact
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, 16)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, ((n_pix + 127) // 128) * 128)
    chunk_sz = _BWD_CHUNK_2DGS
    prefetch_col = cdim <= 8
    batch_col = cdim <= 8
    n_attr = 15 + (cdim if prefetch_col else 0)
    n_grad = 17 + (cdim if batch_col else 0)
    n_ro = 16
    n_grad_bufs = len(zero_sizes)

    def kernel(*k_args):
        (
            m2d_ref,
            rt_ref,
            col_ref,
            opa_ref,
            nor_ref,
            off_ref,
            fid_ref,
            bg_ref,
            msk_ref,
            ft_ref,
            awz_ref,
            ll_ref,
            vrgb_ref,
            va_ref,
            vnor_ref,
            vdist_ref,
        ) = k_args[:n_ro]
        out_refs = k_args[n_ro + n_grad_bufs : n_ro + 2 * n_grad_bufs]
        s_idx_ref, s_attr_ref, s_grad_ref = k_args[n_ro + 2 * n_grad_bufs :]
        g_m2d_ref, g_rt_ref, g_col_ref, g_opa_ref, g_nor_ref, g_den_ref = out_refs[:6]
        g_bg_ref = out_refs[6] if has_bg else None
        tile_global = mgpu_program_id(0)
        sub_id = mgpu_program_id(1)
        sub_y = sub_id // jnp.int32(subs_x)
        sub_x = sub_id % jnp.int32(subs_x)
        img_id = tile_global // jnp.int32(num_tiles_per_img)
        tile_local = tile_global % jnp.int32(num_tiles_per_img)
        ty = tile_local // jnp.int32(tw)
        tx = tile_local % jnp.int32(tw)

        idx_flat = mgpu_arange(vec_n, jnp.int32)
        ly = idx_flat // jnp.int32(sub_w)
        lx = idx_flat % jnp.int32(sub_w)
        tile_ly = sub_y * jnp.int32(sub_h) + ly
        tile_lx = sub_x * jnp.int32(sub_w) + lx
        ys = ty * jnp.int32(tile_size) + tile_ly
        xs = tx * jnp.int32(tile_size) + tile_lx
        in_img = (
            (idx_flat < jnp.int32(n_pix))
            & (tile_ly < jnp.int32(tile_size))
            & (tile_lx < jnp.int32(tile_size))
            & (ys < jnp.int32(height))
            & (xs < jnp.int32(width))
        )
        pix_idx = (img_id * jnp.int32(height) + ys) * jnp.int32(width) + xs
        px_f = xs.astype(jnp.float32) + jnp.float32(0.5)
        py_f = ys.astype(jnp.float32) + jnp.float32(0.5)

        start = off_ref[tile_global]
        my_last = mgpu_load(ll_ref, pix_idx, mask=in_img, other=jnp.int32(-1))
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
        if distloss:
            accum_wz = mgpu_load(awz_ref, pix_idx, mask=in_img, other=jnp.float32(0.0))
            v_d = mgpu_load(vdist_ref, pix_idx, mask=in_img, other=jnp.float32(0.0))
        else:
            accum_wz = jnp.float32(0.0)
            v_d = jnp.float32(0.0)
        vn0 = mgpu_load(vnor_ref, pix_idx * jnp.int32(3), mask=in_img, other=jnp.float32(0.0))
        vn1 = mgpu_load(
            vnor_ref, pix_idx * jnp.int32(3) + jnp.int32(1), mask=in_img, other=jnp.float32(0.0)
        )
        vn2 = mgpu_load(
            vnor_ref, pix_idx * jnp.int32(3) + jnp.int32(2), mask=in_img, other=jnp.float32(0.0)
        )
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
            *((False, rt_ref, 9, m_i, 0.0) for m_i in range(9)),
            (False, m2d_ref, 2, 0, 0.0),
            (False, m2d_ref, 2, 1, 0.0),
            (False, opa_ref, 1, 0, 0.0),
            *((False, nor_ref, 3, n_i, 0.0) for n_i in range(3)),
        ]
        if prefetch_col:
            for c in range(cdim):
                bwd_fields.append((False, col_ref, cdim, c, 0.0))

        flush_specs: list[tuple[int, bool, object, int, int]] = [
            (0, False, g_m2d_ref, 2, 0),
            (1, False, g_m2d_ref, 2, 1),
            *((2 + m_i, False, g_rt_ref, 9, m_i) for m_i in range(9)),
            (11, False, g_opa_ref, 1, 0),
            *((12 + n_i, False, g_nor_ref, 3, n_i) for n_i in range(3)),
            (15, False, g_den_ref, 2, 0),
            (16, False, g_den_ref, 2, 1),
        ]
        if batch_col:
            for c in range(cdim):
                flush_specs.append((17 + c, False, g_col_ref, cdim, c))

        if n_isects > 0:
            block_max_last = jnp.max(my_last)
            buf0 = tuple(z1d for _ in range(cdim))
            suf_w0 = z1d if distloss else jnp.float32(0.0)
            suf_wz0 = z1d if distloss else jnp.float32(0.0)
            buf_dist0 = z1d if distloss else jnp.float32(0.0)
            last_isect = max(n_isects - 1, 0)

            def cond(carry):
                return carry[0] >= jnp.int32(0)

            def body(carry):
                base_step, T, buf, bn0, bn1, bn2, suf_w, suf_wz, buf_dist = carry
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
                    n_grad_rows=n_grad,
                    grad_warps=4,
                )

                def inner(k, st):
                    T_s, buf_s, bn0_s, bn1_s, bn2_s, suf_w_s, suf_wz_s, buf_dist_s, any_c = st
                    step = base_step - jnp.int32(k)
                    k_i32 = jnp.int32(k)
                    g = mgpu_smem_load_scalar(s_idx_ref, k_i32)
                    gs = jnp.maximum(g, jnp.int32(0))
                    m00 = mgpu_smem_load_scalar(s_attr_ref, k_i32)
                    m01 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(chunk_sz) + k_i32)
                    m02 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(2 * chunk_sz) + k_i32)
                    m10 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(3 * chunk_sz) + k_i32)
                    m11 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(4 * chunk_sz) + k_i32)
                    m12 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(5 * chunk_sz) + k_i32)
                    m20 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(6 * chunk_sz) + k_i32)
                    m21 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(7 * chunk_sz) + k_i32)
                    m22 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(8 * chunk_sz) + k_i32)

                    hu0 = px_f * m20 - m00
                    hu1 = px_f * m21 - m01
                    hu2 = px_f * m22 - m02
                    hv0 = py_f * m20 - m10
                    hv1 = py_f * m21 - m11
                    hv2 = py_f * m22 - m12
                    zx = hu1 * hv2 - hu2 * hv1
                    zy = hu2 * hv0 - hu0 * hv2
                    zz = hu0 * hv1 - hu1 * hv0
                    zz_ok = jnp.abs(zz) > jnp.float32(1e-12)
                    inv_zz = jnp.float32(1.0) / jnp.where(zz_ok, zz, jnp.float32(1.0))
                    u = zx * inv_zz
                    v = zy * inv_zz
                    gw_3d = u * u + v * v

                    mx = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(9 * chunk_sz) + k_i32)
                    my = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(10 * chunk_sz) + k_i32)
                    dx = mx - px_f
                    dy = my - py_f
                    gw_2d = jnp.float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                    use_3d = gw_3d <= gw_2d
                    sigma = jnp.float32(0.5) * jnp.where(use_3d, gw_3d, gw_2d)
                    vis = jnp.exp2(jnp.float32(_NEG_LOG2E) * jnp.maximum(sigma, jnp.float32(0.0)))
                    op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(11 * chunk_sz) + k_i32)
                    raw_alpha = op * vis
                    alpha = jnp.minimum(jnp.float32(MAX_ALPHA), raw_alpha)
                    hit = (
                        (g >= jnp.int32(0))
                        & in_img
                        & (step <= my_last)
                        & zz_ok
                        & (sigma >= jnp.float32(0.0))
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

                        base_c = gs * jnp.int32(cdim)
                        buf_list = []
                        col_grad_vecs = []
                        gc_last = z1d
                        z_g = jnp.float32(0.0)
                        for c in range(cdim):
                            col_c = (
                                mgpu_smem_load_scalar(
                                    s_attr_ref, jnp.int32((15 + c) * chunk_sz) + k_i32
                                )
                                if prefetch_col
                                else col_ref[base_c + jnp.int32(c)]
                            )
                            gc_pix = fac * vr[c]
                            if distloss and c == cdim - 1:
                                z_g = col_c
                                gc_last = gc_pix
                                if batch_col:
                                    col_grad_vecs.append(z1d)
                            else:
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

                        nor0 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(12 * chunk_sz) + k_i32)
                        nor1 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(13 * chunk_sz) + k_i32)
                        nor2 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(14 * chunk_sz) + k_i32)
                        gn0_p = fac * vn0
                        gn1_p = fac * vn1
                        gn2_p = fac * vn2
                        va_term = (
                            va_term
                            + (nor0 * T_b - bn0_s * ra) * vn0
                            + (nor1 * T_b - bn1_s * ra) * vn1
                            + (nor2 * T_b - bn2_s * ra) * vn2
                        )
                        bn0_n = bn0_s + nor0 * fac
                        bn1_n = bn1_s + nor1 * fac
                        bn2_n = bn2_s + nor2 * fac

                        if distloss:
                            pref_w = jnp.float32(1.0) - T_b
                            pref_wz = accum_wz - suf_wz_s - fac * z_g
                            dD_dw = jnp.float32(2.0) * (
                                z_g * pref_w - pref_wz + suf_wz_s - z_g * suf_w_s
                            )
                            dD_dz = jnp.float32(2.0) * fac * (pref_w - suf_w_s)
                            va_term = va_term + v_d * (T_b * dD_dw - ra * buf_dist_s)
                            gc_last = gc_last + v_d * dD_dz
                            if batch_col:
                                col_grad_vecs[cdim - 1] = gc_last
                            else:
                                gc_last_sum = jnp.sum(gc_last)
                                mgpu_atomic_add(
                                    g_col_ref,
                                    base_c + jnp.int32(cdim - 1),
                                    gc_last_sum,
                                    mask=(gc_last_sum != jnp.float32(0.0)),
                                )
                            suf_w_n = suf_w_s + fac
                            suf_wz_n = suf_wz_s + fac * z_g
                            buf_dist_n = buf_dist_s + fac * dD_dw
                        else:
                            suf_w_n, suf_wz_n, buf_dist_n = suf_w_s, suf_wz_s, buf_dist_s

                        unclamped = hit & (raw_alpha <= jnp.float32(MAX_ALPHA))
                        va_m = jnp.where(unclamped, va_term, jnp.float32(0.0))
                        gop_p = vis * va_m

                        v_sigma = jnp.float32(-1.0) * raw_alpha * va_m
                        v_sig_3d = jnp.where(use_3d, v_sigma, jnp.float32(0.0))
                        v_sig_2d = jnp.where(use_3d, jnp.float32(0.0), v_sigma)

                        v_u = v_sig_3d * u
                        v_v = v_sig_3d * v
                        v_zx = v_u * inv_zz
                        v_zy = v_v * inv_zz
                        v_zz = (jnp.float32(0.0) - (v_u * u + v_v * v)) * inv_zz
                        v_hu0 = hv1 * v_zz - hv2 * v_zy
                        v_hu1 = hv2 * v_zx - hv0 * v_zz
                        v_hu2 = hv0 * v_zy - hv1 * v_zx
                        v_hv0 = v_zy * hu2 - v_zz * hu1
                        v_hv1 = v_zz * hu0 - v_zx * hu2
                        v_hv2 = v_zx * hu1 - v_zy * hu0

                        grt0_p = jnp.float32(0.0) - v_hu0
                        grt1_p = jnp.float32(0.0) - v_hu1
                        grt2_p = jnp.float32(0.0) - v_hu2
                        grt3_p = jnp.float32(0.0) - v_hv0
                        grt4_p = jnp.float32(0.0) - v_hv1
                        grt5_p = jnp.float32(0.0) - v_hv2
                        grt6_p = px_f * v_hu0 + py_f * v_hv0
                        grt7_p = px_f * v_hu1 + py_f * v_hv1
                        grt8_p = px_f * v_hu2 + py_f * v_hv2

                        gmx_pix = v_sig_2d * jnp.float32(FILTER_INV_SQUARE_2DGS) * dx
                        gmy_pix = v_sig_2d * jnp.float32(FILTER_INV_SQUARE_2DGS) * dy

                        if absgrad:
                            v_px = v_hu0 * m20 + v_hu1 * m21 + v_hu2 * m22
                            v_py = v_hv0 * m20 + v_hv1 * m21 + v_hv2 * m22
                            gdx_p = jnp.abs(jnp.where(use_3d, jnp.float32(0.0) - v_px, gmx_pix))
                            gdy_p = jnp.abs(jnp.where(use_3d, jnp.float32(0.0) - v_py, gmy_pix))
                        else:
                            gdx_p = m20 * grt0_p + m21 * grt1_p + m22 * grt2_p + gmx_pix
                            gdy_p = m20 * grt3_p + m21 * grt4_p + m22 * grt5_p + gmy_pix

                        pack_vecs = [
                            gmx_pix,
                            gmy_pix,
                            grt0_p,
                            grt1_p,
                            grt2_p,
                            grt3_p,
                            grt4_p,
                            grt5_p,
                            grt6_p,
                            grt7_p,
                            grt8_p,
                            gop_p,
                            gn0_p,
                            gn1_p,
                            gn2_p,
                            gdx_p,
                            gdy_p,
                            *col_grad_vecs,
                        ]
                        mgpu_warp_reduce_store_pack(
                            s_grad_ref, k, chunk_sz, pack_vecs, active_mask=hit
                        )

                        return (
                            T_b,
                            tuple(buf_list),
                            bn0_n,
                            bn1_n,
                            bn2_n,
                            suf_w_n,
                            suf_wz_n,
                            buf_dist_n,
                            any_c | any_hit,
                        )

                    return lax.cond(any_hit, _do_hit, lambda _: st, None)

                init_st = (T, buf, bn0, bn1, bn2, suf_w, suf_wz, buf_dist, jnp.bool_(False))
                (
                    T_n,
                    buf_n,
                    bn0_n,
                    bn1_n,
                    bn2_n,
                    suf_w_n,
                    suf_wz_n,
                    buf_dist_n,
                    chunk_any,
                ) = lax.fori_loop(0, chunk_sz, inner, init_st)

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
                return (
                    base_step - jnp.int32(chunk_sz),
                    T_n,
                    buf_n,
                    bn0_n,
                    bn1_n,
                    bn2_n,
                    suf_w_n,
                    suf_wz_n,
                    buf_dist_n,
                )

            lax.while_loop(
                cond,
                body,
                (block_max_last, T_final, buf0, z1d, z1d, z1d, suf_w0, suf_wz0, buf_dist0),
            )

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in zero_sizes),
        grid=(total_tiles, subs_per_tile),
        input_output_aliases={n_ro + i: i for i in range(n_grad_bufs)},
        scratch_types=(
            plgpu.SMEM((chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
            plgpu.SMEM((4 * n_grad * chunk_sz,), jnp.float32),
        ),
    )(
        m2d_1d,
        rt_1d,
        col_1d,
        opa_1d,
        nor_1d,
        off_1d,
        fid_1d,
        bg_1d,
        msk_1d,
        ft_1d,
        awz_1d,
        ll_1d,
        v_rgb_1d,
        v_alpha_1d,
        v_rnor_1d,
        v_dist_1d,
        *zero_bufs,
    )
    gm, grt, gcol, gop, gnor, gden = res[:6]
    gbg = res[6] if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    return gm, grt, gcol, gop, gnor, gden, gbg


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24),
)
def _rast2d_pallas_op(
    m2d,
    rt,
    col,
    opa,
    nor,
    den,
    bg,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    m_count: int,
    n_imgs: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    distloss: bool,
    absgrad: bool,
    has_pair_count: bool,
):
    del den, absgrad
    m2d_1d = m2d.reshape(-1)
    rt_1d = rt.reshape(-1)
    col_1d = col.reshape(-1)
    opa_1d = opa.reshape(-1)
    nor_1d = nor.reshape(-1)
    aos_stride = _aos_stride_2dgs(cdim)
    use_aos = _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, False)
    packed_1d = (
        _pack_aos_2dgs_pallas(
            m2d_1d,
            rt_1d,
            col_1d,
            opa_1d,
            nor_1d,
            m_count=m_count,
            cdim=cdim,
            aos_stride=aos_stride,
            precompute_cofactors=True,
        )
        if use_aos
        else jnp.zeros((1,), dtype=jnp.float32)
    )
    rgb, alpha, rnor, distort, med, _, _, _ = _forward_2dgs_pallas(
        m2d_1d,
        rt_1d,
        col_1d,
        opa_1d,
        nor_1d,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        packed_1d=packed_1d,
        use_aos=use_aos,
        aos_stride=aos_stride,
        n_imgs=n_imgs,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        distloss=distloss,
        has_pair_count=has_pair_count,
        save_bwd_state=False,
        precomputed_cofactors=use_aos,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3),
        distort.reshape(n_imgs, height, width, 1),
        med.reshape(n_imgs, height, width, 1),
    )


def _rast2d_pallas_fwd(
    m2d,
    rt,
    col,
    opa,
    nor,
    den,
    bg,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    m_count,
    n_imgs,
    width,
    height,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    distloss,
    absgrad,
    has_pair_count,
):
    del den, absgrad
    m2d = m2d.value
    rt = rt.value
    col = col.value
    opa = opa.value
    nor = nor.value
    bg = bg.value
    off_a = off_a.value
    fid_a = fid_a.value
    msk_a = msk_a.value
    pc_a = pc_a.value
    m2d_1d = m2d.reshape(-1)
    rt_1d = rt.reshape(-1)
    col_1d = col.reshape(-1)
    opa_1d = opa.reshape(-1)
    nor_1d = nor.reshape(-1)
    aos_stride = _aos_stride_2dgs(cdim)
    use_aos = _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, True)
    packed_1d = (
        _pack_aos_2dgs_pallas(
            m2d_1d,
            rt_1d,
            col_1d,
            opa_1d,
            nor_1d,
            m_count=m_count,
            cdim=cdim,
            aos_stride=aos_stride,
            precompute_cofactors=False,
        )
        if use_aos
        else jnp.zeros((1,), dtype=jnp.float32)
    )
    rgb, alpha, rnor, distort, med, final_t, accum_wz, last_local = _forward_2dgs_pallas(
        m2d_1d,
        rt_1d,
        col_1d,
        opa_1d,
        nor_1d,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        packed_1d=packed_1d,
        use_aos=use_aos,
        aos_stride=aos_stride,
        n_imgs=n_imgs,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        distloss=distloss,
        has_pair_count=has_pair_count,
        save_bwd_state=True,
        precomputed_cofactors=False,
    )
    placeholder = jnp.zeros((1,), dtype=jnp.float32)
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3),
        distort.reshape(n_imgs, height, width, 1),
        med.reshape(n_imgs, height, width, 1),
    ), (
        placeholder if use_aos else m2d,
        placeholder if use_aos else rt,
        placeholder if use_aos else col,
        placeholder if use_aos else opa,
        placeholder if use_aos else nor,
        packed_1d,
        bg,
        off_a,
        fid_a,
        msk_a,
        final_t,
        accum_wz,
        last_local,
    )


def _rast2d_pallas_bwd(
    m_count,
    n_imgs,
    width,
    height,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    distloss,
    absgrad,
    has_pair_count,
    res,
    cotangents,
):
    del has_pair_count
    m2d, rt, col, opa, nor, packed_1d, bg, off_a, fid_a, msk_a, final_t, accum_wz, last_local = res
    aos_stride = _aos_stride_2dgs(cdim)
    use_aos = _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, True)
    fused_16 = tile_size == 16 and cdim <= 4
    v_rgb, v_alpha, v_rnor, v_dist, _v_med = cotangents
    SymZero = jax.custom_derivatives.SymbolicZero
    has_normal_grad = not isinstance(v_rnor, SymZero)
    has_alpha_grad = not isinstance(v_alpha, SymZero)
    eff_distloss = distloss and (not isinstance(v_dist, SymZero))
    n_pix = n_imgs * height * width
    v_rgb_arr = (
        jnp.zeros((n_pix * cdim,), dtype=jnp.float32)
        if isinstance(v_rgb, SymZero)
        else v_rgb.astype(jnp.float32).reshape(-1)
    )
    v_alpha_arr = (
        jnp.zeros((1 if fused_16 else n_pix,), dtype=jnp.float32)
        if not has_alpha_grad
        else v_alpha.astype(jnp.float32).reshape(-1)
    )
    v_rnor_arr = (
        jnp.zeros((1 if fused_16 else n_pix * 3,), dtype=jnp.float32)
        if not has_normal_grad
        else v_rnor.astype(jnp.float32).reshape(-1)
    )
    v_dist_arr = (
        jnp.zeros((1 if (fused_16 or not eff_distloss) else n_pix,), dtype=jnp.float32)
        if not eff_distloss
        else v_dist.astype(jnp.float32).reshape(-1)
    )
    m_alloc = max(m_count, 1)
    gm, grt, gcol, gop, gnor, gden, gbg = _backward_2dgs_pallas(
        m2d.reshape(-1),
        rt.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        nor.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        final_t,
        accum_wz,
        last_local,
        v_rgb_arr,
        v_alpha_arr,
        v_rnor_arr,
        v_dist_arr,
        packed_1d=packed_1d,
        use_aos=use_aos,
        aos_stride=aos_stride,
        m_count=m_count,
        n_imgs=n_imgs,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        distloss=eff_distloss,
        absgrad=absgrad,
        has_normal_grad=has_normal_grad,
        has_alpha_grad=has_alpha_grad,
    )
    return (
        gm.reshape(m_alloc, 2),
        grt.reshape(m_alloc, 3, 3),
        gcol.reshape(m_alloc, cdim),
        gop.reshape(m_alloc),
        gnor.reshape(m_alloc, 3),
        gden.reshape(m_alloc, 2),
        gbg if has_bg else jnp.zeros_like(bg),
        None,
        None,
        None,
        None,
    )


_rast2d_pallas_op.defvjp(_rast2d_pallas_fwd, _rast2d_pallas_bwd, symbolic_zeros=True)


def rasterize_2dgs_pallas(
    means2d: Array,
    ray_transforms: Array,
    colors: Array,
    opacities: Array,
    normals: Array,
    densify: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    absgrad: bool = False,
    distloss: bool = False,
    *,
    pair_count: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Pallas Mosaic GPU 2DGS surfel rasterizer with exact custom_vjp."""
    batch_img_shape = isect_offsets.shape[:-2]
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    D = int(colors.shape[-1])
    M = int(opacities.size)
    n_isects = int(flatten_ids.shape[0])
    if n_imgs == 0 or image_width == 0 or image_height == 0 or TH == 0 or TW == 0:
        out_hw = (*batch_img_shape, image_height, image_width)
        return (
            jnp.zeros((*out_hw, D), dtype=jnp.float32),
            jnp.zeros((*out_hw, 1), dtype=jnp.float32),
            jnp.zeros((*out_hw, 3), dtype=jnp.float32),
            jnp.zeros((*out_hw, 1), dtype=jnp.float32),
            jnp.zeros((*out_hw, 1), dtype=jnp.float32),
        )

    m2d_flat = means2d.astype(jnp.float32).reshape(-1, 2)
    rt_flat = ray_transforms.astype(jnp.float32).reshape(-1, 3, 3)
    col_flat = colors.astype(jnp.float32).reshape(-1, D)
    opa_flat = opacities.astype(jnp.float32).reshape(-1)
    nor_flat = normals.astype(jnp.float32).reshape(-1, 3)
    den_flat = densify.astype(jnp.float32).reshape(-1, 2)

    m2d_safe = jnp.zeros((1, 2), dtype=jnp.float32) if M == 0 else m2d_flat
    rt_safe = jnp.zeros((1, 3, 3), dtype=jnp.float32) if M == 0 else rt_flat
    col_safe = jnp.zeros((1, D), dtype=jnp.float32) if M == 0 else col_flat
    opa_safe = jnp.zeros((1,), dtype=jnp.float32) if M == 0 else opa_flat
    nor_safe = jnp.zeros((1, 3), dtype=jnp.float32) if M == 0 else nor_flat
    den_safe = jnp.zeros((1, 2), dtype=jnp.float32) if M == 0 else den_flat
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    offsets_1d = isect_offsets.astype(jnp.int32).reshape(-1)

    has_bg = backgrounds is not None
    bg_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_bg
        else _normalize_backgrounds(backgrounds, batch_img_shape, n_imgs, D, jnp.float32).reshape(
            -1
        )
    )
    has_mask = masks is not None
    mask_arg = (
        jnp.zeros((1,), dtype=jnp.int8)
        if not has_mask
        else _normalize_tile_masks(masks, batch_img_shape, n_imgs, TH, TW, jnp.int8).reshape(-1)
    )
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )

    rgb, alpha, rnor, distort, med = _rast2d_pallas_op(
        m2d_safe,
        rt_safe,
        col_safe,
        opa_safe,
        nor_safe,
        den_safe,
        bg_arg,
        offsets_1d,
        fids_safe,
        mask_arg,
        pc_arg,
        M,
        n_imgs,
        image_width,
        image_height,
        tile_size,
        TW,
        TH,
        n_isects,
        D,
        has_bg,
        has_mask,
        distloss,
        absgrad,
        has_pc,
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, D),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
        rnor.reshape(*batch_img_shape, image_height, image_width, 3),
        distort.reshape(*batch_img_shape, image_height, image_width, 1),
        med.reshape(*batch_img_shape, image_height, image_width, 1),
    )


__all__ = ["rasterize_2dgs_pallas"]
