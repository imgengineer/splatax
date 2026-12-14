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

import math

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import cdiv, mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu as gpu_d, llvm, math as math_d, memref as memref_d, scf

from .._constants import (
    ALPHA_THRESHOLD,
    GAUSSIAN_EXTEND,
    MAX_ALPHA,
    SH_C0,
    SH_C1 as _C1,
    SH_C2_0 as _C2_0,
    SH_C2_2 as _C2_2,
    SH_C2_2B as _C2_2B,
    SH_C2_4 as _C2_4,
    SH_C3_0 as _C3_0,
    SH_C3_1 as _C3_1,
    SH_C3_2A as _C3_2A,
    SH_C3_2B as _C3_2B,
    SH_C3_3A as _C3_3A,
    SH_C3_3B as _C3_3B,
    TRANSMITTANCE_THRESHOLD,
)
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _extract_splat,
    _is_blackwell,
    _memref_ptr,
    _mlir_decode_e2m1_nibble_f32,
    _ptx_abs,
    _ptx_bar_red_or_cta,
    _ptx_brev,
    _ptx_clz,
    _ptx_cp_async_16,
    _ptx_cp_async_16_u32,
    _ptx_cp_async_commit,
    _ptx_cp_async_wait_all,
    _ptx_cvt_e2m1x2_f32,
    _ptx_cvt_e4m3x2_f32,
    _ptx_cvt_f16x2_e2m1x2_byte,
    _ptx_cvt_f16x2_e4m3x2_from_u32,
    _ptx_cvt_f32_e4m3_byte0,
    _ptx_ex2_approx,
    _ptx_ex2_approx_f16,
    _ptx_ex2_approx_f16x2,
    _ptx_half2_pack,
    _ptx_half2_sum_f32,
    _ptx_ld_global_v2_i32,
    _ptx_ld_global_v4_i32,
    _ptx_ld_global_v8_i32,
    _ptx_ld_shared_f32,
    _ptx_ld_shared_i32,
    _ptx_ld_shared_v4_f32,
    _ptx_lg2_approx,
    _ptx_nvfp4_fma_byte,
    _ptx_rcp_approx,
    _ptx_rsqrt_approx,
    _ptx_sqrt_approx,
    _ptx_st_global_cs_v8_f32,
    _ptx_st_global_v4_f32,
    _ptx_st_global_v8_f32,
    _ptx_st_global_v8_i32,
    _ptx_st_shared_i32,
    _ptx_vote_any,
    _ptx_vote_ballot,
    _smem_addr_u32,
    _smem_base_u32,
    mgpu_call,
    mgpu_planar_snake_2d,
    mgpu_program_id,
)

_LN2: float = 0.6931471805599453
_NEG_LOG2E: float = -1.4426950408889634

# Conservative float32 rounding margins for 8x4 warp-rect culling (matching rasterize.py / CuTe)
_CULL_Q_MAX: float = 1.0e4
_CULL_SIGMA_REL: float = 4.0e-6
_CULL_SIGMA_ABS: float = 1.0e-3
_CULL_EXTENT_REL: float = 2.0e-3
_CULL_EXTENT_ABS: float = 1.0e-3


# ---------------------------------------------------------------------------
# PTX / MLIR Helpers (half2 unpacking, vectorized f16 I/O, culling)
# ---------------------------------------------------------------------------


def _ptx_half2_get(u32_val: ir.Value, high: bool = False) -> ir.Value:
    """Decode low or high ``f16`` lane of a packed ``i32`` into ``f32``."""
    half = "hi" if high else "lo"
    return llvm.inline_asm(
        ir.F32Type.get(),
        [u32_val],
        f"{{ .reg .b16 lo, hi; mov.b32 {{lo, hi}}, $1; cvt.f32.f16 $0, {half}; }}",
        "=f,r",
        has_side_effects=False,
    )


def _ptx_ld_global_v4_f16_as_i32(
    g_ir: ir.Value, elem_off_i64: ir.Value, *, cache_hint: str = ""
) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value]:
    """Emit 16-byte aligned ``ld.global[hint].v4.u32`` on ``f16`` memref (8 f16s as 4 half2)."""
    f16 = ir.F16Type.get()
    i32 = ir.IntegerType.get_signless(32)
    g_base = _memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [elem_off_i64], [-2147483648], f16, llvm.GEPNoWrapFlags.none
    )
    st_ty = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
    res = llvm.inline_asm(
        st_ty,
        [g_ptr],
        f"ld.global{cache_hint}.v4.u32 {{$0, $1, $2, $3}}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
    )
    return (
        llvm.extractvalue(i32, res, [0]),
        llvm.extractvalue(i32, res, [1]),
        llvm.extractvalue(i32, res, [2]),
        llvm.extractvalue(i32, res, [3]),
    )


def _ptx_ld_global_v2_f16_as_i32(
    g_ir: ir.Value, elem_off_i64: ir.Value
) -> tuple[ir.Value, ir.Value]:
    """Emit 8-byte aligned ``ld.global.v2.u32`` on an ``f16`` memref (4 f16s as 2 half2 i32s)."""
    f16 = ir.F16Type.get()
    i32 = ir.IntegerType.get_signless(32)
    g_base = _memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [elem_off_i64], [-2147483648], f16, llvm.GEPNoWrapFlags.none
    )
    st_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = llvm.inline_asm(
        st_ty,
        [g_ptr],
        "ld.global.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
    )
    return (
        llvm.extractvalue(i32, res, [0]),
        llvm.extractvalue(i32, res, [1]),
    )


def _ptx_st_global_u64_f16(
    lo_u32: ir.Value, hi_u32: ir.Value, g_ir: ir.Value, elem_off_i64: ir.Value
) -> None:
    """Emit 8-byte aligned ``st.global.v2.b32`` storing 4 ``f16`` values (2 packed half2s)."""
    f16 = ir.F16Type.get()
    g_base = _memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [elem_off_i64], [-2147483648], f16, llvm.GEPNoWrapFlags.none
    )
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [g_ptr, lo_u32, hi_u32],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
    )


def _fmax(a: ir.Value, b: ir.Value) -> ir.Value:
    return arith.select(arith.cmpf(arith.CmpFPredicate.OGT, a, b), a, b)


def _fmin(a: ir.Value, b: ir.Value) -> ir.Value:
    return arith.select(arith.cmpf(arith.CmpFPredicate.OLT, a, b), a, b)


def _mlir_decode_ho_u(
    u: ir.Value,
    scale_val: ir.Value,
    spread: float,
    inv_norm: float,
    offset: float,
) -> ir.Value:
    """Decode signed-square quantized SH higher-order coefficient from uint32 ``u``."""
    f32 = ir.F32Type.get()
    c0_f = arith.constant(f32, 0.0)
    u_f = arith.uitofp(f32, u)
    v = math_d.fma(
        arith.mulf(u_f, arith.constant(f32, float(spread))),
        arith.constant(f32, float(inv_norm)),
        arith.constant(f32, float(offset)),
    )
    v2 = arith.mulf(v, v)
    v2_s = arith.select(arith.cmpf(arith.CmpFPredicate.OLT, v, c0_f), arith.negf(v2), v2)
    return arith.mulf(v2_s, scale_val)


def _mlir_eval_sh_bases_0_to_3(
    mx: ir.Value,
    my: ir.Value,
    mz: ir.Value,
    R00: ir.Value,
    R01: ir.Value,
    R02: ir.Value,
    t0: ir.Value,
    R10: ir.Value,
    R11: ir.Value,
    R12: ir.Value,
    t1: ir.Value,
    R20: ir.Value,
    R21: ir.Value,
    R22: ir.Value,
    t2: ir.Value,
    eff_deg: int,
) -> list[ir.Value]:
    """Compute SH basis values ``bv[0 .. (eff_deg+1)^2 - 1]`` matching CuTe inference kernel."""
    f32 = ir.F32Type.get()

    def c(v: float) -> ir.Value:
        return arith.constant(f32, float(v))

    bv: list[ir.Value] = [c(SH_C0)]
    if eff_deg >= 1:
        # Camera center o_cam = -R^T @ t
        oc0 = arith.negf(math_d.fma(R00, t0, math_d.fma(R10, t1, arith.mulf(R20, t2))))
        oc1 = arith.negf(math_d.fma(R01, t0, math_d.fma(R11, t1, arith.mulf(R21, t2))))
        oc2 = arith.negf(math_d.fma(R02, t0, math_d.fma(R12, t1, arith.mulf(R22, t2))))
        dx = arith.subf(mx, oc0)
        dy = arith.subf(my, oc1)
        dz = arith.subf(mz, oc2)
        d2 = math_d.fma(dx, dx, math_d.fma(dy, dy, arith.mulf(dz, dz)))
        d_inv = _ptx_rsqrt_approx(_fmax(d2, c(1e-12)))
        x = arith.mulf(dx, d_inv)
        y = arith.mulf(dy, d_inv)
        z = arith.mulf(dz, d_inv)
        bv.extend([arith.mulf(c(-_C1), y), arith.mulf(c(_C1), z), arith.mulf(c(-_C1), x)])
        if eff_deg >= 2:
            xx = arith.mulf(x, x)
            yy = arith.mulf(y, y)
            zz = arith.mulf(z, z)
            xy = arith.mulf(x, y)
            yz = arith.mulf(y, z)
            xz = arith.mulf(x, z)
            c1 = arith.subf(xx, yy)
            bv.extend(
                [
                    arith.mulf(c(_C2_0), xy),
                    arith.mulf(c(-_C2_0), yz),
                    math_d.fma(c(_C2_2), zz, c(-_C2_2B)),
                    arith.mulf(c(-_C2_0), xz),
                    arith.mulf(c(_C2_4), c1),
                ]
            )
            if eff_deg >= 3:
                s1 = arith.mulf(c(2.0), xy)
                c2 = arith.subf(arith.mulf(x, c1), arith.mulf(y, s1))
                s2 = math_d.fma(x, s1, arith.mulf(y, c1))
                q32 = math_d.fma(c(_C3_2A), zz, c(_C3_2B))
                bv.extend(
                    [
                        arith.mulf(c(_C3_0), s2),
                        arith.mulf(arith.mulf(c(_C3_1), z), s1),
                        arith.mulf(q32, y),
                        arith.mulf(z, math_d.fma(c(_C3_3A), zz, c(-_C3_3B))),
                        arith.mulf(q32, x),
                        arith.mulf(arith.mulf(c(_C3_1), z), c1),
                        arith.mulf(c(_C3_0), c2),
                    ]
                )
    return bv


def _mlir_subtile_min_sigma(
    mx: ir.Value,
    my: ir.Value,
    c0: ir.Value,
    c1: ir.Value,
    c2: ir.Value,
    c1_inv_c0: ir.Value,
    c1_inv_c2: ir.Value,
    x_min: ir.Value,
    x_max: ir.Value,
    y_min: ir.Value,
    y_max: ir.Value,
) -> ir.Value:
    """Exact minimum of ``0.5*(c0*dx^2 + c2*dy^2) + c1*dx*dy`` over ``[x_min,x_max]x[y_min,y_max]``."""
    f32 = ir.F32Type.get()
    c0_f = arith.constant(f32, 0.0)
    c05_f = arith.constant(f32, 0.5)

    inside = arith.andi(
        arith.andi(
            arith.cmpf(arith.CmpFPredicate.OGE, mx, x_min),
            arith.cmpf(arith.CmpFPredicate.OLE, mx, x_max),
        ),
        arith.andi(
            arith.cmpf(arith.CmpFPredicate.OGE, my, y_min),
            arith.cmpf(arith.CmpFPredicate.OLE, my, y_max),
        ),
    )
    if_in = scf.IfOp(inside, [f32], has_else=True)
    with ir.InsertionPoint(if_in.then_block):
        scf.yield_([c0_f])
    with ir.InsertionPoint(if_in.else_block):

        def _quad(dx_v: ir.Value, dy_v: ir.Value) -> ir.Value:
            diag = math_d.fma(c0, arith.mulf(dx_v, dx_v), arith.mulf(c2, arith.mulf(dy_v, dy_v)))
            return math_d.fma(c1, arith.mulf(dx_v, dy_v), arith.mulf(c05_f, diag))

        # Left edge x = x_min
        dx_l = arith.subf(mx, x_min)
        py_l = _fmin(y_max, _fmax(y_min, math_d.fma(c1_inv_c2, dx_l, my)))
        s_l = _quad(dx_l, arith.subf(my, py_l))

        # Right edge x = x_max
        dx_r = arith.subf(mx, x_max)
        py_r = _fmin(y_max, _fmax(y_min, math_d.fma(c1_inv_c2, dx_r, my)))
        s_r = _quad(dx_r, arith.subf(my, py_r))

        # Top edge y = y_min
        dy_t = arith.subf(my, y_min)
        px_t = _fmin(x_max, _fmax(x_min, math_d.fma(c1_inv_c0, dy_t, mx)))
        s_t = _quad(arith.subf(mx, px_t), dy_t)

        # Bottom edge y = y_max
        dy_b = arith.subf(my, y_max)
        px_b = _fmin(x_max, _fmax(x_min, math_d.fma(c1_inv_c0, dy_b, mx)))
        s_b = _quad(arith.subf(mx, px_b), dy_b)

        scf.yield_([_fmin(_fmin(s_l, s_r), _fmin(s_t, s_b))])
    return if_in.results[0]


def _mlir_reaches_rect(
    mx: ir.Value,
    my: ir.Value,
    c0: ir.Value,
    c1: ir.Value,
    c2: ir.Value,
    op: ir.Value,
    cx: ir.Value,
    cy: ir.Value,
    hx: float,
    hy: float,
) -> ir.Value:
    """Return ``i1``: False only if Gaussian cannot reach ``alpha >= ALPHA_THRESHOLD`` in rect."""
    f32 = ir.F32Type.get()
    i1 = ir.IntegerType.get_signless(1)
    c0_f = arith.constant(f32, 0.0)
    c1_f = arith.constant(f32, 1.0)
    c1_i1 = arith.constant(i1, 1)

    cc = arith.mulf(c0, c2)
    det = arith.subf(cc, arith.mulf(c1, c1))
    # Conservative culling already carries 2e-3 relative margin >> 1-ULP SFU approx error.
    inv = _ptx_rcp_approx(det)
    s2_num = math_d.fma(
        arith.constant(f32, float(2.0 * math.log(2.0))),
        _ptx_lg2_approx(arith.mulf(op, arith.constant(f32, float(1.0 / ALPHA_THRESHOLD)))),
        arith.constant(f32, float(2.0 * _CULL_SIGMA_ABS)),
    )
    s2_den = math_d.fma(arith.constant(f32, float(-_CULL_SIGMA_REL)), arith.mulf(cc, inv), c1_f)
    s2 = arith.mulf(s2_num, _ptx_rcp_approx(s2_den))
    s2_inv = arith.mulf(s2, inv)
    rx = math_d.fma(
        _ptx_sqrt_approx(arith.mulf(s2_inv, c2)),
        arith.constant(f32, float(1.0 + _CULL_EXTENT_REL)),
        arith.constant(f32, float(hx + _CULL_EXTENT_ABS)),
    )
    ry = math_d.fma(
        _ptx_sqrt_approx(arith.mulf(s2_inv, c0)),
        arith.constant(f32, float(1.0 + _CULL_EXTENT_REL)),
        arith.constant(f32, float(hy + _CULL_EXTENT_ABS)),
    )
    pos_def = arith.andi(
        arith.andi(
            arith.cmpf(arith.CmpFPredicate.OGT, c0, c0_f),
            arith.cmpf(arith.CmpFPredicate.OGT, det, c0_f),
        ),
        arith.cmpf(arith.CmpFPredicate.OLT, cc, arith.mulf(arith.constant(f32, _CULL_Q_MAX), det)),
    )
    out_box = arith.ori(
        arith.ori(
            arith.cmpf(arith.CmpFPredicate.OLT, s2, c0_f),
            arith.cmpf(arith.CmpFPredicate.OGT, _ptx_abs(arith.subf(mx, cx)), rx),
        ),
        arith.cmpf(arith.CmpFPredicate.OGT, _ptx_abs(arith.subf(my, cy)), ry),
    )
    miss = arith.ori(
        arith.cmpf(arith.CmpFPredicate.OLE, op, c0_f),
        arith.andi(pos_def, out_box),
    )
    return arith.xori(miss, c1_i1)


def _mlir_eval_pixel_step(
    alive: ir.Value,
    r: ir.Value,
    g: ir.Value,
    b: ir.Value,
    T: ir.Value,
    sig: ir.Value,
    op_k: ir.Value,
    load_rgb_fn,
    *,
    use_f16: bool = False,
) -> list[ir.Value]:
    """Evaluate one Gaussian contribution for one pixel; returns ``[alive, r, g, b, T]``."""
    f32 = ir.F32Type.get()
    c0_f = arith.constant(f32, 0.0)
    c1_f = arith.constant(f32, 1.0)
    c_neg20 = arith.constant(f32, -20.0)
    c_neg_log2e = arith.constant(f32, float(_NEG_LOG2E))
    c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
    c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
    c_t_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))

    ok = arith.andi(alive, arith.cmpf(arith.CmpFPredicate.OGE, sig, c0_f))
    e = arith.select(ok, _fmax(arith.mulf(sig, c_neg_log2e), c_neg20), c_neg20)
    ex = _ptx_ex2_approx_f16(e) if use_f16 else _ptx_ex2_approx(e)
    alpha = _fmin(arith.mulf(op_k, ex), c_max_alpha)
    hit = arith.andi(ok, arith.cmpf(arith.CmpFPredicate.OGE, alpha, c_alpha_thr))
    next_T = arith.mulf(T, arith.subf(c1_f, alpha))
    keep = arith.andi(hit, arith.cmpf(arith.CmpFPredicate.OGT, next_T, c_t_thr))
    nal = arith.select(hit, keep, alive)

    if_keep = scf.IfOp(keep, [f32] * 4, has_else=True)
    with ir.InsertionPoint(if_keep.then_block):
        vis = arith.mulf(alpha, T)
        cr, cg, cb = load_rgb_fn()
        scf.yield_(
            [
                math_d.fma(cr, vis, r),
                math_d.fma(cg, vis, g),
                math_d.fma(cb, vis, b),
                next_T,
            ]
        )
    with ir.InsertionPoint(if_keep.else_block):
        scf.yield_([r, g, b, T])
    return [nal, *list(if_keep.results)]


def _mlir_eval_pixel_pair(
    al0: ir.Value,
    r0: ir.Value,
    g0: ir.Value,
    b0: ir.Value,
    T0: ir.Value,
    sig0: ir.Value,
    al1: ir.Value,
    r1: ir.Value,
    g1: ir.Value,
    b1: ir.Value,
    T1: ir.Value,
    sig1: ir.Value,
    op_k: ir.Value,
    load_rgb_fn,
    *,
    use_f16x2: bool = True,
) -> list[ir.Value]:
    """Evaluate 2 pixels with 1 shared RGB decode (uses ``ex2.approx.f16x2`` for FP16 RGBT)."""
    f32 = ir.F32Type.get()
    c0_f = arith.constant(f32, 0.0)
    c1_f = arith.constant(f32, 1.0)
    c_neg20 = arith.constant(f32, -20.0)
    c_neg_log2e = arith.constant(f32, float(_NEG_LOG2E))
    c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
    c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
    c_t_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))

    ok0 = arith.andi(al0, arith.cmpf(arith.CmpFPredicate.OGE, sig0, c0_f))
    ok1 = arith.andi(al1, arith.cmpf(arith.CmpFPredicate.OGE, sig1, c0_f))
    e0 = arith.select(ok0, _fmax(arith.mulf(sig0, c_neg_log2e), c_neg20), c_neg20)
    e1 = arith.select(ok1, _fmax(arith.mulf(sig1, c_neg_log2e), c_neg20), c_neg20)
    if use_f16x2:
        ex0, ex1 = _ptx_ex2_approx_f16x2(e0, e1)
    else:
        ex0, ex1 = _ptx_ex2_approx(e0), _ptx_ex2_approx(e1)

    a0 = _fmin(arith.mulf(op_k, ex0), c_max_alpha)
    a1 = _fmin(arith.mulf(op_k, ex1), c_max_alpha)
    hit0 = arith.andi(ok0, arith.cmpf(arith.CmpFPredicate.OGE, a0, c_alpha_thr))
    hit1 = arith.andi(ok1, arith.cmpf(arith.CmpFPredicate.OGE, a1, c_alpha_thr))

    nT0 = arith.mulf(T0, arith.subf(c1_f, a0))
    nT1 = arith.mulf(T1, arith.subf(c1_f, a1))
    keep0 = arith.andi(hit0, arith.cmpf(arith.CmpFPredicate.OGT, nT0, c_t_thr))
    keep1 = arith.andi(hit1, arith.cmpf(arith.CmpFPredicate.OGT, nT1, c_t_thr))
    nal0 = arith.select(hit0, keep0, al0)
    nal1 = arith.select(hit1, keep1, al1)

    if_any = scf.IfOp(arith.ori(keep0, keep1), [f32] * 8, has_else=True)
    with ir.InsertionPoint(if_any.then_block):
        cr, cg, cb = load_rgb_fn()
        vis0 = arith.select(keep0, arith.mulf(a0, T0), c0_f)
        vis1 = arith.select(keep1, arith.mulf(a1, T1), c0_f)
        scf.yield_(
            [
                math_d.fma(cr, vis0, r0),
                math_d.fma(cg, vis0, g0),
                math_d.fma(cb, vis0, b0),
                arith.select(keep0, nT0, T0),
                math_d.fma(cr, vis1, r1),
                math_d.fma(cg, vis1, g1),
                math_d.fma(cb, vis1, b1),
                arith.select(keep1, nT1, T1),
            ]
        )
    with ir.InsertionPoint(if_any.else_block):
        scf.yield_([r0, g0, b0, T0, r1, g1, b1, T1])
    res = list(if_any.results)
    return [nal0, nal1, *res]


def _mlir_tile_range(
    off_ir: ir.Value,
    pc_ir: ir.Value | None,
    tile_id: ir.Value,
    num_tiles: int,
    n_isects: int,
    has_pair_count: bool,
) -> tuple[ir.Value, ir.Value]:
    """Load ``[start, end)`` intersection range for ``tile_id`` from tile offsets & pair_count."""
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    c0_i32 = arith.constant(i32, 0)
    c1_i32 = arith.constant(i32, 1)
    c_nt = arith.constant(i32, num_tiles)
    c_ni = arith.constant(i32, n_isects)

    start = memref_d.load(off_ir, [arith.index_cast(idx_ty, tile_id)])
    next_t = arith.addi(tile_id, c1_i32)
    is_last = arith.cmpi(arith.CmpIPredicate.sge, next_t, c_nt)
    clamped_next = arith.select(is_last, arith.constant(i32, num_tiles - 1), next_t)
    next_off = memref_d.load(off_ir, [arith.index_cast(idx_ty, clamped_next)])
    if has_pair_count:
        assert pc_ir is not None
        pc_raw = memref_d.load(pc_ir, [arith.constant(idx_ty, 0)])
        pc_pos = arith.select(arith.cmpi(arith.CmpIPredicate.slt, pc_raw, c0_i32), c0_i32, pc_raw)
        last_end = arith.select(arith.cmpi(arith.CmpIPredicate.sgt, pc_pos, c_ni), c_ni, pc_pos)
    else:
        last_end = c_ni
    end = arith.select(is_last, last_end, next_off)
    return start, end


# ---------------------------------------------------------------------------
# Operator 1: infer_proj_sh_pallas
# ---------------------------------------------------------------------------


def infer_proj_sh_pallas(
    means_planar: Array,
    qso_packed: Array,
    colors_packed: Array,
    viewmat: Array,
    K: Array,
    width: int,
    height: int,
    *,
    scene_sh_degree: int,
    eff_sh_degree: int,
    color_mode: int,
    eps2d: float = 0.3,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    sh_compressed: tuple[Array, Array] | None = None,
    return_aos: bool = False,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Zero-unpack fused projection + SH evaluation for GaussianInferenceScene."""
    n_gauss = int(qso_packed.shape[0])
    if n_gauss == 0:
        return (
            jnp.zeros((1, 0, 2), dtype=jnp.int32),
            jnp.zeros((1, 0, 2), dtype=jnp.float32),
            jnp.zeros((1, 0), dtype=jnp.float32),
            jnp.zeros((1, 0, 3), dtype=jnp.float32),
            jnp.zeros((1, 0), dtype=jnp.float32),
            jnp.zeros((1, 0, 8 if return_aos else 3), dtype=jnp.float32),
        )

    width_i = int(width)
    height_i = int(height)
    eps2d_f = float(eps2d)
    near_f = float(near_plane)
    far_f = float(far_plane)
    rclip_f = float(radius_clip)
    cmode = int(color_mode)
    write_aos = bool(return_aos)

    means_1d = means_planar.astype(jnp.float32).reshape(-1)
    qso_1d = qso_packed.astype(jnp.float16).reshape(-1)
    vm_1d = viewmat.astype(jnp.float32).reshape(-1)
    k_1d = K.astype(jnp.float32).reshape(-1)

    extra_in: list[Array] = []
    if cmode == 0:
        extra_in.append(colors_packed.astype(jnp.float16).reshape(-1))
        k_stride = 1
        eff_deg = -1
    elif cmode == 1:
        extra_in.append(colors_packed.astype(jnp.float32).reshape(-1))
        k_stride = (int(scene_sh_degree) + 1) ** 2
        eff_deg = min(int(eff_sh_degree), int(scene_sh_degree))
    elif cmode == 2:
        extra_in.append(colors_packed.astype(jnp.float16).reshape(-1))
        k_stride = 16
        eff_deg = min(int(eff_sh_degree), 3)
    elif cmode in (3, 4):
        if sh_compressed is None:
            raise ValueError(f"sh_compressed must be provided for color_mode={cmode}")
        packed_bits, decode_scales = sh_compressed
        extra_in.append(packed_bits.astype(jnp.uint32).reshape(-1))
        extra_in.append(decode_scales.astype(jnp.float16).reshape(-1))
        k_stride = 16
        eff_deg = min(int(eff_sh_degree), 3)
    elif cmode == 5:
        if sh_compressed is None:
            raise ValueError("sh_compressed must be provided for color_mode=5 (NVFP4)")
        packed_bits, decode_scales = sh_compressed
        extra_in.append(packed_bits.astype(jnp.uint32).reshape(-1))
        extra_in.append(decode_scales.astype(jnp.float32).reshape(-1))
        k_stride = 16
        eff_deg = min(int(eff_sh_degree), 3)
    else:
        raise ValueError(f"Unsupported color_mode={cmode}")

    n_in = 4 + len(extra_in)
    num_bases = (eff_deg + 1) * (eff_deg + 1) if cmode != 0 else 0
    block = 256
    use_bw_v8 = _is_blackwell()
    stream_hint = ".L1::evict_first.L2::256B"

    def kernel(*k_refs):
        in_refs = k_refs[:n_in]
        out_refs = k_refs[n_in:]
        bid_arg = mgpu_program_id(0)

        @plgpu.inline_mgpu(
            arg_types=(
                *((_REF_RO,) * n_in),
                *((_REF_WO,) * 6),
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run(ctx, *ir_args):
            del ctx
            means_ir, qso_ir, vm_ir, k_ir = ir_args[:4]
            color_irs = ir_args[4:n_in]
            rad_o, m2d_o, dep_o, con_o, opa_o, last_o = ir_args[n_in : n_in + 6]
            bid = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            i_i32 = arith.addi(arith.muli(bid, arith.constant(i32, block)), tid_i32)

            if_in = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, i_i32, arith.constant(i32, n_gauss))
            )
            with ir.InsertionPoint(if_in.then_block):
                c0_i1 = arith.constant(i1, 0)
                c0_i32 = arith.constant(i32, 0)
                c1_idx = arith.constant(idx_ty, 1)
                c2_idx = arith.constant(idx_ty, 2)
                c3_idx = arith.constant(idx_ty, 3)
                c0_f = arith.constant(f32, 0.0)
                c1_f = arith.constant(f32, 1.0)
                c2_f = arith.constant(f32, 2.0)
                cm2_f = arith.constant(f32, -2.0)

                i_idx = arith.index_cast(idx_ty, i_i32)
                i_i64 = arith.extsi(i64, i_i32)

                # Load single camera viewmat (L1 broadcast across warp)
                R00 = memref_d.load(vm_ir, [arith.constant(idx_ty, 0)])
                R01 = memref_d.load(vm_ir, [arith.constant(idx_ty, 1)])
                R02 = memref_d.load(vm_ir, [arith.constant(idx_ty, 2)])
                t0 = memref_d.load(vm_ir, [arith.constant(idx_ty, 3)])
                R10 = memref_d.load(vm_ir, [arith.constant(idx_ty, 4)])
                R11 = memref_d.load(vm_ir, [arith.constant(idx_ty, 5)])
                R12 = memref_d.load(vm_ir, [arith.constant(idx_ty, 6)])
                t1 = memref_d.load(vm_ir, [arith.constant(idx_ty, 7)])
                R20 = memref_d.load(vm_ir, [arith.constant(idx_ty, 8)])
                R21 = memref_d.load(vm_ir, [arith.constant(idx_ty, 9)])
                R22 = memref_d.load(vm_ir, [arith.constant(idx_ty, 10)])
                t2 = memref_d.load(vm_ir, [arith.constant(idx_ty, 11)])

                # Coalesced planar means read
                mx = memref_d.load(means_ir, [i_idx])
                my = memref_d.load(means_ir, [arith.addi(arith.constant(idx_ty, n_gauss), i_idx)])
                mz = memref_d.load(
                    means_ir, [arith.addi(arith.constant(idx_ty, 2 * n_gauss), i_idx)]
                )

                tz = math_d.fma(R20, mx, math_d.fma(R21, my, math_d.fma(R22, mz, t2)))
                valid_z = arith.andi(
                    arith.cmpf(arith.CmpFPredicate.OGT, tz, c0_f),
                    arith.andi(
                        arith.cmpf(arith.CmpFPredicate.OGE, tz, arith.constant(f32, near_f)),
                        arith.cmpf(arith.CmpFPredicate.OLE, tz, arith.constant(f32, far_f)),
                    ),
                )

                proj_tys = [i1, i32, i32, f32, f32, f32, f32, f32, f32]
                if_vz = scf.IfOp(valid_z, proj_tys, has_else=True)
                with ir.InsertionPoint(if_vz.then_block):
                    # 128-bit streaming load of 8 f16s: [qw, qx, qy, qz, sx, sy, sz, opac]
                    qb_i64 = arith.muli(i_i64, arith.constant(i64, 8))
                    qw0, qw1, qw2, qw3 = _ptx_ld_global_v4_f16_as_i32(
                        qso_ir, qb_i64, cache_hint=stream_hint
                    )
                    opac_v = _ptx_half2_get(qw3, True)
                    ok_op = arith.cmpf(
                        arith.CmpFPredicate.OGE, opac_v, arith.constant(f32, float(ALPHA_THRESHOLD))
                    )

                    inner_tys = [i1, i32, i32, f32, f32, f32, f32, f32]
                    if_op = scf.IfOp(ok_op, inner_tys, has_else=True)
                    with ir.InsertionPoint(if_op.then_block):
                        tx = math_d.fma(R00, mx, math_d.fma(R01, my, math_d.fma(R02, mz, t0)))
                        ty = math_d.fma(R10, mx, math_d.fma(R11, my, math_d.fma(R12, mz, t1)))

                        qw = _ptx_half2_get(qw0, False)
                        qx = _ptx_half2_get(qw0, True)
                        qy = _ptx_half2_get(qw1, False)
                        qz = _ptx_half2_get(qw1, True)
                        sx = _ptx_half2_get(qw2, False)
                        sy = _ptx_half2_get(qw2, True)
                        sz = _ptx_half2_get(qw3, False)

                        q_n2 = math_d.fma(
                            qw, qw, math_d.fma(qx, qx, math_d.fma(qy, qy, arith.mulf(qz, qz)))
                        )
                        q_inv = _ptx_rsqrt_approx(_fmax(q_n2, arith.constant(f32, 1e-12)))
                        w = arith.mulf(qw, q_inv)
                        x = arith.mulf(qx, q_inv)
                        y = arith.mulf(qy, q_inv)
                        z = arith.mulf(qz, q_inv)

                        xx, yy, zz = arith.mulf(x, x), arith.mulf(y, y), arith.mulf(z, z)
                        xy, xz, yz = arith.mulf(x, y), arith.mulf(x, z), arith.mulf(y, z)
                        wx, wy, wz = arith.mulf(w, x), arith.mulf(w, y), arith.mulf(w, z)

                        m00 = arith.mulf(math_d.fma(cm2_f, arith.addf(yy, zz), c1_f), sx)
                        m01 = arith.mulf(arith.mulf(c2_f, arith.subf(xy, wz)), sy)
                        m02 = arith.mulf(arith.mulf(c2_f, arith.addf(xz, wy)), sz)
                        m10 = arith.mulf(arith.mulf(c2_f, arith.addf(xy, wz)), sx)
                        m11 = arith.mulf(math_d.fma(cm2_f, arith.addf(xx, zz), c1_f), sy)
                        m12 = arith.mulf(arith.mulf(c2_f, arith.subf(yz, wx)), sz)
                        m20 = arith.mulf(arith.mulf(c2_f, arith.subf(xz, wy)), sx)
                        m21 = arith.mulf(arith.mulf(c2_f, arith.addf(yz, wx)), sy)
                        m22 = arith.mulf(math_d.fma(cm2_f, arith.addf(xx, yy), c1_f), sz)

                        s00 = math_d.fma(m00, m00, math_d.fma(m01, m01, arith.mulf(m02, m02)))
                        s01 = math_d.fma(m00, m10, math_d.fma(m01, m11, arith.mulf(m02, m12)))
                        s02 = math_d.fma(m00, m20, math_d.fma(m01, m21, arith.mulf(m02, m22)))
                        s11 = math_d.fma(m10, m10, math_d.fma(m11, m11, arith.mulf(m12, m12)))
                        s12 = math_d.fma(m10, m20, math_d.fma(m11, m21, arith.mulf(m12, m22)))
                        s22 = math_d.fma(m20, m20, math_d.fma(m21, m21, arith.mulf(m22, m22)))

                        a00 = math_d.fma(R00, s00, math_d.fma(R01, s01, arith.mulf(R02, s02)))
                        a01 = math_d.fma(R00, s01, math_d.fma(R01, s11, arith.mulf(R02, s12)))
                        a02 = math_d.fma(R00, s02, math_d.fma(R01, s12, arith.mulf(R02, s22)))
                        a10 = math_d.fma(R10, s00, math_d.fma(R11, s01, arith.mulf(R12, s02)))
                        a11 = math_d.fma(R10, s01, math_d.fma(R11, s11, arith.mulf(R12, s12)))
                        a12 = math_d.fma(R10, s02, math_d.fma(R11, s12, arith.mulf(R12, s22)))
                        a20 = math_d.fma(R20, s00, math_d.fma(R21, s01, arith.mulf(R22, s02)))
                        a21 = math_d.fma(R20, s01, math_d.fma(R21, s11, arith.mulf(R22, s12)))
                        a22 = math_d.fma(R20, s02, math_d.fma(R21, s12, arith.mulf(R22, s22)))

                        cc00 = math_d.fma(a00, R00, math_d.fma(a01, R01, arith.mulf(a02, R02)))
                        cc01 = math_d.fma(a00, R10, math_d.fma(a01, R11, arith.mulf(a02, R12)))
                        cc02 = math_d.fma(a00, R20, math_d.fma(a01, R21, arith.mulf(a02, R22)))
                        cc11 = math_d.fma(a10, R10, math_d.fma(a11, R11, arith.mulf(a12, R12)))
                        cc12 = math_d.fma(a10, R20, math_d.fma(a11, R21, arith.mulf(a12, R22)))
                        cc22 = math_d.fma(a20, R20, math_d.fma(a21, R21, arith.mulf(a22, R22)))

                        fx = memref_d.load(k_ir, [arith.constant(idx_ty, 0)])
                        fy = memref_d.load(k_ir, [arith.constant(idx_ty, 4)])
                        cx = memref_d.load(k_ir, [arith.constant(idx_ty, 2)])
                        cy = memref_d.load(k_ir, [arith.constant(idx_ty, 5)])

                        c_eps_tz = arith.constant(f32, 1e-8)
                        safe_tz = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, _ptx_abs(tz), c_eps_tz),
                            tz,
                            c_eps_tz,
                        )
                        rz = arith.divf(c1_f, safe_tz)
                        rz2 = arith.mulf(rz, rz)
                        wf = arith.constant(f32, float(width_i))
                        hf = arith.constant(f32, float(height_i))
                        inv_fx = arith.divf(c1_f, fx)
                        inv_fy = arith.divf(c1_f, fy)
                        tan_fovx = arith.mulf(arith.constant(f32, 0.5 * width_i), inv_fx)
                        tan_fovy = arith.mulf(arith.constant(f32, 0.5 * height_i), inv_fy)
                        c03_f = arith.constant(f32, 0.3)
                        lim_xp = math_d.fma(c03_f, tan_fovx, arith.mulf(arith.subf(wf, cx), inv_fx))
                        lim_xn = math_d.fma(c03_f, tan_fovx, arith.mulf(cx, inv_fx))
                        lim_yp = math_d.fma(c03_f, tan_fovy, arith.mulf(arith.subf(hf, cy), inv_fy))
                        lim_yn = math_d.fma(c03_f, tan_fovy, arith.mulf(cy, inv_fy))
                        rx_r = arith.mulf(tx, rz)
                        ry_r = arith.mulf(ty, rz)
                        tx_c = arith.mulf(tz, _fmin(_fmax(rx_r, arith.negf(lim_xn)), lim_xp))
                        ty_c = arith.mulf(tz, _fmin(_fmax(ry_r, arith.negf(lim_yn)), lim_yp))

                        u2d = math_d.fma(fx, rx_r, cx)
                        v2d = math_d.fma(fy, ry_r, cy)
                        j00 = arith.mulf(fx, rz)
                        j02 = arith.negf(arith.mulf(arith.mulf(fx, tx_c), rz2))
                        j11 = arith.mulf(fy, rz)
                        j12 = arith.negf(arith.mulf(arith.mulf(fy, ty_c), rz2))

                        b00 = math_d.fma(j00, cc00, arith.mulf(j02, cc02))
                        b01 = math_d.fma(j00, cc01, arith.mulf(j02, cc12))
                        b02 = math_d.fma(j00, cc02, arith.mulf(j02, cc22))
                        b11 = math_d.fma(j11, cc11, arith.mulf(j12, cc12))
                        b12 = math_d.fma(j11, cc12, arith.mulf(j12, cc22))

                        c_eps2d = arith.constant(f32, eps2d_f)
                        c00 = arith.addf(math_d.fma(b00, j00, arith.mulf(b02, j02)), c_eps2d)
                        c01 = math_d.fma(b01, j11, arith.mulf(b02, j12))
                        c11 = arith.addf(math_d.fma(b11, j11, arith.mulf(b12, j12)), c_eps2d)
                        det_blur = math_d.fma(c00, c11, arith.negf(arith.mulf(c01, c01)))

                        det_tys = [i1, i32, i32, f32, f32, f32]
                        if_det = scf.IfOp(
                            arith.cmpf(arith.CmpFPredicate.OGT, det_blur, c0_f),
                            det_tys,
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_det.then_block):
                            log_arg = _fmax(
                                arith.mulf(
                                    opac_v, arith.constant(f32, float(1.0 / ALPHA_THRESHOLD))
                                ),
                                c1_f,
                            )
                            ext = _fmin(
                                arith.constant(f32, float(GAUSSIAN_EXTEND)),
                                math_d.sqrt(_fmax(arith.mulf(c2_f, math_d.log(log_arg)), c0_f)),
                            )
                            rxf = math_d.ceil(arith.mulf(ext, math_d.sqrt(_fmax(c00, c0_f))))
                            ryf = math_d.ceil(arith.mulf(ext, math_d.sqrt(_fmax(c11, c0_f))))
                            c_rc = arith.constant(f32, rclip_f)
                            in_frustum = arith.andi(
                                arith.ori(
                                    arith.cmpf(arith.CmpFPredicate.OGT, rxf, c_rc),
                                    arith.cmpf(arith.CmpFPredicate.OGT, ryf, c_rc),
                                ),
                                arith.andi(
                                    arith.andi(
                                        arith.cmpf(
                                            arith.CmpFPredicate.OGT, arith.addf(u2d, rxf), c0_f
                                        ),
                                        arith.cmpf(
                                            arith.CmpFPredicate.OLT, arith.subf(u2d, rxf), wf
                                        ),
                                    ),
                                    arith.andi(
                                        arith.cmpf(
                                            arith.CmpFPredicate.OGT, arith.addf(v2d, ryf), c0_f
                                        ),
                                        arith.cmpf(
                                            arith.CmpFPredicate.OLT, arith.subf(v2d, ryf), hf
                                        ),
                                    ),
                                ),
                            )
                            inv_det = arith.divf(c1_f, det_blur)
                            con0 = arith.mulf(c11, inv_det)
                            con1 = arith.mulf(arith.negf(c01), inv_det)
                            con2 = arith.mulf(c00, inv_det)
                            rx_i = arith.fptosi(i32, rxf)
                            ry_i = arith.fptosi(i32, ryf)
                            scf.yield_([in_frustum, rx_i, ry_i, con0, con1, con2])
                        with ir.InsertionPoint(if_det.else_block):
                            scf.yield_([c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f])

                        d_res = list(if_det.results)
                        scf.yield_(
                            [d_res[0], d_res[1], d_res[2], u2d, v2d, d_res[3], d_res[4], d_res[5]]
                        )
                    with ir.InsertionPoint(if_op.else_block):
                        scf.yield_([c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f])

                    scf.yield_([*list(if_op.results), opac_v])
                with ir.InsertionPoint(if_vz.else_block):
                    scf.yield_([c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f])

                valid, rx_i, ry_i, u2d, v2d, con0, con1, con2, opac = list(if_vz.results)
                i2 = arith.muli(i_idx, c2_idx)
                i3 = arith.muli(i_idx, c3_idx)

                if_st = scf.IfOp(valid, [], has_else=True)
                with ir.InsertionPoint(if_st.else_block):
                    memref_d.store(c0_i32, rad_o, [i2])
                    memref_d.store(c0_i32, rad_o, [arith.addi(i2, c1_idx)])
                    memref_d.store(c0_f, m2d_o, [i2])
                    memref_d.store(c0_f, m2d_o, [arith.addi(i2, c1_idx)])
                    memref_d.store(c0_f, dep_o, [i_idx])
                    memref_d.store(c0_f, con_o, [i3])
                    memref_d.store(c0_f, con_o, [arith.addi(i3, c1_idx)])
                    memref_d.store(c0_f, con_o, [arith.addi(i3, c2_idx)])
                    memref_d.store(c0_f, opa_o, [i_idx])
                    if write_aos:
                        aos_base = arith.muli(i_i64, arith.constant(i64, 8))
                        if use_bw_v8:
                            _ptx_st_global_cs_v8_f32(
                                c0_f, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f, last_o, aos_base
                            )
                        else:
                            _ptx_st_global_v4_f32(c0_f, c0_f, c0_f, c0_f, last_o, aos_base)
                            _ptx_st_global_v4_f32(
                                c0_f,
                                c0_f,
                                c0_f,
                                c0_f,
                                last_o,
                                arith.addi(aos_base, arith.constant(i64, 4)),
                            )
                    else:
                        memref_d.store(c0_f, last_o, [i3])
                        memref_d.store(c0_f, last_o, [arith.addi(i3, c1_idx)])
                        memref_d.store(c0_f, last_o, [arith.addi(i3, c2_idx)])
                    scf.yield_([])

                with ir.InsertionPoint(if_st.then_block):
                    memref_d.store(rx_i, rad_o, [i2])
                    memref_d.store(ry_i, rad_o, [arith.addi(i2, c1_idx)])
                    memref_d.store(u2d, m2d_o, [i2])
                    memref_d.store(v2d, m2d_o, [arith.addi(i2, c1_idx)])
                    memref_d.store(tz, dep_o, [i_idx])
                    memref_d.store(con0, con_o, [i3])
                    memref_d.store(con1, con_o, [arith.addi(i3, c1_idx)])
                    memref_d.store(con2, con_o, [arith.addi(i3, c2_idx)])
                    memref_d.store(opac, opa_o, [i_idx])

                    # Color / SH evaluation only for visible Gaussians
                    if cmode == 0:
                        c_f16_ir = color_irs[0]
                        cw0, cw1 = _ptx_ld_global_v2_f16_as_i32(
                            c_f16_ir, arith.muli(i_i64, arith.constant(i64, 4))
                        )
                        rgb_r = _ptx_half2_get(cw0, False)
                        rgb_g = _ptx_half2_get(cw0, True)
                        rgb_b = _ptx_half2_get(cw1, False)
                    else:
                        bv = _mlir_eval_sh_bases_0_to_3(
                            mx,
                            my,
                            mz,
                            R00,
                            R01,
                            R02,
                            t0,
                            R10,
                            R11,
                            R12,
                            t1,
                            R20,
                            R21,
                            R22,
                            t2,
                            eff_deg,
                        )
                        c05_f = arith.constant(f32, 0.5)
                        if cmode == 1:
                            c_f32_ir = color_irs[0]
                            base_c = arith.muli(i_idx, arith.constant(idx_ty, k_stride * 3))
                            r_acc, g_acc, b_acc = c05_f, c05_f, c05_f
                            for k in range(num_bases):
                                bk = bv[k]
                                o0 = (
                                    base_c
                                    if k == 0
                                    else arith.addi(base_c, arith.constant(idx_ty, k * 3))
                                )
                                r_acc = math_d.fma(bk, memref_d.load(c_f32_ir, [o0]), r_acc)
                                g_acc = math_d.fma(
                                    bk, memref_d.load(c_f32_ir, [arith.addi(o0, c1_idx)]), g_acc
                                )
                                b_acc = math_d.fma(
                                    bk, memref_d.load(c_f32_ir, [arith.addi(o0, c2_idx)]), b_acc
                                )
                            rgb_r = _fmax(r_acc, c0_f)
                            rgb_g = _fmax(g_acc, c0_f)
                            rgb_b = _fmax(b_acc, c0_f)
                        elif cmode == 2:
                            c_f16_ir = color_irs[0]
                            base_c64 = arith.muli(i_i64, arith.constant(i64, 48))
                            n_elems = 3 * num_bases
                            vals: list[ir.Value] = []
                            off = 0
                            while off + 8 <= n_elems:
                                o64 = (
                                    base_c64
                                    if off == 0
                                    else arith.addi(base_c64, arith.constant(i64, off))
                                )
                                v0, v1, v2, v3 = _ptx_ld_global_v4_f16_as_i32(c_f16_ir, o64)
                                for wv in (v0, v1, v2, v3):
                                    vals.append(_ptx_half2_get(wv, False))
                                    vals.append(_ptx_half2_get(wv, True))
                                off += 8
                            if off < n_elems:
                                o64 = (
                                    base_c64
                                    if off == 0
                                    else arith.addi(base_c64, arith.constant(i64, off))
                                )
                                v0, v1 = _ptx_ld_global_v2_f16_as_i32(c_f16_ir, o64)
                                for wv in (v0, v1):
                                    vals.append(_ptx_half2_get(wv, False))
                                    vals.append(_ptx_half2_get(wv, True))
                            r_acc, g_acc, b_acc = c05_f, c05_f, c05_f
                            for k in range(num_bases):
                                bk = bv[k]
                                r_acc = math_d.fma(bk, vals[k * 3], r_acc)
                                g_acc = math_d.fma(bk, vals[k * 3 + 1], g_acc)
                                b_acc = math_d.fma(bk, vals[k * 3 + 2], b_acc)
                            rgb_r = _fmax(r_acc, c0_f)
                            rgb_g = _fmax(g_acc, c0_f)
                            rgb_b = _fmax(b_acc, c0_f)
                        elif cmode == 3:
                            # In-register PACKED_32B YCoCg SH3 decode & eval (32B/Gaussian)
                            p_u32_ir, d_sc_ir = color_irs[0], color_irs[1]
                            base0_64 = arith.muli(i_i64, arith.constant(i64, 4))
                            base1_64 = arith.muli(
                                arith.addi(i_i64, arith.constant(i64, n_gauss)),
                                arith.constant(i64, 4),
                            )
                            if num_bases > 1:
                                b0, b1, b2, b3 = _ptx_ld_global_v4_i32(
                                    p_u32_ir, base0_64, cache_hint=stream_hint
                                )
                                b4, b5, b6, b7 = _ptx_ld_global_v4_i32(
                                    p_u32_ir, base1_64, cache_hint=stream_hint
                                )
                            else:
                                b0 = memref_d.load(p_u32_ir, [arith.index_cast(idx_ty, base0_64)])
                                b4 = memref_d.load(p_u32_ir, [arith.index_cast(idx_ty, base1_64)])
                                b1 = b2 = b3 = b5 = b6 = b7 = c0_i32

                            acc_y = _ptx_half2_get(arith.andi(b0, arith.constant(i32, 0xFFFF)))
                            acc_co = _ptx_half2_get(
                                arith.andi(
                                    arith.shrui(b0, arith.constant(i32, 15)),
                                    arith.constant(i32, 0xFFFE),
                                )
                            )
                            cg_bits = arith.ori(
                                arith.andi(
                                    arith.shrui(b0, arith.constant(i32, 16)),
                                    arith.constant(i32, 0x8000),
                                ),
                                arith.andi(
                                    arith.shrui(b4, arith.constant(i32, 15)),
                                    arith.constant(i32, 0x7FFE),
                                ),
                            )
                            acc_cg = _ptx_half2_get(cg_bits)

                            if num_bases > 1:
                                c_0x3f = arith.constant(i32, 0x3F)
                                c_0xf = arith.constant(i32, 0xF)
                                c_0xff = arith.constant(i32, 0xFF)

                                def _ld_sc(s_idx: int) -> ir.Value:
                                    return arith.extf(
                                        f32, memref_d.load(d_sc_ir, [arith.constant(idx_ty, s_idx)])
                                    )

                                # k = 1
                                k1_raw = arith.ori(
                                    arith.shrui(b4, arith.constant(i32, 30)),
                                    arith.shli(b5, arith.constant(i32, 2)),
                                )
                                uy1 = arith.andi(k1_raw, c_0x3f)
                                uco1 = arith.andi(
                                    arith.shrui(k1_raw, arith.constant(i32, 6)), c_0xf
                                )
                                ucg1 = arith.andi(
                                    arith.shrui(k1_raw, arith.constant(i32, 10)), c_0xf
                                )
                                bv1 = bv[1]
                                acc_y = math_d.fma(
                                    bv1,
                                    _mlir_decode_ho_u(
                                        uy1, _ld_sc(1), 4.0, 1.0 / 124.0, -32.0 / 31.0
                                    ),
                                    acc_y,
                                )
                                acc_co = math_d.fma(
                                    bv1,
                                    _mlir_decode_ho_u(
                                        uco1, _ld_sc(17), 16.0, 1.0 / 112.0, -8.0 / 7.0
                                    ),
                                    acc_co,
                                )
                                acc_cg = math_d.fma(
                                    bv1,
                                    _mlir_decode_ho_u(
                                        ucg1, _ld_sc(33), 16.0, 1.0 / 112.0, -8.0 / 7.0
                                    ),
                                    acc_cg,
                                )

                                # k = 2 .. num_bases - 1
                                cocg_words = (b1, b2, b3, b4)
                                y_words = (b5, b6, b7, c0_i32)
                                for j in range(num_bases - 2):
                                    k_idx = j + 2
                                    w_cc = cocg_words[j // 4]
                                    sh_cc = (j % 4) * 8
                                    byte_v = arith.andi(
                                        w_cc
                                        if sh_cc == 0
                                        else arith.shrui(w_cc, arith.constant(i32, sh_cc)),
                                        c_0xff,
                                    )
                                    uco = arith.shrui(byte_v, arith.constant(i32, 4))
                                    ucg = arith.andi(byte_v, c_0xf)

                                    bit_off = 12 + j * 6
                                    wi = bit_off // 32
                                    sh = bit_off % 32
                                    w_cur = y_words[wi]
                                    w_nxt = y_words[wi + 1]
                                    if sh == 0:
                                        uy = arith.andi(w_cur, c_0x3f)
                                    elif sh <= 26:
                                        uy = arith.andi(
                                            arith.shrui(w_cur, arith.constant(i32, sh)), c_0x3f
                                        )
                                    else:
                                        uy = arith.andi(
                                            arith.ori(
                                                arith.shrui(w_cur, arith.constant(i32, sh)),
                                                arith.shli(w_nxt, arith.constant(i32, 32 - sh)),
                                            ),
                                            c_0x3f,
                                        )
                                    bvk = bv[k_idx]
                                    acc_y = math_d.fma(
                                        bvk,
                                        _mlir_decode_ho_u(
                                            uy, _ld_sc(k_idx), 4.0, 1.0 / 124.0, -32.0 / 31.0
                                        ),
                                        acc_y,
                                    )
                                    acc_co = math_d.fma(
                                        bvk,
                                        _mlir_decode_ho_u(
                                            uco, _ld_sc(16 + k_idx), 16.0, 1.0 / 112.0, -8.0 / 7.0
                                        ),
                                        acc_co,
                                    )
                                    acc_cg = math_d.fma(
                                        bvk,
                                        _mlir_decode_ho_u(
                                            ucg, _ld_sc(32 + k_idx), 16.0, 1.0 / 112.0, -8.0 / 7.0
                                        ),
                                        acc_cg,
                                    )

                            y_sub_cg = arith.subf(acc_y, acc_cg)
                            rgb_r = _fmax(arith.addf(y_sub_cg, acc_co), c0_f)
                            rgb_g = _fmax(arith.addf(acc_y, acc_cg), c0_f)
                            rgb_b = _fmax(arith.subf(y_sub_cg, acc_co), c0_f)
                        elif cmode == 4:
                            # In-register PACKED_16B Y-only SH3 decode & eval (16B/Gaussian)
                            p_u32_ir, d_sc_ir = color_irs[0], color_irs[1]
                            base0_64 = arith.muli(i_i64, arith.constant(i64, 4))
                            if num_bases > 1:
                                b0, b1, b2, b3 = _ptx_ld_global_v4_i32(
                                    p_u32_ir, base0_64, cache_hint=stream_hint
                                )
                            else:
                                b0_idx = arith.index_cast(idx_ty, base0_64)
                                b0 = memref_d.load(p_u32_ir, [b0_idx])
                                b1 = memref_d.load(p_u32_ir, [arith.addi(b0_idx, c1_idx)])
                                b2 = b3 = c0_i32

                            c_0x3f = arith.constant(i32, 0x3F)
                            c_0x7ff = arith.constant(i32, 0x7FF)
                            c_5 = arith.constant(i32, 5)
                            acc_y = _ptx_half2_get(arith.andi(b0, arith.constant(i32, 0xFFFF)))
                            acc_co = _ptx_half2_get(
                                arith.shli(
                                    arith.andi(arith.shrui(b0, arith.constant(i32, 16)), c_0x7ff),
                                    c_5,
                                )
                            )
                            cg11 = arith.ori(
                                arith.shrui(b0, arith.constant(i32, 27)),
                                arith.shli(arith.andi(b1, c_0x3f), c_5),
                            )
                            acc_cg = _ptx_half2_get(arith.shli(arith.andi(cg11, c_0x7ff), c_5))

                            if num_bases > 1:
                                c_6 = arith.constant(i32, 6)
                                c_26 = arith.constant(i32, 26)
                                s0 = arith.ori(arith.shrui(b1, c_6), arith.shli(b2, c_26))
                                s1 = arith.ori(arith.shrui(b2, c_6), arith.shli(b3, c_26))
                                s2 = arith.shrui(b3, c_6)
                                s_words = (s0, s1, s2, c0_i32)
                                for j in range(num_bases - 1):
                                    k_idx = j + 1
                                    bit_off = j * 6
                                    wi = bit_off // 32
                                    sh = bit_off % 32
                                    w_cur = s_words[wi]
                                    w_nxt = s_words[wi + 1]
                                    if sh == 0:
                                        uy = arith.andi(w_cur, c_0x3f)
                                    elif sh <= 26:
                                        uy = arith.andi(
                                            arith.shrui(w_cur, arith.constant(i32, sh)), c_0x3f
                                        )
                                    else:
                                        uy = arith.andi(
                                            arith.ori(
                                                arith.shrui(w_cur, arith.constant(i32, sh)),
                                                arith.shli(w_nxt, arith.constant(i32, 32 - sh)),
                                            ),
                                            c_0x3f,
                                        )
                                    sc_k = arith.extf(
                                        f32, memref_d.load(d_sc_ir, [arith.constant(idx_ty, k_idx)])
                                    )
                                    acc_y = math_d.fma(
                                        bv[k_idx],
                                        _mlir_decode_ho_u(uy, sc_k, 4.0, 1.0 / 124.0, -32.0 / 31.0),
                                        acc_y,
                                    )

                            y_sub_cg = arith.subf(acc_y, acc_cg)
                            rgb_r = _fmax(arith.addf(y_sub_cg, acc_co), c0_f)
                            rgb_g = _fmax(arith.addf(acc_y, acc_cg), c0_f)
                            rgb_b = _fmax(arith.subf(y_sub_cg, acc_co), c0_f)
                        else:
                            # Native 32 B/GS Blackwell NVFP4 SH3 decode & eval (color_mode == 5):
                            # Single 256-bit v8 load + hardware e4m3x2/e2m1x2 + fma.rn.f16x2!
                            p_u32_ir, s_dec_ir = color_irs[0], color_irs[1]
                            base8_64 = arith.shli(i_i64, arith.constant(i64, 3))
                            if num_bases == 1:
                                w0, w1 = _ptx_ld_global_v2_i32(p_u32_ir, base8_64)
                                sh0_r = _ptx_half2_get(w0, False)
                                sh0_g = _ptx_half2_get(w0, True)
                                sh0_b = _ptx_half2_get(w1, False)
                                rgb_r = _fmax(math_d.fma(bv[0], sh0_r, c05_f), c0_f)
                                rgb_g = _fmax(math_d.fma(bv[0], sh0_g, c05_f), c0_f)
                                rgb_b = _fmax(math_d.fma(bv[0], sh0_b, c05_f), c0_f)
                            else:
                                if use_bw_v8:
                                    w0, w1, w2, w3, w4, w5, w6, w7 = _ptx_ld_global_v8_i32(
                                        p_u32_ir, base8_64, cache_hint=stream_hint
                                    )
                                else:
                                    w0, w1, w2, w3 = _ptx_ld_global_v4_i32(
                                        p_u32_ir, base8_64, cache_hint=stream_hint
                                    )
                                    w4, w5, w6, w7 = _ptx_ld_global_v4_i32(
                                        p_u32_ir,
                                        arith.addi(base8_64, arith.constant(i64, 4)),
                                        cache_hint=stream_hint,
                                    )

                                sh0_r = _ptx_half2_get(w0, False)
                                sh0_g = _ptx_half2_get(w0, True)
                                sh0_b = _ptx_half2_get(w1, False)

                                s_dec = memref_d.load(s_dec_ir, [arith.constant(idx_ty, 0)])
                                srg_h2 = _ptx_cvt_f16x2_e4m3x2_from_u32(w1, high_half=True)
                                sc_r = arith.mulf(_ptx_half2_get(srg_h2, False), s_dec)
                                sc_g = arith.mulf(_ptx_half2_get(srg_h2, True), s_dec)
                                sc_b = arith.mulf(_ptx_cvt_f32_e4m3_byte0(w2), s_dec)

                                n_pairs = min((num_bases) // 2, 7)  # deg 1->2, deg 2->4, deg 3->7
                                r_locs = (
                                    (w2, 1),
                                    (w2, 2),
                                    (w2, 3),
                                    (w3, 0),
                                    (w3, 1),
                                    (w3, 2),
                                    (w3, 3),
                                )
                                g_locs = (
                                    (w4, 0),
                                    (w4, 1),
                                    (w4, 2),
                                    (w4, 3),
                                    (w5, 0),
                                    (w5, 1),
                                    (w5, 2),
                                )
                                b_locs = (
                                    (w6, 0),
                                    (w6, 1),
                                    (w6, 2),
                                    (w6, 3),
                                    (w7, 0),
                                    (w7, 1),
                                    (w7, 2),
                                )

                                if use_bw_v8:
                                    bp = [
                                        _ptx_half2_pack(
                                            bv[2 * p + 1],
                                            bv[2 * p + 2] if (2 * p + 2) < num_bases else c0_f,
                                        )
                                        for p in range(n_pairs)
                                    ]
                                    acc_r = c0_i32
                                    acc_g = c0_i32
                                    acc_b = c0_i32
                                    for p in range(n_pairs):
                                        rw, rb = r_locs[p]
                                        gw, gb = g_locs[p]
                                        bw, bb = b_locs[p]
                                        bp_p = bp[p]
                                        acc_r = _ptx_nvfp4_fma_byte(acc_r, rw, rb, bp_p)
                                        acc_g = _ptx_nvfp4_fma_byte(acc_g, gw, gb, bp_p)
                                        acc_b = _ptx_nvfp4_fma_byte(acc_b, bw, bb, bp_p)
                                    sum_r = _ptx_half2_sum_f32(acc_r)
                                    sum_g = _ptx_half2_sum_f32(acc_g)
                                    sum_b = _ptx_half2_sum_f32(acc_b)
                                    if num_bases == 16:
                                        rg15_h2 = _ptx_cvt_f16x2_e2m1x2_byte(w5, 3)
                                        b15_h2 = _ptx_cvt_f16x2_e2m1x2_byte(w7, 3)
                                        bv15 = bv[15]
                                        sum_r = math_d.fma(
                                            bv15, _ptx_half2_get(rg15_h2, False), sum_r
                                        )
                                        sum_g = math_d.fma(
                                            bv15, _ptx_half2_get(rg15_h2, True), sum_g
                                        )
                                        sum_b = math_d.fma(
                                            bv15, _ptx_half2_get(b15_h2, False), sum_b
                                        )
                                else:
                                    # Hopper sm_90a fallback: portable bit-exact E2M1 decode
                                    c_0xf = arith.constant(i32, 0xF)
                                    c_4_i32 = arith.constant(i32, 4)

                                    def _accum_ch_hopper(locs):
                                        acc_f = c0_f
                                        for p in range(n_pairs):
                                            w_p, b_idx = locs[p]
                                            sh_lo = b_idx * 8
                                            nib_lo = arith.andi(
                                                w_p
                                                if sh_lo == 0
                                                else arith.shrui(w_p, arith.constant(i32, sh_lo)),
                                                c_0xf,
                                            )
                                            acc_f = math_d.fma(
                                                bv[2 * p + 1],
                                                _mlir_decode_e2m1_nibble_f32(nib_lo),
                                                acc_f,
                                            )
                                            if (2 * p + 2) < num_bases:
                                                nib_hi = arith.andi(
                                                    arith.shrui(
                                                        w_p, arith.constant(i32, sh_lo + 4)
                                                    ),
                                                    c_0xf,
                                                )
                                                acc_f = math_d.fma(
                                                    bv[2 * p + 2],
                                                    _mlir_decode_e2m1_nibble_f32(nib_hi),
                                                    acc_f,
                                                )
                                        return acc_f

                                    sum_r = _accum_ch_hopper(r_locs)
                                    sum_g = _accum_ch_hopper(g_locs)
                                    sum_b = _accum_ch_hopper(b_locs)
                                    if num_bases == 16:
                                        rg15_b = arith.shrui(w5, arith.constant(i32, 24))
                                        b15_b = arith.shrui(w7, arith.constant(i32, 24))
                                        bv15 = bv[15]
                                        sum_r = math_d.fma(
                                            bv15,
                                            _mlir_decode_e2m1_nibble_f32(arith.andi(rg15_b, c_0xf)),
                                            sum_r,
                                        )
                                        sum_g = math_d.fma(
                                            bv15,
                                            _mlir_decode_e2m1_nibble_f32(
                                                arith.andi(arith.shrui(rg15_b, c_4_i32), c_0xf)
                                            ),
                                            sum_g,
                                        )
                                        sum_b = math_d.fma(
                                            bv15,
                                            _mlir_decode_e2m1_nibble_f32(arith.andi(b15_b, c_0xf)),
                                            sum_b,
                                        )

                                rgb_r = _fmax(
                                    math_d.fma(sc_r, sum_r, math_d.fma(bv[0], sh0_r, c05_f)), c0_f
                                )
                                rgb_g = _fmax(
                                    math_d.fma(sc_g, sum_g, math_d.fma(bv[0], sh0_g, c05_f)), c0_f
                                )
                                rgb_b = _fmax(
                                    math_d.fma(sc_b, sum_b, math_d.fma(bv[0], sh0_b, c05_f)), c0_f
                                )

                    if write_aos:
                        aos_base = arith.muli(i_i64, arith.constant(i64, 8))
                        rg_f = arith.bitcast(f32, _ptx_half2_pack(rgb_r, rgb_g))
                        b0_f = arith.bitcast(f32, _ptx_half2_pack(rgb_b, c0_f))
                        if use_bw_v8:
                            _ptx_st_global_v8_f32(
                                u2d, v2d, con0, con1, con2, opac, rg_f, b0_f, last_o, aos_base
                            )
                        else:
                            _ptx_st_global_v4_f32(u2d, v2d, con0, con1, last_o, aos_base)
                            _ptx_st_global_v4_f32(
                                con2,
                                opac,
                                rg_f,
                                b0_f,
                                last_o,
                                arith.addi(aos_base, arith.constant(i64, 4)),
                            )
                    else:
                        memref_d.store(rgb_r, last_o, [i3])
                        memref_d.store(rgb_g, last_o, [arith.addi(i3, c1_idx)])
                        memref_d.store(rgb_b, last_o, [arith.addi(i3, c2_idx)])
                    scf.yield_([])

                scf.yield_([])

        _run(*in_refs, *out_refs, bid_arg)

    radii, means2d, depths, conics, opacities, last_out = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_gauss * 2,), jnp.int32),
            jax.ShapeDtypeStruct((n_gauss * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss * 3,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss * (8 if write_aos else 3),), jnp.float32),
        ),
        grid=(cdiv(n_gauss, block),),
        num_threads=2,
        pdl_launch=True,
    )(means_1d, qso_1d, vm_1d, k_1d, *extra_in)

    return (
        radii.reshape(1, n_gauss, 2),
        means2d.reshape(1, n_gauss, 2),
        depths.reshape(1, n_gauss),
        conics.reshape(1, n_gauss, 3),
        opacities.reshape(1, n_gauss),
        last_out.reshape(1, n_gauss, 8 if write_aos else 3),
    )


# ---------------------------------------------------------------------------
# Operator 2: infer_rasterize_macro16_pallas
# ---------------------------------------------------------------------------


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
    """HiGS two-level ``16x16`` macro-tile -> ``4x(8x8)`` sub-tile inference rasterizer."""
    width = int(image_width)
    height = int(image_height)
    mh, mw = int(macro_offsets.shape[-2]), int(macro_offsets.shape[-1])
    n_isects = int(flatten_ids.shape[0])
    out_f16 = bool(output_rgbt_f16)
    if width == 0 or height == 0 or mh == 0 or mw == 0:
        if out_f16:
            return jnp.zeros((1, height, width, 4), dtype=jnp.float16)
        return (
            jnp.zeros((1, height, width, 3), dtype=jnp.float32),
            jnp.zeros((1, height, width, 1), dtype=jnp.float32),
        )

    n_gauss = int(opacities.size)
    use_aos = packed_aos is not None and n_gauss > 0
    has_bg = background is not None
    has_pc = pair_count is not None
    num_macros = mw * mh
    pixels = width * height

    off_1d = macro_offsets.astype(jnp.int32).reshape(-1)
    bg_1d = (
        background.astype(jnp.float32).reshape(-1) if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    )
    pc_1d = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    fid_1d = (
        flatten_ids.astype(jnp.int32).reshape(-1)
        if n_isects > 0
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    if use_aos:
        assert packed_aos is not None
        aos_1d = packed_aos.astype(jnp.float32).reshape(-1)
        m2d_1d = jnp.zeros((2,), dtype=jnp.float32)
        con_1d = jnp.zeros((3,), dtype=jnp.float32)
        col_1d = jnp.zeros((3,), dtype=jnp.float32)
        opa_1d = jnp.zeros((1,), dtype=jnp.float32)
    else:
        aos_1d = jnp.zeros((1,), dtype=jnp.float32)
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

    n_in = 9
    n_out = 1 if out_f16 else 2

    if n_isects > 0:
        if use_aos:
            scratch_types: tuple[object, ...] = (
                plgpu.SMEM((2 * 64,), jnp.int32),
                plgpu.SMEM((2 * 64 * 8,), jnp.float32),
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
        my_s, mx_s = mgpu_planar_snake_2d(mgpu_program_id(0), mh, mw, tile_width=8)
        macro_arg = my_s * jnp.int32(mw) + mx_s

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
            m2d_ir, con_ir, col_ir, opa_ir, aos_ir, off_ir, fid_ir, bg_ir, pc_ir = ir_args[:n_in]
            outs_ir = ir_args[n_in : n_in + n_out]
            smems_ir = ir_args[n_in + n_out : -1]
            macro_id = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            lane = arith.andi(tid_i32, arith.constant(i32, 31))
            warp = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_idx = arith.index_cast(idx_ty, lane)

            c0_i1 = arith.constant(i1, 0)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c3_idx = arith.constant(idx_ty, 3)
            c0_f = arith.constant(f32, 0.0)
            c05_f = arith.constant(f32, 0.5)
            c1_f = arith.constant(f32, 1.0)
            c_athr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_inv_athr = arith.constant(f32, float(1.0 / ALPHA_THRESHOLD))
            c_ln2 = arith.constant(f32, float(_LN2))
            c_1e3 = arith.constant(f32, 1e-3)
            c_1e12 = arith.constant(f32, 1e-12)

            my_m = arith.divui(macro_id, arith.constant(i32, mw))
            mx_m = arith.remui(macro_id, arith.constant(i32, mw))

            # Each warp owns one 8x8 sub-tile: 32 lanes x 2 pixels/lane
            sub_x = arith.andi(warp, c1_i32)
            sub_y = arith.shrui(warp, c1_i32)
            px = arith.addi(
                arith.addi(
                    arith.muli(mx_m, arith.constant(i32, 16)),
                    arith.muli(sub_x, arith.constant(i32, 8)),
                ),
                arith.andi(lane, arith.constant(i32, 7)),
            )
            py0 = arith.addi(
                arith.addi(
                    arith.muli(my_m, arith.constant(i32, 16)),
                    arith.muli(sub_y, arith.constant(i32, 8)),
                ),
                arith.shli(arith.shrui(lane, arith.constant(i32, 3)), c1_i32),
            )
            py1 = arith.addi(py0, c1_i32)

            c_w_i32 = arith.constant(i32, width)
            c_h_i32 = arith.constant(i32, height)
            in_x = arith.cmpi(arith.CmpIPredicate.slt, px, c_w_i32)
            in0 = arith.andi(in_x, arith.cmpi(arith.CmpIPredicate.slt, py0, c_h_i32))
            in1 = arith.andi(in_x, arith.cmpi(arith.CmpIPredicate.slt, py1, c_h_i32))

            px_f = arith.addf(arith.sitofp(f32, px), c05_f)
            py0_f = arith.addf(arith.sitofp(f32, py0), c05_f)
            py1_f = arith.addf(arith.sitofp(f32, py1), c05_f)

            ep_tys = [f32, f32, f32, f32, f32, f32, f32, f32]  # r0,g0,b0,T0, r1,g1,b1,T1

            if n_isects > 0:
                start, end = _mlir_tile_range(
                    off_ir, pc_ir if has_pc else None, macro_id, num_macros, n_isects, has_pc
                )
                has_work = arith.cmpi(arith.CmpIPredicate.slt, start, end)

                if_work = scf.IfOp(has_work, ep_tys, has_else=True)
                with ir.InsertionPoint(if_work.then_block):
                    # Warp's own 8x8 sub-tile bounds in pixel-center coordinates
                    base_x0 = arith.addf(
                        arith.sitofp(f32, arith.muli(mx_m, arith.constant(i32, 16))), c05_f
                    )
                    base_y0 = arith.addf(
                        arith.sitofp(f32, arith.muli(my_m, arith.constant(i32, 16))), c05_f
                    )
                    my_x_lo = arith.addf(
                        base_x0, arith.sitofp(f32, arith.muli(sub_x, arith.constant(i32, 8)))
                    )
                    my_x_hi = arith.addf(my_x_lo, arith.constant(f32, 7.0))
                    my_y_lo = arith.addf(
                        base_y0, arith.sitofp(f32, arith.muli(sub_y, arith.constant(i32, 8)))
                    )
                    my_y_hi = arith.addf(my_y_lo, arith.constant(f32, 7.0))

                    pix_tys = [i1, i1, *ep_tys]
                    init_alive = arith.ori(in0, in1)
                    init_warp = _ptx_vote_any(init_alive)

                    if use_aos:
                        s_gid_ir, s_aos_ir = smems_ir[0], smems_ir[1]
                        b_gid = _smem_base_u32(s_gid_ir)
                        b_aos = _smem_base_u32(s_aos_ir)
                        c64_i32 = arith.constant(i32, 64)
                        c8_i32 = arith.constant(i32, 8)
                        half_w = arith.shrui(warp, c1_i32)
                        vec_w = arith.andi(warp, c1_i32)
                        vec4_i32 = arith.shli(vec_w, arith.constant(i32, 2))
                        local_k_load = arith.addi(arith.shli(half_w, arith.constant(i32, 5)), lane)

                        def _issue_aos_chunk(buf_slot: ir.Value, b_start: ir.Value) -> None:
                            # All 4 warps cooperate to load 64 x 32B AoS rows (halves CTA barriers!).
                            buf_off = arith.muli(buf_slot, c64_i32)
                            g_pos = arith.addi(b_start, local_k_load)
                            p_valid = arith.cmpi(arith.CmpIPredicate.slt, g_pos, end)
                            if_pv = scf.IfOp(p_valid, [i32], has_else=True)
                            with ir.InsertionPoint(if_pv.then_block):
                                scf.yield_(
                                    [memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])]
                                )
                            with ir.InsertionPoint(if_pv.else_block):
                                scf.yield_([cm1_i32])
                            p_gid = if_pv.results[0]
                            s_slot_i32 = arith.addi(buf_off, local_k_load)
                            if_v0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, vec_w, c0_i32))
                            with ir.InsertionPoint(if_v0.then_block):
                                _ptx_st_shared_i32(p_gid, _smem_addr_u32(b_gid, s_slot_i32, 2))
                                scf.yield_([])
                            if_pg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32))
                            with ir.InsertionPoint(if_pg.then_block):
                                s_off_i32 = arith.addi(arith.muli(s_slot_i32, c8_i32), vec4_i32)
                                g_off = arith.addi(
                                    arith.muli(arith.extsi(i64, p_gid), arith.constant(i64, 8)),
                                    arith.extsi(i64, vec4_i32),
                                )
                                _ptx_cp_async_16_u32(
                                    _smem_addr_u32(b_aos, s_off_i32, 2), aos_ir, g_off
                                )
                                scf.yield_([])
                            _ptx_cp_async_commit()

                        _issue_aos_chunk(c0_i32, start)
                        _ptx_cp_async_wait_all()
                        init_block = _ptx_bar_red_or_cta(init_alive)

                        outer_tys = [i32, i32, i1, i1, *pix_tys]
                        outer_init = [
                            start,
                            c0_i32,
                            init_block,
                            init_warp,
                            in0,
                            in1,
                            c0_f,
                            c0_f,
                            c0_f,
                            c1_f,
                            c0_f,
                            c0_f,
                            c0_f,
                            c1_f,
                        ]
                        w_loop = scf.WhileOp(outer_tys, outer_init)
                        w_before = w_loop.before.blocks.append(*outer_tys)
                        with ir.InsertionPoint(w_before):
                            scf.condition(
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.slt, w_before.arguments[0], end),
                                    w_before.arguments[2],
                                ),
                                list(w_before.arguments),
                            )
                        w_after = w_loop.after.blocks.append(*outer_tys)
                        with ir.InsertionPoint(w_after):
                            b_start = w_after.arguments[0]
                            cur_buf = w_after.arguments[1]
                            wa_cur_h = w_after.arguments[3]
                            pstate_cur_h = list(w_after.arguments[4:])

                            nxt_buf = arith.subi(c1_i32, cur_buf)
                            next_start = arith.addi(b_start, c64_i32)
                            has_next = arith.cmpi(arith.CmpIPredicate.slt, next_start, end)
                            if_hn = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_hn.then_block):
                                _issue_aos_chunk(nxt_buf, next_start)
                                scf.yield_([])

                            cur_off_i32 = arith.muli(cur_buf, c64_i32)
                            for half_i in range(2):
                                h_base_i32 = (
                                    cur_off_i32
                                    if half_i == 0
                                    else arith.addi(cur_off_i32, arith.constant(i32, 32))
                                )
                                if_wa = scf.IfOp(wa_cur_h, pix_tys, has_else=True)
                                with ir.InsertionPoint(if_wa.then_block):
                                    slot_l_i32 = arith.addi(h_base_i32, lane)
                                    g_c = _ptx_ld_shared_i32(_smem_addr_u32(b_gid, slot_l_i32, 2))
                                    is_sent = arith.cmpi(arith.CmpIPredicate.slt, g_c, c0_i32)
                                    if_ns = scf.IfOp(is_sent, [i1], has_else=True)
                                    with ir.InsertionPoint(if_ns.then_block):
                                        scf.yield_([c0_i1])
                                    with ir.InsertionPoint(if_ns.else_block):
                                        sb_c_u32 = _smem_addr_u32(
                                            b_aos, arith.muli(slot_l_i32, c8_i32), 2
                                        )
                                        op_c = _ptx_ld_shared_f32(sb_c_u32, 20)
                                        if_opc = scf.IfOp(
                                            arith.cmpf(arith.CmpFPredicate.OGE, op_c, c_athr),
                                            [i1],
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_opc.then_block):
                                            mx_c, my_c, c0_c, c1_c = _ptx_ld_shared_v4_f32(
                                                sb_c_u32, 0
                                            )
                                            c2_c = _ptx_ld_shared_f32(sb_c_u32, 16)
                                            max_sig = math_d.fma(
                                                _ptx_lg2_approx(arith.mulf(op_c, c_inv_athr)),
                                                c_ln2,
                                                c_1e3,
                                            )
                                            c1_inv_c0 = arith.mulf(
                                                c1_c, _ptx_rcp_approx(_fmax(c0_c, c_1e12))
                                            )
                                            c1_inv_c2 = arith.mulf(
                                                c1_c, _ptx_rcp_approx(_fmax(c2_c, c_1e12))
                                            )
                                            ms = _mlir_subtile_min_sigma(
                                                mx_c,
                                                my_c,
                                                c0_c,
                                                c1_c,
                                                c2_c,
                                                c1_inv_c0,
                                                c1_inv_c2,
                                                my_x_lo,
                                                my_x_hi,
                                                my_y_lo,
                                                my_y_hi,
                                            )
                                            scf.yield_(
                                                [arith.cmpf(arith.CmpFPredicate.OLE, ms, max_sig)]
                                            )
                                        with ir.InsertionPoint(if_opc.else_block):
                                            scf.yield_([c0_i1])
                                        scf.yield_([if_opc.results[0]])

                                    sent_mask = _ptx_vote_ballot(is_sent)
                                    hit_mask = _ptx_vote_ballot(if_ns.results[0])
                                    pre_sent = arith.subi(
                                        arith.andi(sent_mask, arith.subi(c0_i32, sent_mask)),
                                        c1_i32,
                                    )
                                    hit_mask = arith.andi(hit_mask, pre_sent)

                                    k_tys = [i32, *pix_tys]
                                    k_loop = scf.WhileOp(k_tys, [hit_mask, *pstate_cur_h])
                                    k_before = k_loop.before.blocks.append(*k_tys)
                                    with ir.InsertionPoint(k_before):
                                        ka_any = _ptx_vote_any(
                                            arith.ori(k_before.arguments[1], k_before.arguments[2])
                                        )
                                        scf.condition(
                                            arith.andi(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.ne,
                                                    k_before.arguments[0],
                                                    c0_i32,
                                                ),
                                                ka_any,
                                            ),
                                            list(k_before.arguments),
                                        )
                                    k_after = k_loop.after.blocks.append(*k_tys)
                                    with ir.InsertionPoint(k_after):
                                        rem = k_after.arguments[0]
                                        k_i32 = _ptx_clz(_ptx_brev(rem))
                                        next_rem = arith.andi(rem, arith.subi(rem, c1_i32))
                                        al0, al1, r0, g0, b0, T0, r1, g1, b1, T1 = list(
                                            k_after.arguments[1:]
                                        )
                                        sb_u32 = _smem_addr_u32(
                                            b_aos,
                                            arith.muli(arith.addi(h_base_i32, k_i32), c8_i32),
                                            2,
                                        )
                                        mx_k, my_k, c0_k, c1_k = _ptx_ld_shared_v4_f32(sb_u32, 0)
                                        c2_k, op_k, rg_f, b0_f = _ptx_ld_shared_v4_f32(sb_u32, 16)
                                        dx = arith.subf(mx_k, px_f)
                                        c0_dx2 = arith.mulf(
                                            arith.mulf(c05_f, c0_k), arith.mulf(dx, dx)
                                        )
                                        c1_dx = arith.mulf(c1_k, dx)
                                        half_c2 = arith.mulf(c05_f, c2_k)

                                        def _load_aos_rgb():
                                            rg_u = arith.bitcast(i32, rg_f)
                                            b0_u = arith.bitcast(i32, b0_f)
                                            return (
                                                _ptx_half2_get(rg_u, False),
                                                _ptx_half2_get(rg_u, True),
                                                _ptx_half2_get(b0_u, False),
                                            )

                                        dy0 = arith.subf(my_k, py0_f)
                                        sig0 = math_d.fma(
                                            math_d.fma(half_c2, dy0, c1_dx), dy0, c0_dx2
                                        )
                                        dy1 = arith.subf(dy0, c1_f)
                                        sig1 = math_d.fma(
                                            math_d.fma(half_c2, dy1, c1_dx), dy1, c0_dx2
                                        )
                                        p_res = _mlir_eval_pixel_pair(
                                            al0,
                                            r0,
                                            g0,
                                            b0,
                                            T0,
                                            sig0,
                                            al1,
                                            r1,
                                            g1,
                                            b1,
                                            T1,
                                            sig1,
                                            op_k,
                                            _load_aos_rgb,
                                            use_f16x2=out_f16,
                                        )
                                        scf.yield_([next_rem, *p_res])

                                    k_res = list(k_loop.results[1:])
                                    no_sent = arith.cmpi(arith.CmpIPredicate.eq, sent_mask, c0_i32)
                                    scf.yield_(
                                        [
                                            arith.andi(k_res[0], no_sent),
                                            arith.andi(k_res[1], no_sent),
                                            *k_res[2:],
                                        ]
                                    )
                                with ir.InsertionPoint(if_wa.else_block):
                                    scf.yield_(pstate_cur_h)
                                pstate_cur_h = list(if_wa.results)
                                if half_i == 0:
                                    wa_cur_h = _ptx_vote_any(
                                        arith.ori(pstate_cur_h[0], pstate_cur_h[1])
                                    )

                            n_pstate = pstate_cur_h
                            if_wait = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_wait.then_block):
                                _ptx_cp_async_wait_all()
                                scf.yield_([])
                            alive_pix = arith.ori(n_pstate[0], n_pstate[1])
                            next_warp = _ptx_vote_any(alive_pix)
                            next_block = _ptx_bar_red_or_cta(alive_pix)
                            scf.yield_([next_start, nxt_buf, next_block, next_warp, *n_pstate])

                        scf.yield_(list(w_loop.results[6:]))
                    else:
                        # SoA path: cooperative 128-thread load of 64 Gaussians + 2x32 warp-ballot cull
                        s_gid_ir, s_attr_ir = smems_ir[0], smems_ir[1]
                        c64_i32 = arith.constant(i32, 64)
                        init_block = _ptx_bar_red_or_cta(init_alive)

                        outer_tys = [i32, i1, i1, *pix_tys]
                        outer_init = [
                            start,
                            init_block,
                            init_warp,
                            in0,
                            in1,
                            c0_f,
                            c0_f,
                            c0_f,
                            c1_f,
                            c0_f,
                            c0_f,
                            c0_f,
                            c1_f,
                        ]
                        w_loop = scf.WhileOp(outer_tys, outer_init)
                        w_before = w_loop.before.blocks.append(*outer_tys)
                        with ir.InsertionPoint(w_before):
                            scf.condition(
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.slt, w_before.arguments[0], end),
                                    w_before.arguments[1],
                                ),
                                list(w_before.arguments),
                            )
                        w_after = w_loop.after.blocks.append(*outer_tys)
                        with ir.InsertionPoint(w_after):
                            b_start = w_after.arguments[0]
                            wa_cur = w_after.arguments[2]
                            pstate_cur = list(w_after.arguments[3:])

                            # All 128 threads load 64 Gaussians: grp0 (0..63) -> geom+op, grp1 (64..127) -> rgb
                            k_off = arith.andi(tid_i32, arith.constant(i32, 63))
                            k_off_idx = arith.index_cast(idx_ty, k_off)
                            grp = arith.shrui(tid_i32, arith.constant(i32, 6))
                            g_pos = arith.addi(b_start, k_off)
                            p_valid = arith.cmpi(arith.CmpIPredicate.slt, g_pos, end)
                            if_pv = scf.IfOp(p_valid, [i32], has_else=True)
                            with ir.InsertionPoint(if_pv.then_block):
                                scf.yield_(
                                    [memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])]
                                )
                            with ir.InsertionPoint(if_pv.else_block):
                                scf.yield_([cm1_i32])
                            p_gid = if_pv.results[0]
                            p_gid_ok = arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32)
                            p_gid_idx = arith.index_cast(idx_ty, p_gid)

                            def _st_row(row: int, val: ir.Value) -> None:
                                s_o = (
                                    k_off_idx
                                    if row == 0
                                    else arith.addi(arith.constant(idx_ty, row * 64), k_off_idx)
                                )
                                memref_d.store(val, s_attr_ir, [s_o])

                            if_g0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, grp, c0_i32))
                            with ir.InsertionPoint(if_g0.then_block):
                                memref_d.store(p_gid, s_gid_ir, [k_off_idx])
                                if_ld0 = scf.IfOp(p_gid_ok, [f32] * 6, has_else=True)
                                with ir.InsertionPoint(if_ld0.then_block):
                                    g2 = arith.muli(p_gid_idx, c2_idx)
                                    g3 = arith.muli(p_gid_idx, c3_idx)
                                    scf.yield_(
                                        [
                                            memref_d.load(m2d_ir, [g2]),
                                            memref_d.load(m2d_ir, [arith.addi(g2, c1_idx)]),
                                            memref_d.load(con_ir, [g3]),
                                            memref_d.load(con_ir, [arith.addi(g3, c1_idx)]),
                                            memref_d.load(con_ir, [arith.addi(g3, c2_idx)]),
                                            memref_d.load(opa_ir, [p_gid_idx]),
                                        ]
                                    )
                                with ir.InsertionPoint(if_ld0.else_block):
                                    scf.yield_([c0_f] * 6)
                                for r_i in range(6):
                                    _st_row(r_i, if_ld0.results[r_i])
                                scf.yield_([])

                            if_g1 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, grp, c0_i32))
                            with ir.InsertionPoint(if_g1.then_block):
                                if_ld1 = scf.IfOp(p_gid_ok, [f32] * 3, has_else=True)
                                with ir.InsertionPoint(if_ld1.then_block):
                                    g3 = arith.muli(p_gid_idx, c3_idx)
                                    scf.yield_(
                                        [
                                            memref_d.load(col_ir, [g3]),
                                            memref_d.load(col_ir, [arith.addi(g3, c1_idx)]),
                                            memref_d.load(col_ir, [arith.addi(g3, c2_idx)]),
                                        ]
                                    )
                                with ir.InsertionPoint(if_ld1.else_block):
                                    scf.yield_([c0_f] * 3)
                                for r_i in range(3):
                                    _st_row(6 + r_i, if_ld1.results[r_i])
                                scf.yield_([])

                            gpu_d.barrier()

                            def _ld_soa(row: int, k_i: ir.Value) -> ir.Value:
                                return memref_d.load(
                                    s_attr_ir,
                                    [
                                        k_i
                                        if row == 0
                                        else arith.addi(arith.constant(idx_ty, row * 64), k_i)
                                    ],
                                )

                            for half_i in range(2):
                                h_off_i32 = arith.constant(i32, half_i * 32)
                                h_off_idx = arith.constant(idx_ty, half_i * 32)
                                if_wa_h = scf.IfOp(wa_cur, [i1, *pix_tys], has_else=True)
                                with ir.InsertionPoint(if_wa_h.then_block):
                                    kl_idx = (
                                        lane_idx if half_i == 0 else arith.addi(h_off_idx, lane_idx)
                                    )
                                    g_c = memref_d.load(s_gid_ir, [kl_idx])
                                    is_sent = arith.cmpi(arith.CmpIPredicate.slt, g_c, c0_i32)
                                    if_ns = scf.IfOp(is_sent, [i1], has_else=True)
                                    with ir.InsertionPoint(if_ns.then_block):
                                        scf.yield_([c0_i1])
                                    with ir.InsertionPoint(if_ns.else_block):
                                        op_c = _ld_soa(5, kl_idx)
                                        if_opc = scf.IfOp(
                                            arith.cmpf(arith.CmpFPredicate.OGE, op_c, c_athr),
                                            [i1],
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_opc.then_block):
                                            mx_c = _ld_soa(0, kl_idx)
                                            my_c = _ld_soa(1, kl_idx)
                                            c0_c = _ld_soa(2, kl_idx)
                                            c1_c = _ld_soa(3, kl_idx)
                                            c2_c = _ld_soa(4, kl_idx)
                                            max_sig = math_d.fma(
                                                _ptx_lg2_approx(arith.mulf(op_c, c_inv_athr)),
                                                c_ln2,
                                                c_1e3,
                                            )
                                            c1_inv_c0 = arith.mulf(
                                                c1_c, _ptx_rcp_approx(_fmax(c0_c, c_1e12))
                                            )
                                            c1_inv_c2 = arith.mulf(
                                                c1_c, _ptx_rcp_approx(_fmax(c2_c, c_1e12))
                                            )
                                            ms = _mlir_subtile_min_sigma(
                                                mx_c,
                                                my_c,
                                                c0_c,
                                                c1_c,
                                                c2_c,
                                                c1_inv_c0,
                                                c1_inv_c2,
                                                my_x_lo,
                                                my_x_hi,
                                                my_y_lo,
                                                my_y_hi,
                                            )
                                            scf.yield_(
                                                [arith.cmpf(arith.CmpFPredicate.OLE, ms, max_sig)]
                                            )
                                        with ir.InsertionPoint(if_opc.else_block):
                                            scf.yield_([c0_i1])
                                        scf.yield_([if_opc.results[0]])

                                    sent_mask = _ptx_vote_ballot(is_sent)
                                    hit_mask = _ptx_vote_ballot(if_ns.results[0])
                                    pre_sent = arith.subi(
                                        arith.andi(sent_mask, arith.subi(c0_i32, sent_mask)), c1_i32
                                    )
                                    hit_mask = arith.andi(hit_mask, pre_sent)

                                    k_tys = [i32, *pix_tys]
                                    k_loop = scf.WhileOp(k_tys, [hit_mask, *pstate_cur])
                                    k_before = k_loop.before.blocks.append(*k_tys)
                                    with ir.InsertionPoint(k_before):
                                        ka_any = _ptx_vote_any(
                                            arith.ori(k_before.arguments[1], k_before.arguments[2])
                                        )
                                        scf.condition(
                                            arith.andi(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.ne,
                                                    k_before.arguments[0],
                                                    c0_i32,
                                                ),
                                                ka_any,
                                            ),
                                            list(k_before.arguments),
                                        )
                                    k_after = k_loop.after.blocks.append(*k_tys)
                                    with ir.InsertionPoint(k_after):
                                        rem = k_after.arguments[0]
                                        k_rel = _ptx_clz(_ptx_brev(rem))
                                        next_rem = arith.andi(rem, arith.subi(rem, c1_i32))
                                        k_i32 = (
                                            k_rel if half_i == 0 else arith.addi(h_off_i32, k_rel)
                                        )
                                        k_idx = arith.index_cast(idx_ty, k_i32)
                                        al0, al1, r0, g0, b0, T0, r1, g1, b1, T1 = list(
                                            k_after.arguments[1:]
                                        )
                                        mx_k = _ld_soa(0, k_idx)
                                        my_k = _ld_soa(1, k_idx)
                                        c0_k = _ld_soa(2, k_idx)
                                        c1_k = _ld_soa(3, k_idx)
                                        c2_k = _ld_soa(4, k_idx)
                                        op_k = _ld_soa(5, k_idx)
                                        dx = arith.subf(mx_k, px_f)
                                        c0_dx2 = arith.mulf(
                                            arith.mulf(c05_f, c0_k), arith.mulf(dx, dx)
                                        )
                                        c1_dx = arith.mulf(c1_k, dx)

                                        def _load_soa_rgb():
                                            return (
                                                _ld_soa(6, k_idx),
                                                _ld_soa(7, k_idx),
                                                _ld_soa(8, k_idx),
                                            )

                                        dy0 = arith.subf(my_k, py0_f)
                                        sig0 = math_d.fma(
                                            math_d.fma(arith.mulf(c05_f, c2_k), dy0, c1_dx),
                                            dy0,
                                            c0_dx2,
                                        )
                                        dy1 = arith.subf(my_k, py1_f)
                                        sig1 = math_d.fma(
                                            math_d.fma(arith.mulf(c05_f, c2_k), dy1, c1_dx),
                                            dy1,
                                            c0_dx2,
                                        )
                                        p_res = _mlir_eval_pixel_pair(
                                            al0,
                                            r0,
                                            g0,
                                            b0,
                                            T0,
                                            sig0,
                                            al1,
                                            r1,
                                            g1,
                                            b1,
                                            T1,
                                            sig1,
                                            op_k,
                                            _load_soa_rgb,
                                            use_f16x2=out_f16,
                                        )
                                        scf.yield_([next_rem, *p_res])

                                    k_res = list(k_loop.results[1:])
                                    no_sent = arith.cmpi(arith.CmpIPredicate.eq, sent_mask, c0_i32)
                                    n_al0_h = arith.andi(k_res[0], no_sent)
                                    n_al1_h = arith.andi(k_res[1], no_sent)
                                    n_wa_h = _ptx_vote_any(arith.ori(n_al0_h, n_al1_h))
                                    scf.yield_([n_wa_h, n_al0_h, n_al1_h, *k_res[2:]])
                                with ir.InsertionPoint(if_wa_h.else_block):
                                    scf.yield_([c0_i1, *pstate_cur])
                                wa_cur = if_wa_h.results[0]
                                pstate_cur = list(if_wa_h.results[1:])

                            alive_pix = arith.ori(pstate_cur[0], pstate_cur[1])
                            next_block = _ptx_bar_red_or_cta(alive_pix)
                            scf.yield_(
                                [arith.addi(b_start, c64_i32), next_block, wa_cur, *pstate_cur]
                            )

                        scf.yield_(list(w_loop.results[5:]))

                with ir.InsertionPoint(if_work.else_block):
                    scf.yield_([c0_f, c0_f, c0_f, c1_f, c0_f, c0_f, c0_f, c1_f])

                r0_o, g0_o, b0_o, T0_o, r1_o, g1_o, b1_o, T1_o = list(if_work.results)
            else:
                r0_o = g0_o = b0_o = r1_o = g1_o = b1_o = c0_f
                T0_o = T1_o = c1_f

            if has_bg:
                bg0 = memref_d.load(bg_ir, [arith.constant(idx_ty, 0)])
                bg1 = memref_d.load(bg_ir, [arith.constant(idx_ty, 1)])
                bg2 = memref_d.load(bg_ir, [arith.constant(idx_ty, 2)])
            else:
                bg0 = bg1 = bg2 = c0_f

            for in_p, py_v, ro, go, bo, To in (
                (in0, py0, r0_o, g0_o, b0_o, T0_o),
                (in1, py1, r1_o, g1_o, b1_o, T1_o),
            ):
                if_ep = scf.IfOp(in_p)
                with ir.InsertionPoint(if_ep.then_block):
                    rr = math_d.fma(To, bg0, ro) if has_bg else ro
                    gg = math_d.fma(To, bg1, go) if has_bg else go
                    bb = math_d.fma(To, bg2, bo) if has_bg else bo
                    p_i32 = arith.addi(arith.muli(py_v, c_w_i32), px)
                    if out_f16:
                        p4_i64 = arith.muli(arith.extsi(i64, p_i32), arith.constant(i64, 4))
                        _ptx_st_global_u64_f16(
                            _ptx_half2_pack(rr, gg), _ptx_half2_pack(bb, To), outs_ir[0], p4_i64
                        )
                    else:
                        p_idx = arith.index_cast(idx_ty, p_i32)
                        p3_idx = arith.muli(p_idx, c3_idx)
                        memref_d.store(rr, outs_ir[0], [p3_idx])
                        memref_d.store(gg, outs_ir[0], [arith.addi(p3_idx, c1_idx)])
                        memref_d.store(bb, outs_ir[0], [arith.addi(p3_idx, c2_idx)])
                        memref_d.store(arith.subf(c1_f, To), outs_ir[1], [p_idx])
                    scf.yield_([])

        _run(*in_refs, *out_refs, *smem_refs, macro_arg)

    if out_f16:
        out_shape: object = jax.ShapeDtypeStruct((pixels * 4,), jnp.float16)
    else:
        out_shape = (
            jax.ShapeDtypeStruct((pixels * 3,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
        )

    res = mgpu_call(
        kernel,
        out_shape=out_shape,
        grid=(num_macros,),
        scratch_types=scratch_types,
        num_threads=1,
        pdl_wait=True,
    )(m2d_1d, con_1d, col_1d, opa_1d, aos_1d, off_1d, fid_1d, bg_1d, pc_1d)

    if out_f16:
        return res.reshape(1, height, width, 4)
    rgb, alpha = res
    return rgb.reshape(1, height, width, 3), alpha.reshape(1, height, width, 1)


# ---------------------------------------------------------------------------
# Operator 3: infer_rasterize_rgbt_f16_pallas
# ---------------------------------------------------------------------------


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
    width = int(image_width)
    height = int(image_height)
    ts = int(tile_size)
    if ts <= 0 or ts * ts > 256:
        raise ValueError(f"infer_rasterize_rgbt_f16_pallas supports tile_size^2 <= 256, got {ts}")
    th, tw = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_isects = int(flatten_ids.shape[0])
    if width == 0 or height == 0 or th == 0 or tw == 0:
        return jnp.zeros((1, height, width, 4), dtype=jnp.float16)

    n_gauss = int(opacities.size)
    use_aos = packed_aos is not None and n_gauss > 0
    has_bg = background is not None
    has_pc = pair_count is not None
    num_tiles = tw * th
    pixels = width * height
    pixels_per_tile = ts * ts
    is_tile16 = ts == 16
    num_threads = 2 if (is_tile16 or pixels_per_tile > 128) else 1
    block_sz = 128 * num_threads

    off_1d = isect_offsets.astype(jnp.int32).reshape(-1)
    bg_1d = (
        background.astype(jnp.float32).reshape(-1) if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    )
    pc_1d = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    fid_1d = (
        flatten_ids.astype(jnp.int32).reshape(-1)
        if n_isects > 0
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    if use_aos:
        assert packed_aos is not None
        aos_1d = packed_aos.astype(jnp.float32).reshape(-1)
        m2d_1d = jnp.zeros((2,), dtype=jnp.float32)
        con_1d = jnp.zeros((3,), dtype=jnp.float32)
        col_1d = jnp.zeros((3,), dtype=jnp.float32)
        opa_1d = jnp.zeros((1,), dtype=jnp.float32)
    else:
        aos_1d = jnp.zeros((1,), dtype=jnp.float32)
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

    n_in = 9
    if n_isects > 0:
        if is_tile16:
            if use_aos:
                scratch_types: tuple[object, ...] = (
                    plgpu.SMEM((2 * 64,), jnp.int32),
                    plgpu.SMEM((2 * 64 * 8,), jnp.float32),
                )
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
        out_ref = k_refs[n_in]
        smem_refs = k_refs[n_in + 1 :]
        ty_s, tx_s = mgpu_planar_snake_2d(mgpu_program_id(0), th, tw, tile_width=8)
        tile_arg = ty_s * jnp.int32(tw) + tx_s

        @plgpu.inline_mgpu(
            arg_types=(
                *((_REF_RO,) * n_in),
                _REF_WO,
                *((_REF_RW,) * len(smem_refs)),
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run(ctx, *ir_args):
            del ctx
            m2d_ir, con_ir, col_ir, opa_ir, aos_ir, off_ir, fid_ir, bg_ir, pc_ir = ir_args[:n_in]
            out_ir = ir_args[n_in]
            smems_ir = ir_args[n_in + 1 : -1]
            tile_id = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            lane = arith.andi(tid_i32, arith.constant(i32, 31))
            warp = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_idx = arith.index_cast(idx_ty, lane)

            c0_i1 = arith.constant(i1, 0)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c3_idx = arith.constant(idx_ty, 3)
            c0_f = arith.constant(f32, 0.0)
            c05_f = arith.constant(f32, 0.5)
            c1_f = arith.constant(f32, 1.0)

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
                w_cx = arith.addf(arith.sitofp(f32, wx_base), arith.constant(f32, 4.0))
                w_cy = arith.addf(arith.sitofp(f32, wy_base), arith.constant(f32, 2.0))
                px = arith.addi(wx_base, arith.andi(lane, arith.constant(i32, 7)))
                py = arith.addi(wy_base, arith.shrui(lane, arith.constant(i32, 3)))
                in_tile = arith.constant(i1, 1)
            else:
                w_cx = w_cy = c0_f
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
                start, end = _mlir_tile_range(
                    off_ir, pc_ir if has_pc else None, tile_id, num_tiles, n_isects, has_pc
                )
                has_work = arith.cmpi(arith.CmpIPredicate.slt, start, end)

                if_work = scf.IfOp(has_work, ep_tys, has_else=True)
                with ir.InsertionPoint(if_work.then_block):
                    if is_tile16:
                        c64_i32 = arith.constant(i32, 64)
                        if use_aos:
                            s_gid_ir, s_aos_ir = smems_ir[0], smems_ir[1]
                            b_gid16 = _smem_base_u32(s_gid_ir)
                            b_aos16 = _smem_base_u32(s_aos_ir)
                            c8_i32_16 = arith.constant(i32, 8)

                            def _issue_aos64(buf_slot: ir.Value, b_start: ir.Value) -> None:
                                buf_off = arith.muli(buf_slot, c64_i32)
                                # Warps 0..3 load 64 Gaussians: half_w=warp>>1, vec_w=warp&1
                                if_w4 = scf.IfOp(
                                    arith.cmpi(
                                        arith.CmpIPredicate.slt, warp, arith.constant(i32, 4)
                                    )
                                )
                                with ir.InsertionPoint(if_w4.then_block):
                                    half_w = arith.shrui(warp, c1_i32)
                                    vec_w = arith.andi(warp, c1_i32)
                                    vec4 = arith.shli(vec_w, arith.constant(i32, 2))
                                    local_k = arith.addi(
                                        arith.shli(half_w, arith.constant(i32, 5)), lane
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
                                    if_v0 = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.eq, vec_w, c0_i32)
                                    )
                                    with ir.InsertionPoint(if_v0.then_block):
                                        _ptx_st_shared_i32(
                                            p_gid, _smem_addr_u32(b_gid16, s_slot_i32, 2)
                                        )
                                        scf.yield_([])
                                    if_pg = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32)
                                    )
                                    with ir.InsertionPoint(if_pg.then_block):
                                        s_off_i32 = arith.addi(
                                            arith.muli(s_slot_i32, c8_i32_16), vec4
                                        )
                                        g_off = arith.addi(
                                            arith.muli(
                                                arith.extsi(i64, p_gid), arith.constant(i64, 8)
                                            ),
                                            arith.extsi(i64, vec4),
                                        )
                                        _ptx_cp_async_16_u32(
                                            _smem_addr_u32(b_aos16, s_off_i32, 2), aos_ir, g_off
                                        )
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
                                    arith.cmpi(arith.CmpIPredicate.slt, w_before.arguments[0], end),
                                    any_b,
                                ),
                                list(w_before.arguments),
                            )
                        w_after = w_loop.after.blocks.append(*outer_tys)
                        with ir.InsertionPoint(w_after):
                            b_start = w_after.arguments[0]
                            cur_buf = w_after.arguments[1] if use_aos else c0_i32
                            s_base = 3 if use_aos else 2
                            cur_st = list(w_after.arguments[s_base:])
                            next_start = arith.addi(b_start, c64_i32)

                            if use_aos:
                                nxt_buf = arith.subi(c1_i32, cur_buf)
                                has_next = arith.cmpi(arith.CmpIPredicate.slt, next_start, end)
                                if_hn = scf.IfOp(has_next)
                                with ir.InsertionPoint(if_hn.then_block):
                                    _issue_aos64(nxt_buf, next_start)
                                    scf.yield_([])
                                cur_off_i32 = arith.muli(cur_buf, c64_i32)
                                cur_off_idx = arith.index_cast(idx_ty, cur_off_i32)
                            else:
                                nxt_buf = c0_i32
                                has_next = c0_i1
                                cur_off_i32 = c0_i32
                                cur_off_idx = arith.constant(idx_ty, 0)
                                k_off = arith.andi(tid_i32, arith.constant(i32, 63))
                                k_off_idx = arith.index_cast(idx_ty, k_off)
                                grp = arith.shrui(tid_i32, arith.constant(i32, 6))
                                g_pos = arith.addi(b_start, k_off)
                                p_valid = arith.cmpi(arith.CmpIPredicate.slt, g_pos, end)
                                if_pv = scf.IfOp(p_valid, [i32], has_else=True)
                                with ir.InsertionPoint(if_pv.then_block):
                                    scf.yield_(
                                        [memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])]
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
                                        else arith.addi(arith.constant(idx_ty, row * 64), k_off_idx)
                                    )
                                    memref_d.store(val, s_attr_ir, [s_o])

                                if_g0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, grp, c0_i32))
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

                                if_g1 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, grp, c1_i32))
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
                                    arith.cmpi(arith.CmpIPredicate.eq, grp, arith.constant(i32, 2))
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
                                    arith.cmpi(arith.CmpIPredicate.eq, grp, arith.constant(i32, 3))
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
                                if_wa = scf.IfOp(_ptx_vote_any(cur_st[0]), st_tys, has_else=True)
                                with ir.InsertionPoint(if_wa.then_block):
                                    kl_i32 = lane if half_i == 0 else arith.addi(h_off_i32, lane)
                                    kl_idx = (
                                        lane_idx if half_i == 0 else arith.addi(h_off_idx, lane_idx)
                                    )
                                    if use_aos:
                                        slot_l_i32 = arith.addi(cur_off_i32, kl_i32)
                                        g_l = _ptx_ld_shared_i32(
                                            _smem_addr_u32(b_gid16, slot_l_i32, 2)
                                        )
                                    else:
                                        g_l = memref_d.load(s_gid_ir, [kl_idx])
                                    is_sent = arith.cmpi(arith.CmpIPredicate.slt, g_l, c0_i32)
                                    if_ns = scf.IfOp(is_sent, [i1], has_else=True)
                                    with ir.InsertionPoint(if_ns.then_block):
                                        scf.yield_([c0_i1])
                                    with ir.InsertionPoint(if_ns.else_block):
                                        if use_aos:
                                            sb_l_u32 = _smem_addr_u32(
                                                b_aos16, arith.muli(slot_l_i32, c8_i32_16), 2
                                            )
                                            mx_l, my_l, c0_l, c1_l = _ptx_ld_shared_v4_f32(
                                                sb_l_u32, 0
                                            )
                                            c2_l = _ptx_ld_shared_f32(sb_l_u32, 16)
                                            op_l = _ptx_ld_shared_f32(sb_l_u32, 20)
                                        else:
                                            mx_l = memref_d.load(s_attr_ir, [kl_idx])
                                            my_l = memref_d.load(
                                                s_attr_ir,
                                                [arith.addi(arith.constant(idx_ty, 64), kl_idx)],
                                            )
                                            c0_l = memref_d.load(
                                                s_attr_ir,
                                                [arith.addi(arith.constant(idx_ty, 128), kl_idx)],
                                            )
                                            c1_l = memref_d.load(
                                                s_attr_ir,
                                                [arith.addi(arith.constant(idx_ty, 192), kl_idx)],
                                            )
                                            c2_l = memref_d.load(
                                                s_attr_ir,
                                                [arith.addi(arith.constant(idx_ty, 256), kl_idx)],
                                            )
                                            op_l = memref_d.load(
                                                s_attr_ir,
                                                [arith.addi(arith.constant(idx_ty, 320), kl_idx)],
                                            )
                                        scf.yield_(
                                            [
                                                _mlir_reaches_rect(
                                                    mx_l,
                                                    my_l,
                                                    c0_l,
                                                    c1_l,
                                                    c2_l,
                                                    op_l,
                                                    w_cx,
                                                    w_cy,
                                                    3.5,
                                                    1.5,
                                                )
                                            ]
                                        )
                                    sent_mask = _ptx_vote_ballot(is_sent)
                                    hit_mask = _ptx_vote_ballot(if_ns.results[0])
                                    pre_sent = arith.subi(
                                        arith.andi(sent_mask, arith.subi(c0_i32, sent_mask)), c1_i32
                                    )
                                    hit_mask = arith.andi(hit_mask, pre_sent)

                                    k_tys = [i32, *st_tys]
                                    k_loop = scf.WhileOp(k_tys, [hit_mask, *cur_st])
                                    k_before = k_loop.before.blocks.append(*k_tys)
                                    with ir.InsertionPoint(k_before):
                                        scf.condition(
                                            arith.andi(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.ne,
                                                    k_before.arguments[0],
                                                    c0_i32,
                                                ),
                                                _ptx_vote_any(k_before.arguments[1]),
                                            ),
                                            list(k_before.arguments),
                                        )
                                    k_after = k_loop.after.blocks.append(*k_tys)
                                    with ir.InsertionPoint(k_after):
                                        rem = k_after.arguments[0]
                                        k_rel = _ptx_clz(_ptx_brev(rem))
                                        next_rem = arith.andi(rem, arith.subi(rem, c1_i32))
                                        k_i32 = (
                                            k_rel if half_i == 0 else arith.addi(h_off_i32, k_rel)
                                        )
                                        k_idx = arith.index_cast(idx_ty, k_i32)
                                        al, r_v, g_v, b_v, T_v = list(k_after.arguments[1:])
                                        if use_aos:
                                            sb_k_u32 = _smem_addr_u32(
                                                b_aos16,
                                                arith.muli(
                                                    arith.addi(cur_off_i32, k_i32), c8_i32_16
                                                ),
                                                2,
                                            )
                                            mx_k, my_k, c0_k, c1_k = _ptx_ld_shared_v4_f32(
                                                sb_k_u32, 0
                                            )
                                            c2_k, op_k, rg_f, b0_f = _ptx_ld_shared_v4_f32(
                                                sb_k_u32, 16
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
                                                [arith.addi(arith.constant(idx_ty, 128), k_idx)],
                                            )
                                            c1_k = memref_d.load(
                                                s_attr_ir,
                                                [arith.addi(arith.constant(idx_ty, 192), k_idx)],
                                            )
                                            c2_k = memref_d.load(
                                                s_attr_ir,
                                                [arith.addi(arith.constant(idx_ty, 256), k_idx)],
                                            )
                                            op_k = memref_d.load(
                                                s_attr_ir,
                                                [arith.addi(arith.constant(idx_ty, 320), k_idx)],
                                            )

                                            def _ld_rgb16():
                                                return (
                                                    memref_d.load(
                                                        s_attr_ir,
                                                        [
                                                            arith.addi(
                                                                arith.constant(idx_ty, 384), k_idx
                                                            )
                                                        ],
                                                    ),
                                                    memref_d.load(
                                                        s_attr_ir,
                                                        [
                                                            arith.addi(
                                                                arith.constant(idx_ty, 448), k_idx
                                                            )
                                                        ],
                                                    ),
                                                    memref_d.load(
                                                        s_attr_ir,
                                                        [
                                                            arith.addi(
                                                                arith.constant(idx_ty, 512), k_idx
                                                            )
                                                        ],
                                                    ),
                                                )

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
                                        n_st = _mlir_eval_pixel_step(
                                            al,
                                            r_v,
                                            g_v,
                                            b_v,
                                            T_v,
                                            sig,
                                            op_k,
                                            _ld_rgb16,
                                            use_f16=True,
                                        )
                                        scf.yield_([next_rem, *n_st])

                                    k_res = list(k_loop.results[1:])
                                    no_sent = arith.cmpi(arith.CmpIPredicate.eq, sent_mask, c0_i32)
                                    scf.yield_([arith.andi(k_res[0], no_sent), *k_res[1:]])
                                with ir.InsertionPoint(if_wa.else_block):
                                    scf.yield_(cur_st)
                                cur_st = list(if_wa.results)

                            if use_aos:
                                if_wait = scf.IfOp(has_next)
                                with ir.InsertionPoint(if_wait.then_block):
                                    _ptx_cp_async_wait_all()
                                    scf.yield_([])
                                next_any = _ptx_bar_red_or_cta(cur_st[0])
                                scf.yield_([next_start, nxt_buf, next_any, *cur_st])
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
                                cur_off_idx = arith.index_cast(idx_ty, arith.muli(cur_buf, c32_i32))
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
                                    slot = arith.addi(cur_off_idx, arith.index_cast(idx_ty, t_i))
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
                                            s_aos_ir, [arith.addi(sb, arith.constant(idx_ty, 4))]
                                        )
                                        op_k = memref_d.load(
                                            s_aos_ir, [arith.addi(sb, arith.constant(idx_ty, 5))]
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
                                                al, r_v, g_v, b_v, T_v, sig, op_k, _ld_aos_g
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
                                    p_gid = memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])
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
                    scf.yield_([c0_f, c0_f, c0_f, c1_f])

                r_o, g_o, b_o, T_o = list(if_work.results)
            else:
                r_o = g_o = b_o = c0_f
                T_o = c1_f

            if_ep = scf.IfOp(in_p)
            with ir.InsertionPoint(if_ep.then_block):
                if has_bg:
                    bg0 = memref_d.load(bg_ir, [arith.constant(idx_ty, 0)])
                    bg1 = memref_d.load(bg_ir, [arith.constant(idx_ty, 1)])
                    bg2 = memref_d.load(bg_ir, [arith.constant(idx_ty, 2)])
                    rr = math_d.fma(T_o, bg0, r_o)
                    gg = math_d.fma(T_o, bg1, g_o)
                    bb = math_d.fma(T_o, bg2, b_o)
                else:
                    rr, gg, bb = r_o, g_o, b_o
                p_i32 = arith.addi(arith.muli(py, c_w_i32), px)
                p4_i64 = arith.muli(arith.extsi(i64, p_i32), arith.constant(i64, 4))
                _ptx_st_global_u64_f16(
                    _ptx_half2_pack(rr, gg), _ptx_half2_pack(bb, T_o), out_ir, p4_i64
                )
                scf.yield_([])

        _run(*in_refs, out_ref, *smem_refs, tile_arg)

    del block_sz
    rgbt = mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((pixels * 4,), jnp.float16),
        grid=(num_tiles,),
        scratch_types=scratch_types,
        num_threads=num_threads,
        pdl_wait=True,
    )(m2d_1d, con_1d, col_1d, opa_1d, aos_1d, off_1d, fid_1d, bg_1d, pc_1d)
    return rgbt.reshape(1, height, width, 4)


def compress_sh3_nvfp4_pallas(coeffs_f16: Array, opacities: Array) -> tuple[Array, Array]:
    """Blackwell ``sm_100+`` hardware PTX encoder for 32 B/GS NVFP4 SH3 bitstreams.

    Encodes ``[N, 16, 3]`` float16 SH3 coefficients into contiguous ``[N, 8]`` uint32
    (32 bytes/Gaussian) + ``[1]`` float32 global decode scale ``s_dec`` using native
    ``cvt.rn.satfinite.e4m3x2.f32``, ``cvt.rn.satfinite.e2m1x2.f32``, and 256-bit
    ``st.global.v8.b32``. Bit-exact with :func:`splatax.experimental.render._sh_codec._compress_sh3_nvfp4`.
    """
    c_f16 = jnp.asarray(coeffs_f16, dtype=jnp.float16).reshape((-1, 16, 3))
    n_gauss = int(c_f16.shape[0])
    if n_gauss == 0:
        return jnp.zeros((0, 8), dtype=jnp.uint32), jnp.ones((1,), dtype=jnp.float32)

    shn = c_f16[:, 1:16, :].astype(jnp.float32)
    vis = jnp.asarray(opacities, dtype=jnp.float32) >= 0.005
    amax_vis = jnp.max(jnp.where(vis[:, None, None], jnp.abs(shn), jnp.float32(0.0)))
    amax_all = jnp.max(jnp.abs(shn))
    amax = jnp.where(jnp.any(vis), amax_vis, amax_all)
    s_dec = jnp.maximum(amax / jnp.float32(6.0 * 448.0), jnp.float32(1e-12)).astype(jnp.float32)
    s_dec_1d = s_dec.reshape((1,))
    c_1d = c_f16.reshape((-1,))
    block = 256

    def kernel(c_ref, s_ref, out_ref):
        bid_arg = mgpu_program_id(0)

        @plgpu.inline_mgpu(
            arg_types=(_REF_RO, _REF_RO, _REF_WO, plgpu.Layout.WG_SPLAT),
            return_type=(),
        )
        def _encode(ctx, c_ir, s_ir, out_ir, bid_fa):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid = _extract_splat(bid_fa)
            i_i32 = arith.addi(arith.muli(bid, arith.constant(i32, block)), tid_i32)

            if_in = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, i_i32, arith.constant(i32, n_gauss))
            )
            with ir.InsertionPoint(if_in.then_block):
                i_i64 = arith.extsi(i64, i_i32)
                c0_f = arith.constant(f32, 0.0)
                c1_f = arith.constant(f32, 1.0)
                c6_f = arith.constant(f32, 6.0)
                c8_i32 = arith.constant(i32, 8)
                c16_i32 = arith.constant(i32, 16)
                c24_i32 = arith.constant(i32, 24)
                m_u16 = arith.constant(i32, 0xFFFF)
                m_u8 = arith.constant(i32, 0xFF)

                s_dec_v = memref_d.load(s_ir, [arith.constant(idx_ty, 0)])
                inv_6_sdec = arith.divf(c1_f, arith.mulf(c6_f, s_dec_v))

                base_c64 = arith.muli(i_i64, arith.constant(i64, 48))
                raw_w: list[ir.Value] = []
                for blk in range(6):
                    off64 = (
                        base_c64 if blk == 0 else arith.addi(base_c64, arith.constant(i64, blk * 8))
                    )
                    raw_w.extend(_ptx_ld_global_v4_f16_as_i32(c_ir, off64))

                # Unpack 45 higher-order SH coeffs (indices 3..47 in flat [16, 3] f16)
                ch_vals: list[list[ir.Value]] = [[], [], []]
                for flat_idx in range(3, 48):
                    wv = raw_w[flat_idx // 2]
                    val = _ptx_half2_get(wv, (flat_idx & 1) == 1)
                    ch_vals[flat_idx % 3].append(val)

                ch_amax: list[ir.Value] = []
                for ch in range(3):
                    mx_v = c0_f
                    for v in ch_vals[ch]:
                        mx_v = _fmax(mx_v, _ptx_abs(v))
                    ch_amax.append(mx_v)

                sc_rg_u16 = _ptx_cvt_e4m3x2_f32(
                    arith.mulf(ch_amax[0], inv_6_sdec),
                    arith.mulf(ch_amax[1], inv_6_sdec),
                )
                sc_b0_u16 = _ptx_cvt_e4m3x2_f32(arith.mulf(ch_amax[2], inv_6_sdec), c0_f)

                w0 = raw_w[0]
                w1 = arith.ori(arith.andi(raw_w[1], m_u16), arith.shli(sc_rg_u16, c16_i32))
                srg_h2 = _ptx_cvt_f16x2_e4m3x2_from_u32(w1, high_half=True)
                eff_sc = [
                    arith.mulf(_ptx_half2_get(srg_h2, False), s_dec_v),
                    arith.mulf(_ptx_half2_get(srg_h2, True), s_dec_v),
                    arith.mulf(_ptx_cvt_f32_e4m3_byte0(sc_b0_u16), s_dec_v),
                ]
                inv_sc = [
                    arith.select(
                        arith.cmpf(arith.CmpFPredicate.OGT, es, c0_f),
                        arith.divf(
                            c1_f,
                            arith.select(arith.cmpf(arith.CmpFPredicate.OGT, es, c0_f), es, c1_f),
                        ),
                        c0_f,
                    )
                    for es in eff_sc
                ]

                def _enc_pair(a_v: ir.Value, b_v: ir.Value) -> ir.Value:
                    return _ptx_cvt_e2m1x2_f32(a_v, b_v)

                r_n = [arith.mulf(v, inv_sc[0]) for v in ch_vals[0]]
                g_n = [arith.mulf(v, inv_sc[1]) for v in ch_vals[1]]
                b_n = [arith.mulf(v, inv_sc[2]) for v in ch_vals[2]]

                rp = [_enc_pair(r_n[2 * p], r_n[2 * p + 1]) for p in range(7)]
                gp = [_enc_pair(g_n[2 * p], g_n[2 * p + 1]) for p in range(7)]
                bp = [_enc_pair(b_n[2 * p], b_n[2 * p + 1]) for p in range(7)]
                rg15 = _enc_pair(r_n[14], g_n[14])
                b15 = _enc_pair(b_n[14], c0_f)

                def _pack4(
                    b0_v: ir.Value, b1_v: ir.Value, b2_v: ir.Value, b3_v: ir.Value
                ) -> ir.Value:
                    return arith.ori(
                        arith.ori(b0_v, arith.shli(b1_v, c8_i32)),
                        arith.ori(arith.shli(b2_v, c16_i32), arith.shli(b3_v, c24_i32)),
                    )

                w2 = _pack4(arith.andi(sc_b0_u16, m_u8), rp[0], rp[1], rp[2])
                w3 = _pack4(rp[3], rp[4], rp[5], rp[6])
                w4 = _pack4(gp[0], gp[1], gp[2], gp[3])
                w5 = _pack4(gp[4], gp[5], gp[6], rg15)
                w6 = _pack4(bp[0], bp[1], bp[2], bp[3])
                w7 = _pack4(bp[4], bp[5], bp[6], b15)

                out_base64 = arith.shli(i_i64, arith.constant(i64, 3))
                _ptx_st_global_v8_i32((w0, w1, w2, w3, w4, w5, w6, w7), out_ir, out_base64)
                scf.yield_([])

        _encode(c_ref, s_ref, out_ref, bid_arg)

    packed = mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_gauss * 8,), jnp.uint32),
        grid=(cdiv(n_gauss, block),),
        num_threads=2,
        pdl_launch=True,
    )(c_1d, s_dec_1d)
    return packed.reshape((n_gauss, 8)), s_dec_1d


__all__ = [
    "compress_sh3_nvfp4_pallas",
    "infer_proj_sh_pallas",
    "infer_rasterize_macro16_pallas",
    "infer_rasterize_rgbt_f16_pallas",
]
