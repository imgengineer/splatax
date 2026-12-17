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
    _ptx_abs,
    _ptx_bar_red_or_cta,
    _ptx_brev,
    _ptx_clz,
    _ptx_cp_async_16,
    _ptx_cp_async_16_u32,
    _ptx_cp_async_commit,
    _ptx_cp_async_wait_all,
    _ptx_ex2_approx,
    _ptx_ex2_approx_f16,
    _ptx_ld_global_v4_f32,
    _ptx_ld_global_v4_i32,
    _ptx_ld_shared_f32,
    _ptx_ld_shared_i32,
    _ptx_ld_shared_v4_f32,
    _ptx_lg2_approx,
    _ptx_rcp_approx,
    _ptx_rcp_rn,
    _ptx_rsqrt_approx,
    _ptx_shfl_idx_i32,
    _ptx_sqrt_approx,
    _ptx_st_global_cs_v8_f32,
    _ptx_st_global_v2_f32,
    _ptx_st_global_v2_i32,
    _ptx_st_global_v4_f32,
    _ptx_st_global_v8_f32,
    _ptx_st_shared_i32,
    _ptx_vote_ballot,
    _smem_addr_u32,
    _smem_base_u32,
    mgpu_build_tile_order_lpt,
    mgpu_build_tile_worklist_splitk,
    mgpu_call,
    mgpu_planar_snake_2d,
    mgpu_program_id,
)

_LN2: float = 0.6931471805599453
_NEG_LOG2E: float = -1.4426950408889634
_NEG_HALF_LOG2E: float = -0.5 * 1.4426950408889634

# Conservative float32 rounding margins for 8x4 warp-rect culling (matching rasterize.py / CuTe)
_CULL_Q_MAX: float = 1.0e4
_CULL_SIGMA_REL: float = 4.0e-6
_CULL_SIGMA_ABS: float = 1.0e-3
_CULL_EXTENT_REL: float = 2.0e-3
_CULL_EXTENT_ABS: float = 1.0e-3


# ---------------------------------------------------------------------------
# PTX / MLIR Helpers (half2 packing/unpacking, vectorized f16 I/O, culling)
# ---------------------------------------------------------------------------


def _ptx_half2_pack(x: ir.Value, y: ir.Value) -> ir.Value:
    """Pack two ``f32`` values into a single packed ``f16x2`` ``i32`` (1-op Hopper/Blackwell)."""
    return llvm.inline_asm(
        ir.IntegerType.get_signless(32),
        [x, y],
        "cvt.rn.f16x2.f32 $0, $2, $1;",
        "=r,f,f",
        has_side_effects=False,
    )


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
    return arith.maxnumf(a, b)


def _fmin(a: ir.Value, b: ir.Value) -> ir.Value:
    return arith.minnumf(a, b)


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


def _mlir_cull_limit_f16_safe(c0: ir.Value, c1: ir.Value, c2: ir.Value, op: ir.Value) -> ir.Value:
    """Compute conservative culling sigma limit safe for FP16 packing (overflow -> +inf, op<=0 -> -inf)."""
    f32 = ir.F32Type.get()
    c0_f = arith.constant(f32, 0.0)
    c1_f = arith.constant(f32, 1.0)
    c_inf = arith.constant(f32, math.inf)
    c_ninf = arith.constant(f32, -math.inf)

    cc = arith.mulf(c0, c2)
    det = arith.subf(cc, arith.mulf(c1, c1))
    inv = _ptx_rcp_approx(det)
    s2_num = math_d.fma(
        arith.constant(f32, float(2.0 * math.log(2.0))),
        _ptx_lg2_approx(arith.mulf(op, arith.constant(f32, float(1.0 / ALPHA_THRESHOLD)))),
        arith.constant(f32, float(2.0 * _CULL_SIGMA_ABS)),
    )
    s2_den = math_d.fma(arith.constant(f32, float(-_CULL_SIGMA_REL)), arith.mulf(cc, inv), c1_f)
    s2 = arith.mulf(s2_num, _ptx_rcp_approx(s2_den))
    pos_def = arith.andi(
        arith.andi(
            arith.cmpf(arith.CmpFPredicate.OGT, c0, c0_f),
            arith.cmpf(arith.CmpFPredicate.OGT, det, c0_f),
        ),
        arith.cmpf(arith.CmpFPredicate.OLT, cc, arith.mulf(arith.constant(f32, _CULL_Q_MAX), det)),
    )
    # Extra 0.3% margin covers FP16 round-to-nearest (<=0.05% rel error); >65504 rounds to +inf (safe).
    half_s2 = arith.mulf(arith.constant(f32, float(0.5 * (1.0 + _CULL_EXTENT_REL + 3.0e-3))), s2)
    lim_pos = arith.select(pos_def, half_s2, c_inf)
    return arith.select(arith.cmpf(arith.CmpFPredicate.OGT, op, c0_f), lim_pos, c_ninf)


def _mlir_ellipse_min_sigma_le_pair_x(
    mx: ir.Value,
    my: ir.Value,
    c0: ir.Value,
    c1: ir.Value,
    c2: ir.Value,
    op: ir.Value | None,
    cx: ir.Value,
    cy: ir.Value,
    hx_half: float,
    hy: float,
    x_shift: float = 2.0,
    *,
    limit_override: ir.Value | None = None,
    scaled_conic: bool = False,
) -> tuple[ir.Value, ir.Value]:
    """Conservative exact ellipse culling for left/right half-warp boxes sharing ``cy`` and ``hy``.

    When ``scaled_conic=True``, ``(c0, c1, c2)`` carry pre-scaled log2-exponent coefficients
    ``(-0.5*LOG2E*a, -LOG2E*b, -0.5*LOG2E*c)`` and ``limit_override`` carries ``-LOG2E*limit``.
    """
    f32 = ir.F32Type.get()
    c05_f = arith.constant(f32, 0.5)
    c_inf = arith.constant(f32, math.inf)

    if limit_override is not None:
        limit = limit_override
    else:
        assert op is not None
        limit = _mlir_cull_limit_f16_safe(c0, c1, c2, op)
    if scaled_conic:
        lim_valid = arith.cmpf(arith.CmpFPredicate.OLT, limit, arith.constant(f32, 1.0e30))
        unbounded = arith.cmpf(arith.CmpFPredicate.OEQ, limit, arith.constant(f32, -math.inf))
    else:
        lim_valid = arith.cmpf(arith.CmpFPredicate.OGT, limit, arith.constant(f32, -1.0e30))
        unbounded = arith.cmpf(arith.CmpFPredicate.OEQ, limit, c_inf)

    def _clamp(v: ir.Value, lo: ir.Value, hi: ir.Value) -> ir.Value:
        return arith.minnumf(arith.maxnumf(v, lo), hi)

    c_hy = arith.constant(f32, float(hy + _CULL_EXTENT_ABS))
    y_min = arith.subf(cy, c_hy)
    y_max = arith.addf(cy, c_hy)
    ye = _clamp(my, y_min, y_max)
    c1_eff = arith.mulf(c05_f, c1) if scaled_conic else c1
    c1_inv_c2 = arith.mulf(c1_eff, _ptx_rcp_approx(c2))
    c1_inv_c0 = arith.mulf(c1_eff, _ptx_rcp_approx(c0))
    px_h_base = math_d.fma(c1_inv_c0, arith.subf(my, ye), mx)
    c_hx = arith.constant(f32, float(hx_half + _CULL_EXTENT_ABS))

    def _hit_half(shift: float) -> ir.Value:
        cx_h = arith.addf(cx, arith.constant(f32, shift))
        x_min = arith.subf(cx_h, c_hx)
        x_max = arith.addf(cx_h, c_hx)
        xe = _clamp(mx, x_min, x_max)
        py_v = _clamp(math_d.fma(c1_inv_c2, arith.subf(mx, xe), my), y_min, y_max)
        px_h = _clamp(px_h_base, x_min, x_max)
        dx = arith.subf(mx, px_h)
        dy = arith.subf(my, py_v)
        if scaled_conic:
            e_min = math_d.fma(
                dx,
                math_d.fma(c0, dx, arith.mulf(c1, dy)),
                arith.mulf(arith.mulf(c2, dy), dy),
            )
            in_ell = arith.cmpf(arith.CmpFPredicate.OGE, e_min, limit)
        else:
            diag = math_d.fma(c0, arith.mulf(dx, dx), arith.mulf(c2, arith.mulf(dy, dy)))
            s_min = math_d.fma(c1, arith.mulf(dx, dy), arith.mulf(c05_f, diag))
            in_ell = arith.cmpf(arith.CmpFPredicate.OLE, s_min, limit)
        return arith.andi(lim_valid, arith.ori(unbounded, in_ell))

    return _hit_half(-x_shift), _hit_half(x_shift)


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
    prescaled_e: bool = False,
    alive_always_true: bool = False,
) -> list[ir.Value]:
    """Evaluate one Gaussian contribution for one pixel; returns ``[alive, r, g, b, T]``."""
    f32 = ir.F32Type.get()
    c0_f = arith.constant(f32, 0.0)
    c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
    c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
    c_t_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))

    if prescaled_e:
        # ``sig`` already holds e_raw = -LOG2E * sigma; ex2.approx.ftz.f32 flushes e_raw < -126
        # to +0.0 without clamping, and ok=(e_raw <= 0.0) rejects negative sigma or NaN.
        e_ok = arith.cmpf(arith.CmpFPredicate.OLE, sig, c0_f)
        ok = e_ok if alive_always_true else arith.andi(alive, e_ok)
        ex = _ptx_ex2_approx_f16(sig) if use_f16 else _ptx_ex2_approx(sig)
    else:
        c_neg20 = arith.constant(f32, -20.0)
        c_neg_log2e = arith.constant(f32, float(_NEG_LOG2E))
        e_ok = arith.cmpf(arith.CmpFPredicate.OGE, sig, c0_f)
        ok = e_ok if alive_always_true else arith.andi(alive, e_ok)
        e = arith.select(ok, _fmax(arith.mulf(sig, c_neg_log2e), c_neg20), c_neg20)
        ex = _ptx_ex2_approx_f16(e) if use_f16 else _ptx_ex2_approx(e)
    alpha = _fmin(arith.mulf(op_k, ex), c_max_alpha)
    hit = arith.andi(ok, arith.cmpf(arith.CmpFPredicate.OGE, alpha, c_alpha_thr))
    fac = arith.mulf(alpha, T)
    next_T = arith.subf(T, fac)
    keep = arith.andi(hit, arith.cmpf(arith.CmpFPredicate.OGT, next_T, c_t_thr))
    nal = arith.select(hit, keep, alive)

    if_keep = scf.IfOp(keep, [f32] * 4, has_else=True)
    with ir.InsertionPoint(if_keep.then_block):
        cr, cg, cb = load_rgb_fn()
        scf.yield_(
            [
                math_d.fma(cr, fac, r),
                math_d.fma(cg, fac, g),
                math_d.fma(cb, fac, b),
                next_T,
            ]
        )
    with ir.InsertionPoint(if_keep.else_block):
        scf.yield_([r, g, b, T])
    return [nal, *list(if_keep.results)]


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
    skip_culled_writes: bool = False,
    tile_count_spec: tuple[int, int, int, bool] | None = None,
    skip_soa_when_aos: bool = False,
    block_aabb: Array | None = None,
) -> tuple[Array, ...]:
    """Zero-unpack fused projection + SH evaluation for GaussianInferenceScene."""
    n_gauss = int(qso_packed.shape[0])
    has_tc = tile_count_spec is not None
    if n_gauss == 0:
        empty_res: tuple[Array, ...] = (
            jnp.zeros((1, 0, 2), dtype=jnp.int32),
            jnp.zeros((1, 0, 2), dtype=jnp.float32),
            jnp.zeros((1, 0), dtype=jnp.float32),
            jnp.zeros((1, 0, 3), dtype=jnp.float32),
            jnp.zeros((1, 0), dtype=jnp.float32),
            jnp.zeros((1, 0, 8 if return_aos else 3), dtype=jnp.float32),
        )
        if has_tc:
            return (*empty_res, jnp.zeros((1, 0), dtype=jnp.int32))
        return empty_res

    width_i = int(width)
    height_i = int(height)
    eps2d_f = float(eps2d)
    near_f = float(near_plane)
    far_f = float(far_plane)
    rclip_f = float(radius_clip)
    cmode = int(color_mode)
    write_aos = bool(return_aos)
    skip_culled = bool(skip_culled_writes)
    omit_soa = bool(write_aos and skip_soa_when_aos)
    omit_rad = bool(omit_soa and has_tc)
    n_out = 7 if has_tc else 6
    if has_tc:
        from .isect import _mlir_accutile_count_3dgs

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
    else:
        raise ValueError(f"Unsupported color_mode={cmode}")

    n_color_in = len(extra_in)
    has_aabb = block_aabb is not None
    if has_aabb:
        assert block_aabb is not None
        extra_in.append(block_aabb.astype(jnp.float32).reshape(-1))

    n_in = 4 + len(extra_in)
    num_bases = (eff_deg + 1) * (eff_deg + 1) if cmode != 0 else 0
    block = 128
    use_bw_v8 = _is_blackwell()
    stream_hint = ".L1::evict_first.L2::256B"

    def kernel(*k_refs):
        in_refs = k_refs[:n_in]
        out_refs = k_refs[n_in:]
        bid_arg = mgpu_program_id(0)

        @plgpu.inline_mgpu(
            arg_types=(
                *((_REF_RO,) * n_in),
                *((_REF_WO,) * n_out),
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run(ctx, *ir_args):
            del ctx
            means_ir, qso_ir, vm_ir, k_ir = ir_args[:4]
            color_irs = ir_args[4 : 4 + n_color_in]
            aabb_ir = ir_args[4 + n_color_in] if has_aabb else None
            rad_o, m2d_o, dep_o, con_o, opa_o, last_o = ir_args[n_in : n_in + 6]
            tc_o = ir_args[n_in + 6] if has_tc else None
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

                i2_64 = arith.shli(i_i64, arith.constant(i64, 1))
                i3 = arith.muli(i_idx, c3_idx)

                def _emit_culled_writes() -> None:
                    if not omit_rad:
                        _ptx_st_global_v2_i32(c0_i32, c0_i32, rad_o, i2_64)
                    if has_tc:
                        assert tc_o is not None
                        memref_d.store(c0_i32, tc_o, [i_idx])
                    if not skip_culled:
                        if not omit_soa:
                            _ptx_st_global_v2_f32(c0_f, c0_f, m2d_o, i2_64)
                            memref_d.store(c0_f, con_o, [i3])
                            memref_d.store(c0_f, con_o, [arith.addi(i3, c1_idx)])
                            memref_d.store(c0_f, con_o, [arith.addi(i3, c2_idx)])
                            memref_d.store(c0_f, opa_o, [i_idx])
                        memref_d.store(c0_f, dep_o, [i_idx])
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

                def _emit_per_gaussian() -> None:
                    # Load only viewmat row 2 for early depth culling (frees 8 live regs across cull).
                    R20 = memref_d.load(vm_ir, [arith.constant(idx_ty, 8)])
                    R21 = memref_d.load(vm_ir, [arith.constant(idx_ty, 9)])
                    R22 = memref_d.load(vm_ir, [arith.constant(idx_ty, 10)])
                    t2 = memref_d.load(vm_ir, [arith.constant(idx_ty, 11)])

                    # Coalesced planar means read
                    mx = memref_d.load(means_ir, [i_idx])
                    my = memref_d.load(
                        means_ir, [arith.addi(arith.constant(idx_ty, n_gauss), i_idx)]
                    )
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
                            arith.CmpFPredicate.OGE,
                            opac_v,
                            arith.constant(f32, float(ALPHA_THRESHOLD)),
                        )

                        inner_tys = [i1, i32, i32, f32, f32, f32, f32, f32]
                        if_op = scf.IfOp(ok_op, inner_tys, has_else=True)
                        with ir.InsertionPoint(if_op.then_block):
                            R00 = memref_d.load(vm_ir, [arith.constant(idx_ty, 0)])
                            R01 = memref_d.load(vm_ir, [arith.constant(idx_ty, 1)])
                            R02 = memref_d.load(vm_ir, [arith.constant(idx_ty, 2)])
                            t0 = memref_d.load(vm_ir, [arith.constant(idx_ty, 3)])
                            R10 = memref_d.load(vm_ir, [arith.constant(idx_ty, 4)])
                            R11 = memref_d.load(vm_ir, [arith.constant(idx_ty, 5)])
                            R12 = memref_d.load(vm_ir, [arith.constant(idx_ty, 6)])
                            t1 = memref_d.load(vm_ir, [arith.constant(idx_ty, 7)])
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

                            # T = R @ M (27 FMAs), then C = T @ T^T (18 FMAs) = 45 FMAs (-18 vs R@M@M^T@R^T).
                            t00 = math_d.fma(R00, m00, math_d.fma(R01, m10, arith.mulf(R02, m20)))
                            t01 = math_d.fma(R00, m01, math_d.fma(R01, m11, arith.mulf(R02, m21)))
                            t02 = math_d.fma(R00, m02, math_d.fma(R01, m12, arith.mulf(R02, m22)))
                            t10 = math_d.fma(R10, m00, math_d.fma(R11, m10, arith.mulf(R12, m20)))
                            t11 = math_d.fma(R10, m01, math_d.fma(R11, m11, arith.mulf(R12, m21)))
                            t12 = math_d.fma(R10, m02, math_d.fma(R11, m12, arith.mulf(R12, m22)))
                            t20 = math_d.fma(R20, m00, math_d.fma(R21, m10, arith.mulf(R22, m20)))
                            t21 = math_d.fma(R20, m01, math_d.fma(R21, m11, arith.mulf(R22, m21)))
                            t22 = math_d.fma(R20, m02, math_d.fma(R21, m12, arith.mulf(R22, m22)))

                            cc00 = math_d.fma(t00, t00, math_d.fma(t01, t01, arith.mulf(t02, t02)))
                            cc01 = math_d.fma(t00, t10, math_d.fma(t01, t11, arith.mulf(t02, t12)))
                            cc02 = math_d.fma(t00, t20, math_d.fma(t01, t21, arith.mulf(t02, t22)))
                            cc11 = math_d.fma(t10, t10, math_d.fma(t11, t11, arith.mulf(t12, t12)))
                            cc12 = math_d.fma(t10, t20, math_d.fma(t11, t21, arith.mulf(t12, t22)))
                            cc22 = math_d.fma(t20, t20, math_d.fma(t21, t21, arith.mulf(t22, t22)))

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
                            rz = _ptx_rcp_rn(safe_tz)
                            rz2 = arith.mulf(rz, rz)
                            wf = arith.constant(f32, float(width_i))
                            hf = arith.constant(f32, float(height_i))
                            inv_fx = _ptx_rcp_rn(fx)
                            inv_fy = _ptx_rcp_rn(fy)
                            tan_fovx = arith.mulf(arith.constant(f32, 0.5 * width_i), inv_fx)
                            tan_fovy = arith.mulf(arith.constant(f32, 0.5 * height_i), inv_fy)
                            c03_f = arith.constant(f32, 0.3)
                            lim_xp = math_d.fma(
                                c03_f, tan_fovx, arith.mulf(arith.subf(wf, cx), inv_fx)
                            )
                            lim_xn = math_d.fma(c03_f, tan_fovx, arith.mulf(cx, inv_fx))
                            lim_yp = math_d.fma(
                                c03_f, tan_fovy, arith.mulf(arith.subf(hf, cy), inv_fy)
                            )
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
                                inv_det = _ptx_rcp_rn(det_blur)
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
                                [
                                    d_res[0],
                                    d_res[1],
                                    d_res[2],
                                    u2d,
                                    v2d,
                                    d_res[3],
                                    d_res[4],
                                    d_res[5],
                                ]
                            )
                        with ir.InsertionPoint(if_op.else_block):
                            scf.yield_([c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f])

                        scf.yield_([*list(if_op.results), opac_v])
                    with ir.InsertionPoint(if_vz.else_block):
                        scf.yield_([c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f])

                    valid, rx_i, ry_i, u2d, v2d, con0, con1, con2, opac = list(if_vz.results)
                    if_st = scf.IfOp(valid, [], has_else=True)
                    with ir.InsertionPoint(if_st.else_block):
                        _emit_culled_writes()
                        scf.yield_([])

                    def _emit_dep_sh_out() -> None:
                        memref_d.store(tz, dep_o, [i_idx])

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
                            # Reload viewmat from L1 broadcast only for visible Gaussians so its
                            # 12 registers never stay live across the projection/culling stage.
                            sR00 = memref_d.load(vm_ir, [arith.constant(idx_ty, 0)])
                            sR01 = memref_d.load(vm_ir, [arith.constant(idx_ty, 1)])
                            sR02 = memref_d.load(vm_ir, [arith.constant(idx_ty, 2)])
                            st0 = memref_d.load(vm_ir, [arith.constant(idx_ty, 3)])
                            sR10 = memref_d.load(vm_ir, [arith.constant(idx_ty, 4)])
                            sR11 = memref_d.load(vm_ir, [arith.constant(idx_ty, 5)])
                            sR12 = memref_d.load(vm_ir, [arith.constant(idx_ty, 6)])
                            st1 = memref_d.load(vm_ir, [arith.constant(idx_ty, 7)])
                            c05_f = arith.constant(f32, 0.5)
                            if cmode in (3, 4) and eff_deg >= 1:
                                # On-demand SH basis evaluation from (sx, sy, sz) avoids holding
                                # 16 live bv floats alongside the 8 packed SH words (-12 regs!).
                                oc0 = arith.negf(
                                    math_d.fma(
                                        sR00, st0, math_d.fma(sR10, st1, arith.mulf(R20, t2))
                                    )
                                )
                                oc1 = arith.negf(
                                    math_d.fma(
                                        sR01, st0, math_d.fma(sR11, st1, arith.mulf(R21, t2))
                                    )
                                )
                                oc2 = arith.negf(
                                    math_d.fma(
                                        sR02, st0, math_d.fma(sR12, st1, arith.mulf(R22, t2))
                                    )
                                )
                                dx_s = arith.subf(mx, oc0)
                                dy_s = arith.subf(my, oc1)
                                dz_s = arith.subf(mz, oc2)
                                d2_s = math_d.fma(
                                    dx_s, dx_s, math_d.fma(dy_s, dy_s, arith.mulf(dz_s, dz_s))
                                )
                                d_inv_s = _ptx_rsqrt_approx(_fmax(d2_s, arith.constant(f32, 1e-12)))
                                sh_x = arith.mulf(dx_s, d_inv_s)
                                sh_y = arith.mulf(dy_s, d_inv_s)
                                sh_z = arith.mulf(dz_s, d_inv_s)

                                def _eval_bv(k_i: int) -> ir.Value:
                                    if k_i == 0:
                                        return arith.constant(f32, float(SH_C0))
                                    if k_i == 1:
                                        return arith.mulf(arith.constant(f32, float(-_C1)), sh_y)
                                    if k_i == 2:
                                        return arith.mulf(arith.constant(f32, float(_C1)), sh_z)
                                    if k_i == 3:
                                        return arith.mulf(arith.constant(f32, float(-_C1)), sh_x)
                                    if k_i == 4:
                                        return arith.mulf(
                                            arith.constant(f32, float(_C2_0)),
                                            arith.mulf(sh_x, sh_y),
                                        )
                                    if k_i == 5:
                                        return arith.mulf(
                                            arith.constant(f32, float(-_C2_0)),
                                            arith.mulf(sh_y, sh_z),
                                        )
                                    if k_i == 6:
                                        return math_d.fma(
                                            arith.constant(f32, float(_C2_2)),
                                            arith.mulf(sh_z, sh_z),
                                            arith.constant(f32, float(-_C2_2B)),
                                        )
                                    if k_i == 7:
                                        return arith.mulf(
                                            arith.constant(f32, float(-_C2_0)),
                                            arith.mulf(sh_x, sh_z),
                                        )
                                    if k_i == 8:
                                        return arith.mulf(
                                            arith.constant(f32, float(_C2_4)),
                                            arith.subf(
                                                arith.mulf(sh_x, sh_x), arith.mulf(sh_y, sh_y)
                                            ),
                                        )
                                    xx_l = arith.mulf(sh_x, sh_x)
                                    yy_l = arith.mulf(sh_y, sh_y)
                                    zz_l = arith.mulf(sh_z, sh_z)
                                    c1_l = arith.subf(xx_l, yy_l)
                                    if k_i == 9:
                                        s1_l = arith.mulf(c2_f, arith.mulf(sh_x, sh_y))
                                        s2_l = math_d.fma(sh_x, s1_l, arith.mulf(sh_y, c1_l))
                                        return arith.mulf(arith.constant(f32, float(_C3_0)), s2_l)
                                    if k_i == 10:
                                        s1_l = arith.mulf(c2_f, arith.mulf(sh_x, sh_y))
                                        return arith.mulf(
                                            arith.mulf(arith.constant(f32, float(_C3_1)), sh_z),
                                            s1_l,
                                        )
                                    if k_i == 11:
                                        q32_l = math_d.fma(
                                            arith.constant(f32, float(_C3_2A)),
                                            zz_l,
                                            arith.constant(f32, float(_C3_2B)),
                                        )
                                        return arith.mulf(q32_l, sh_y)
                                    if k_i == 12:
                                        return arith.mulf(
                                            sh_z,
                                            math_d.fma(
                                                arith.constant(f32, float(_C3_3A)),
                                                zz_l,
                                                arith.constant(f32, float(-_C3_3B)),
                                            ),
                                        )
                                    if k_i == 13:
                                        q32_l = math_d.fma(
                                            arith.constant(f32, float(_C3_2A)),
                                            zz_l,
                                            arith.constant(f32, float(_C3_2B)),
                                        )
                                        return arith.mulf(q32_l, sh_x)
                                    if k_i == 14:
                                        return arith.mulf(
                                            arith.mulf(arith.constant(f32, float(_C3_1)), sh_z),
                                            c1_l,
                                        )
                                    s1_l = arith.mulf(c2_f, arith.mulf(sh_x, sh_y))
                                    c2_l = arith.subf(
                                        arith.mulf(sh_x, c1_l), arith.mulf(sh_y, s1_l)
                                    )
                                    return arith.mulf(arith.constant(f32, float(_C3_0)), c2_l)

                                bv = []
                            else:
                                bv = _mlir_eval_sh_bases_0_to_3(
                                    mx,
                                    my,
                                    mz,
                                    sR00,
                                    sR01,
                                    sR02,
                                    st0,
                                    sR10,
                                    sR11,
                                    sR12,
                                    st1,
                                    R20,
                                    R21,
                                    R22,
                                    t2,
                                    eff_deg,
                                )

                                def _eval_bv(k_i: int) -> ir.Value:
                                    return bv[k_i]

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
                                    b0 = memref_d.load(
                                        p_u32_ir, [arith.index_cast(idx_ty, base0_64)]
                                    )
                                    b4 = memref_d.load(
                                        p_u32_ir, [arith.index_cast(idx_ty, base1_64)]
                                    )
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
                                            f32,
                                            memref_d.load(d_sc_ir, [arith.constant(idx_ty, s_idx)]),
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
                                    bv1 = _eval_bv(1)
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
                                        bvk = _eval_bv(k_idx)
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
                                                uco,
                                                _ld_sc(16 + k_idx),
                                                16.0,
                                                1.0 / 112.0,
                                                -8.0 / 7.0,
                                            ),
                                            acc_co,
                                        )
                                        acc_cg = math_d.fma(
                                            bvk,
                                            _mlir_decode_ho_u(
                                                ucg,
                                                _ld_sc(32 + k_idx),
                                                16.0,
                                                1.0 / 112.0,
                                                -8.0 / 7.0,
                                            ),
                                            acc_cg,
                                        )

                                y_sub_cg = arith.subf(acc_y, acc_cg)
                                rgb_r = _fmax(arith.addf(y_sub_cg, acc_co), c0_f)
                                rgb_g = _fmax(arith.addf(acc_y, acc_cg), c0_f)
                                rgb_b = _fmax(arith.subf(y_sub_cg, acc_co), c0_f)
                            else:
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
                                        arith.andi(
                                            arith.shrui(b0, arith.constant(i32, 16)), c_0x7ff
                                        ),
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
                                            f32,
                                            memref_d.load(d_sc_ir, [arith.constant(idx_ty, k_idx)]),
                                        )
                                        acc_y = math_d.fma(
                                            _eval_bv(k_idx),
                                            _mlir_decode_ho_u(
                                                uy, sc_k, 4.0, 1.0 / 124.0, -32.0 / 31.0
                                            ),
                                            acc_y,
                                        )

                                y_sub_cg = arith.subf(acc_y, acc_cg)
                                rgb_r = _fmax(arith.addf(y_sub_cg, acc_co), c0_f)
                                rgb_g = _fmax(arith.addf(acc_y, acc_cg), c0_f)
                                rgb_b = _fmax(arith.subf(y_sub_cg, acc_co), c0_f)

                        if write_aos:
                            aos_base = arith.muli(i_i64, arith.constant(i64, 8))
                            rg_f = arith.bitcast(f32, _ptx_half2_pack(rgb_r, rgb_g))
                            c_neg_half_l2e = arith.constant(f32, float(_NEG_HALF_LOG2E))
                            c_neg_l2e = arith.constant(f32, float(_NEG_LOG2E))
                            cull_lim = _mlir_cull_limit_f16_safe(con0, con1, con2, opac)
                            s0_aos = arith.mulf(con0, c_neg_half_l2e)
                            s1_aos = arith.mulf(con1, c_neg_l2e)
                            s2_aos = arith.mulf(con2, c_neg_half_l2e)
                            lim_e = arith.mulf(cull_lim, c_neg_l2e)
                            b0_f = arith.bitcast(f32, _ptx_half2_pack(rgb_b, lim_e))
                            if use_bw_v8:
                                _ptx_st_global_v8_f32(
                                    u2d,
                                    v2d,
                                    s0_aos,
                                    s1_aos,
                                    s2_aos,
                                    opac,
                                    rg_f,
                                    b0_f,
                                    last_o,
                                    aos_base,
                                )
                            else:
                                _ptx_st_global_v4_f32(u2d, v2d, s0_aos, s1_aos, last_o, aos_base)
                                _ptx_st_global_v4_f32(
                                    s2_aos,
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

                    with ir.InsertionPoint(if_st.then_block):
                        if not omit_rad:
                            _ptx_st_global_v2_i32(rx_i, ry_i, rad_o, i2_64)
                        if not omit_soa:
                            _ptx_st_global_v2_f32(u2d, v2d, m2d_o, i2_64)
                            memref_d.store(con0, con_o, [i3])
                            memref_d.store(con1, con_o, [arith.addi(i3, c1_idx)])
                            memref_d.store(con2, con_o, [arith.addi(i3, c2_idx)])
                            memref_d.store(opac, opa_o, [i_idx])
                        if has_tc:
                            assert tile_count_spec is not None and tc_o is not None
                            tc_ts, tc_tw, tc_th, tc_inl = tile_count_spec
                            tc_vis = arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sgt, rx_i, c0_i32),
                                arith.cmpi(arith.CmpIPredicate.sgt, ry_i, c0_i32),
                            )
                            if_tc = scf.IfOp(tc_vis, [i32], has_else=True)
                            with ir.InsertionPoint(if_tc.then_block):
                                scf.yield_(
                                    [
                                        _mlir_accutile_count_3dgs(
                                            u2d,
                                            v2d,
                                            con0,
                                            con1,
                                            con2,
                                            opac,
                                            tile_size=tc_ts,
                                            tile_width=tc_tw,
                                            tile_height=tc_th,
                                            inline_meta=tc_inl,
                                        )
                                    ]
                                )
                            with ir.InsertionPoint(if_tc.else_block):
                                scf.yield_([c0_i32])
                            tc_val = if_tc.results[0]
                            memref_d.store(tc_val, tc_o, [i_idx])
                            if skip_culled:
                                if_ht = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, tc_val, c0_i32))
                                with ir.InsertionPoint(if_ht.then_block):
                                    _emit_dep_sh_out()
                                    scf.yield_([])
                            else:
                                _emit_dep_sh_out()
                        else:
                            _emit_dep_sh_out()
                        scf.yield_([])

                if has_aabb:
                    assert aabb_ir is not None
                    b8_i64 = arith.muli(arith.extsi(i64, bid), arith.constant(i64, 8))
                    min_x, min_y, min_z, rmax = _ptx_ld_global_v4_f32(aabb_ir, b8_i64)
                    max_x, max_y, max_z, _aabb_pad = _ptx_ld_global_v4_f32(
                        aabb_ir, arith.addi(b8_i64, arith.constant(i64, 4))
                    )
                    is_empty_b = arith.cmpf(arith.CmpFPredicate.OLT, rmax, c0_f)
                    is_valid_b = arith.cmpf(
                        arith.CmpFPredicate.OLT, rmax, arith.constant(f32, 1.0e30)
                    )

                    def _p_max(nx: ir.Value, ny: ir.Value, nz: ir.Value) -> ir.Value:
                        px = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGE, nx, c0_f), max_x, min_x
                        )
                        py = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGE, ny, c0_f), max_y, min_y
                        )
                        pz = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGE, nz, c0_f), max_z, min_z
                        )
                        return math_d.fma(nx, px, math_d.fma(ny, py, arith.mulf(nz, pz)))

                    def _p_min(nx: ir.Value, ny: ir.Value, nz: ir.Value) -> ir.Value:
                        px = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGE, nx, c0_f), min_x, max_x
                        )
                        py = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGE, ny, c0_f), min_y, max_y
                        )
                        pz = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGE, nz, c0_f), min_z, max_z
                        )
                        return math_d.fma(nx, px, math_d.fma(ny, py, arith.mulf(nz, pz)))

                    bR00, bR01, bR02, bt0 = _ptx_ld_global_v4_f32(vm_ir, arith.constant(i64, 0))
                    bR10, bR11, bR12, bt1 = _ptx_ld_global_v4_f32(vm_ir, arith.constant(i64, 4))
                    bR20, bR21, bR22, bt2 = _ptx_ld_global_v4_f32(vm_ir, arith.constant(i64, 8))

                    tz_max_b = arith.addf(_p_max(bR20, bR21, bR22), bt2)
                    tz_min_b = arith.addf(_p_min(bR20, bR21, bR22), bt2)
                    cull_z_b = arith.ori(
                        arith.ori(
                            arith.cmpf(arith.CmpFPredicate.OLE, tz_max_b, c0_f),
                            arith.cmpf(
                                arith.CmpFPredicate.OLT,
                                tz_max_b,
                                arith.constant(f32, max(0.0, near_f)),
                            ),
                        ),
                        arith.cmpf(arith.CmpFPredicate.OGT, tz_min_b, arith.constant(f32, far_f)),
                    )

                    bfx = memref_d.load(k_ir, [arith.constant(idx_ty, 0)])
                    bfy = memref_d.load(k_ir, [arith.constant(idx_ty, 4)])
                    bcx = memref_d.load(k_ir, [arith.constant(idx_ty, 2)])
                    bcy = memref_d.load(k_ir, [arith.constant(idx_ty, 5)])
                    pos_f_b = arith.andi(
                        arith.cmpf(arith.CmpFPredicate.OGT, bfx, c0_f),
                        arith.cmpf(arith.CmpFPredicate.OGT, bfy, c0_f),
                    )

                    bwf = arith.constant(f32, float(width_i))
                    bhf = arith.constant(f32, float(height_i))
                    binv_fx = _ptx_rcp_rn(bfx)
                    binv_fy = _ptx_rcp_rn(bfy)
                    btan_x = arith.mulf(arith.constant(f32, 0.5 * width_i), binv_fx)
                    btan_y = arith.mulf(arith.constant(f32, 0.5 * height_i), binv_fy)
                    bc03 = arith.constant(f32, 0.3)
                    blim_x = _fmax(
                        _ptx_abs(
                            math_d.fma(bc03, btan_x, arith.mulf(arith.subf(bwf, bcx), binv_fx))
                        ),
                        _ptx_abs(math_d.fma(bc03, btan_x, arith.mulf(bcx, binv_fx))),
                    )
                    blim_y = _fmax(
                        _ptx_abs(
                            math_d.fma(bc03, btan_y, arith.mulf(arith.subf(bhf, bcy), binv_fy))
                        ),
                        _ptx_abs(math_d.fma(bc03, btan_y, arith.mulf(bcy, binv_fy))),
                    )
                    r0n = math_d.fma(bR00, bR00, math_d.fma(bR01, bR01, arith.mulf(bR02, bR02)))
                    r1n = math_d.fma(bR10, bR10, math_d.fma(bR11, bR11, arith.mulf(bR12, bR12)))
                    r2n = math_d.fma(bR20, bR20, math_d.fma(bR21, bR21, arith.mulf(bR22, bR22)))
                    r02 = _ptx_abs(
                        math_d.fma(bR00, bR20, math_d.fma(bR01, bR21, arith.mulf(bR02, bR22)))
                    )
                    r12 = _ptx_abs(
                        math_d.fma(bR10, bR20, math_d.fma(bR11, bR21, arith.mulf(bR12, bR22)))
                    )
                    bKx = math_d.sqrt(
                        math_d.fma(blim_x, math_d.fma(blim_x, r2n, arith.mulf(c2_f, r02)), r0n)
                    )
                    bKy = math_d.sqrt(
                        math_d.fma(blim_y, math_d.fma(blim_y, r2n, arith.mulf(c2_f, r12)), r1n)
                    )
                    e_pad = arith.constant(
                        f32, float(GAUSSIAN_EXTEND * math.sqrt(max(eps2d_f, 0.0)) + 1.01)
                    )
                    pad_x = arith.mulf(arith.mulf(bfx, bKx), rmax)
                    pad_y = arith.mulf(arith.mulf(bfy, bKy), rmax)

                    cL = arith.addf(bcx, e_pad)
                    nLx = math_d.fma(bfx, bR00, arith.mulf(cL, bR20))
                    nLy = math_d.fma(bfx, bR01, arith.mulf(cL, bR21))
                    nLz = math_d.fma(bfx, bR02, arith.mulf(cL, bR22))
                    dL = math_d.fma(bfx, bt0, arith.mulf(cL, bt2))
                    cull_L = arith.cmpf(
                        arith.CmpFPredicate.OLE,
                        arith.addf(arith.addf(_p_max(nLx, nLy, nLz), dL), pad_x),
                        c0_f,
                    )

                    cR = arith.subf(arith.subf(bcx, bwf), e_pad)
                    nRx = math_d.fma(bfx, bR00, arith.mulf(cR, bR20))
                    nRy = math_d.fma(bfx, bR01, arith.mulf(cR, bR21))
                    nRz = math_d.fma(bfx, bR02, arith.mulf(cR, bR22))
                    dR = math_d.fma(bfx, bt0, arith.mulf(cR, bt2))
                    cull_R = arith.cmpf(
                        arith.CmpFPredicate.OGE,
                        arith.subf(arith.addf(_p_min(nRx, nRy, nRz), dR), pad_x),
                        c0_f,
                    )

                    cT = arith.addf(bcy, e_pad)
                    nTx = math_d.fma(bfy, bR10, arith.mulf(cT, bR20))
                    nTy = math_d.fma(bfy, bR11, arith.mulf(cT, bR21))
                    nTz = math_d.fma(bfy, bR12, arith.mulf(cT, bR22))
                    dT = math_d.fma(bfy, bt1, arith.mulf(cT, bt2))
                    cull_T = arith.cmpf(
                        arith.CmpFPredicate.OLE,
                        arith.addf(arith.addf(_p_max(nTx, nTy, nTz), dT), pad_y),
                        c0_f,
                    )

                    cB = arith.subf(arith.subf(bcy, bhf), e_pad)
                    nBx = math_d.fma(bfy, bR10, arith.mulf(cB, bR20))
                    nBy = math_d.fma(bfy, bR11, arith.mulf(cB, bR21))
                    nBz = math_d.fma(bfy, bR12, arith.mulf(cB, bR22))
                    dB = math_d.fma(bfy, bt1, arith.mulf(cB, bt2))
                    cull_B = arith.cmpf(
                        arith.CmpFPredicate.OGE,
                        arith.subf(arith.addf(_p_min(nBx, nBy, nBz), dB), pad_y),
                        c0_f,
                    )

                    cull_fr = arith.ori(arith.ori(cull_L, cull_R), arith.ori(cull_T, cull_B))
                    cull_blk = arith.ori(
                        is_empty_b,
                        arith.andi(is_valid_b, arith.ori(cull_z_b, arith.andi(pos_f_b, cull_fr))),
                    )
                    block_alive = arith.xori(cull_blk, arith.constant(i1, 1))
                    if_blk = scf.IfOp(block_alive, [], has_else=True)
                    with ir.InsertionPoint(if_blk.then_block):
                        _emit_per_gaussian()
                        scf.yield_([])
                    with ir.InsertionPoint(if_blk.else_block):
                        _emit_culled_writes()
                        scf.yield_([])
                else:
                    _emit_per_gaussian()

                scf.yield_([])

        _run(*in_refs, *out_refs, bid_arg)

    out_shapes: list[jax.ShapeDtypeStruct] = [
        jax.ShapeDtypeStruct((1,) if omit_rad else (n_gauss * 2,), jnp.int32),
        jax.ShapeDtypeStruct((1,) if omit_soa else (n_gauss * 2,), jnp.float32),
        jax.ShapeDtypeStruct((n_gauss,), jnp.float32),
        jax.ShapeDtypeStruct((1,) if omit_soa else (n_gauss * 3,), jnp.float32),
        jax.ShapeDtypeStruct((1,) if omit_soa else (n_gauss,), jnp.float32),
        jax.ShapeDtypeStruct((n_gauss * (8 if write_aos else 3),), jnp.float32),
    ]
    if has_tc:
        out_shapes.append(jax.ShapeDtypeStruct((n_gauss,), jnp.int32))

    raw_outs = mgpu_call(
        kernel,
        out_shape=tuple(out_shapes),
        grid=(cdiv(n_gauss, block),),
        uninit_outputs=(skip_culled or omit_soa),
        num_threads=1,
        pdl_launch=True,
    )(means_1d, qso_1d, vm_1d, k_1d, *extra_in)

    radii, means2d, depths, conics, opacities, last_out = raw_outs[:6]
    base_res: tuple[Array, ...] = (
        radii if omit_rad else radii.reshape(1, n_gauss, 2),
        means2d if omit_soa else means2d.reshape(1, n_gauss, 2),
        depths.reshape(1, n_gauss),
        conics if omit_soa else conics.reshape(1, n_gauss, 3),
        opacities if omit_soa else opacities.reshape(1, n_gauss),
        last_out.reshape(1, n_gauss, 8 if write_aos else 3),
    )
    if has_tc:
        return (*base_res, raw_outs[6].reshape(1, n_gauss))
    return base_res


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


# ---------------------------------------------------------------------------
# Operator 3: infer_rasterize_rgbt_f16_pallas
# ---------------------------------------------------------------------------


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
