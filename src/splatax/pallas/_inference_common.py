# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared FP16, SH, and culling MLIR helpers for Pallas fused inference."""

from __future__ import annotations

import math

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    llvm,
    math as math_d,
    memref as memref_d,
    scf,
)

from .._constants import (
    ALPHA_THRESHOLD,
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
    _memref_ptr,
    _ptx_abs,
    _ptx_ex2_approx,
    _ptx_ex2_approx_f16,
    _ptx_lg2_approx,
    _ptx_rcp_approx,
    _ptx_rsqrt_approx,
    _ptx_sqrt_approx,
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
