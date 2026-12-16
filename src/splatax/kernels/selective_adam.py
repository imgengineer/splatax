# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL selective Adam kernels (single-tensor, fused-6, forward prep, and trainer tail)."""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from cutlass.memory import SmemAllocator
from jax import Array

from .._constants import SH_C0
from ._common import (
    _C1,
    _C2_0,
    _C2_2,
    _C2_2B,
    _C2_4,
    _C3_0,
    _C3_1,
    _C3_2A,
    _C3_2B,
    _C3_3A,
    _C3_3B,
    _C4_0,
    _C4_1,
    _C4_2A,
    _C4_2B,
    _C4_3A,
    _C4_3B,
    _C4_4A,
    _C4_4B,
    _fns_b32,
    _ld_global_v4_f32,
    _sigmoid,
)

_INV_SH_C0 = 1.0 / SH_C0
_SHN_CS_MAX_ROWS_BLACKWELL = 524_288


@functools.lru_cache(maxsize=1)
def _is_blackwell() -> bool:
    """Return True when targeting NVIDIA Blackwell (sm_100+, e.g. RTX 5090 sm_120)."""
    try:
        cc = jax.devices("gpu")[0].compute_capability
        return int(str(cc).split(".")[0]) >= 10
    except Exception:
        return False


@cute.jit
def _load_f32_opt_cs(t: cute.Tensor, idx, use_cs: cutlass.Constexpr) -> cute.Float32:
    if cutlass.const_expr(use_cs):
        return cute.arch.load(t.iterator + idx, cutlass.Float32, cop="cs")
    return t[idx]


@cute.jit
def _adam_update_elem_pmv(
    p: cute.Tensor,
    m: cute.Tensor,
    v: cute.Tensor,
    idx,
    pv: cute.Float32,
    m_old: cute.Float32,
    v_old: cute.Float32,
    gv: cute.Float32,
    lr_val: cute.Float32,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
    use_cs: cutlass.Constexpr,
):
    if gv != cute.Float32(0.0) or m_old != cute.Float32(0.0) or v_old != cute.Float32(0.0):
        mv = b1 * m_old + one_m_b1 * gv
        vv = b2 * v_old + one_m_b2 * gv * gv
        pv_new = pv - lr_val * mv * cute.arch.rcp_approx(cute.sqrt(vv) + eps)
        if cutlass.const_expr(use_cs):
            cute.arch.store(p.iterator + idx, pv_new, cop="cs")
            cute.arch.store(m.iterator + idx, mv, cop="cs")
            cute.arch.store(v.iterator + idx, vv, cop="cs")
        else:
            p[idx] = pv_new
            m[idx] = mv
            v[idx] = vv


@cute.jit
def _finish_shn_wave(
    p_shN: cute.Tensor,
    m_shN: cute.Tensor,
    v_shN: cute.Tensor,
    s_bv: cute.Tensor,
    s_vo: cute.Tensor,
    s_c: cute.Tensor,
    k_w,
    g_w,
    pv_w: cute.Float32,
    mv_w: cute.Float32,
    vv_w: cute.Float32,
    hvo_mask,
    lr_shn: cute.Float32,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
    bv_stride: cutlass.Constexpr,
    sm_stride: cutlass.Constexpr,
    need_dir_grad: cutlass.Constexpr,
    use_shn_cs: cutlass.Constexpr,
):
    r_w = k_w // 45
    col_w = k_w - r_w * 45
    gv_w = cute.Float32(0.0)
    if (hvo_mask & (cutlass.Uint32(1) << cutlass.Uint32(r_w))) != cutlass.Uint32(0):
        if cutlass.const_expr(need_dir_grad):
            s_c[r_w * sm_stride + col_w] = pv_w
        band_w = col_w // 3
        ch_w = col_w - band_w * 3
        gv_w = s_bv[r_w * bv_stride + band_w] * s_vo[r_w * 3 + ch_w]
    _adam_update_elem_pmv(
        p_shN,
        m_shN,
        v_shN,
        g_w,
        pv_w,
        mv_w,
        vv_w,
        gv_w,
        lr_shn,
        b1,
        b2,
        one_m_b1,
        one_m_b2,
        eps,
        use_shn_cs,
    )


@cute.jit
def _adam_update_elem(
    p: cute.Tensor,
    m: cute.Tensor,
    v: cute.Tensor,
    idx,
    gv: cute.Float32,
    lr_val: cute.Float32,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
):
    mv = b1 * m[idx] + one_m_b1 * gv
    vv = b2 * v[idx] + one_m_b2 * gv * gv
    p[idx] = p[idx] - lr_val * mv * cute.arch.rcp_approx(cute.sqrt(vv) + eps)
    m[idx] = mv
    v[idx] = vv


@cute.jit
def _adam_update_elem_pv(
    p: cute.Tensor,
    m: cute.Tensor,
    v: cute.Tensor,
    idx,
    pv: cute.Float32,
    gv: cute.Float32,
    lr_val: cute.Float32,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
):
    mv = b1 * m[idx] + one_m_b1 * gv
    vv = b2 * v[idx] + one_m_b2 * gv * gv
    p[idx] = pv - lr_val * mv * cute.arch.rcp_approx(cute.sqrt(vv) + eps)
    m[idx] = mv
    v[idx] = vv


@cute.jit
def _adam_update_elem_cs(
    p: cute.Tensor,
    m: cute.Tensor,
    v: cute.Tensor,
    idx,
    gv: cute.Float32,
    lr_val: cute.Float32,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
):
    m_old = cute.arch.load(m.iterator + idx, cutlass.Float32, cop="cs")
    v_old = cute.arch.load(v.iterator + idx, cutlass.Float32, cop="cs")
    if gv != cute.Float32(0.0) or m_old != cute.Float32(0.0) or v_old != cute.Float32(0.0):
        pv = cute.arch.load(p.iterator + idx, cutlass.Float32, cop="cs")
        mv = b1 * m_old + one_m_b1 * gv
        vv = b2 * v_old + one_m_b2 * gv * gv
        pv_new = pv - lr_val * mv * cute.arch.rcp_approx(cute.sqrt(vv) + eps)
        cute.arch.store(p.iterator + idx, pv_new, cop="cs")
        cute.arch.store(m.iterator + idx, mv, cop="cs")
        cute.arch.store(v.iterator + idx, vv, cop="cs")


@cute.jit
def _adam_update_elem_cs_pv(
    p: cute.Tensor,
    m: cute.Tensor,
    v: cute.Tensor,
    idx,
    pv: cute.Float32,
    gv: cute.Float32,
    lr_val: cute.Float32,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
):
    """``_adam_update_elem_cs`` for a parameter value ``pv`` that the caller has already loaded."""
    m_old = cute.arch.load(m.iterator + idx, cutlass.Float32, cop="cs")
    v_old = cute.arch.load(v.iterator + idx, cutlass.Float32, cop="cs")
    if gv != cute.Float32(0.0) or m_old != cute.Float32(0.0) or v_old != cute.Float32(0.0):
        mv = b1 * m_old + one_m_b1 * gv
        vv = b2 * v_old + one_m_b2 * gv * gv
        pv_new = pv - lr_val * mv * cute.arch.rcp_approx(cute.sqrt(vv) + eps)
        cute.arch.store(p.iterator + idx, pv_new, cop="cs")
        cute.arch.store(m.iterator + idx, mv, cop="cs")
        cute.arch.store(v.iterator + idx, vv, cop="cs")


@cute.jit
def _compute_sh_bases_from_unit_dir(
    x: cute.Float32,
    y: cute.Float32,
    z: cute.Float32,
    bv: cute.Tensor,
    degree: cutlass.Constexpr,
):
    """Compute real SH bases bv[1..(degree+1)^2-1] from a unit view direction (x, y, z)."""
    bv[1] = cute.Float32(-_C1) * y
    bv[2] = cute.Float32(_C1) * z
    bv[3] = cute.Float32(-_C1) * x
    if cutlass.const_expr(degree >= 2):
        xx = x * x
        yy = y * y
        zz = z * z
        xy = x * y
        yz = y * z
        xz = x * z
        c1 = xx - yy
        s1 = cute.Float32(2.0) * xy
        bv[4] = cute.Float32(_C2_0) * xy
        bv[5] = cute.Float32(-_C2_0) * yz
        bv[6] = cute.Float32(_C2_2) * zz - cute.Float32(_C2_2B)
        bv[7] = cute.Float32(-_C2_0) * xz
        bv[8] = cute.Float32(_C2_4) * c1
        if cutlass.const_expr(degree >= 3):
            c2 = x * c1 - y * s1
            s2 = x * s1 + y * c1
            bv[9] = cute.Float32(_C3_0) * s2
            bv[10] = cute.Float32(_C3_1) * z * s1
            bv[11] = (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * y
            bv[12] = z * (cute.Float32(_C3_3A) * zz - cute.Float32(_C3_3B))
            bv[13] = (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * x
            bv[14] = cute.Float32(_C3_1) * z * c1
            bv[15] = cute.Float32(_C3_0) * c2
            if cutlass.const_expr(degree >= 4):
                c3 = x * c2 - y * s2
                s3 = x * s2 + y * c2
                bv[16] = cute.Float32(_C4_0) * s3
                bv[17] = cute.Float32(_C4_1) * z * s2
                bv[18] = (cute.Float32(_C4_2A) * zz - cute.Float32(_C4_2B)) * s1
                bv[19] = z * (cute.Float32(_C4_3A) * zz + cute.Float32(_C4_3B)) * y
                bv[20] = cute.Float32(_C4_4A) * zz * (
                    cute.Float32(_C3_3A) * zz - cute.Float32(_C3_3B)
                ) - cute.Float32(_C4_4B) * (cute.Float32(_C2_2) * zz - cute.Float32(_C2_2B))
                bv[21] = z * (cute.Float32(_C4_3A) * zz + cute.Float32(_C4_3B)) * x
                bv[22] = (cute.Float32(_C4_2A) * zz - cute.Float32(_C4_2B)) * c1
                bv[23] = cute.Float32(_C4_1) * z * c2
                bv[24] = cute.Float32(_C4_0) * c3


@cute.jit
def _sh_dir_grad_from_vb(
    x: cute.Float32,
    y: cute.Float32,
    z: cute.Float32,
    vb: cute.Tensor,
    g: cute.Tensor,
    degree: cutlass.Constexpr,
):
    """Write to ``g[0..2]`` the gradient of ``sum_k vb[k] * Y_k`` (bands 1 and up) w.r.t. the
    unit view direction ``(x, y, z)``. Same terms as the SH backward kernels of ``sh.py``."""
    gx = cute.Float32(0.0)
    gy = cute.Float32(0.0)
    gz = cute.Float32(0.0)
    gy += cute.Float32(-_C1) * vb[1]
    gz += cute.Float32(_C1) * vb[2]
    gx += cute.Float32(-_C1) * vb[3]
    if cutlass.const_expr(degree >= 2):
        xx = x * x
        yy = y * y
        zz = z * z
        xy = x * y
        yz = y * z
        xz = x * z
        c1 = xx - yy
        s1 = cute.Float32(2.0) * xy
        gx += cute.Float32(_C2_0) * y * vb[4]
        gy += cute.Float32(_C2_0) * x * vb[4]
        gy += cute.Float32(-_C2_0) * z * vb[5]
        gz += cute.Float32(-_C2_0) * y * vb[5]
        gz += cute.Float32(2.0 * _C2_2) * z * vb[6]
        gx += cute.Float32(-_C2_0) * z * vb[7]
        gz += cute.Float32(-_C2_0) * x * vb[7]
        gx += cute.Float32(2.0 * _C2_4) * x * vb[8]
        gy += cute.Float32(-2.0 * _C2_4) * y * vb[8]
        if cutlass.const_expr(degree >= 3):
            c2 = x * c1 - y * s1
            s2 = x * s1 + y * c1
            gx += cute.Float32(3.0 * _C3_0) * s1 * vb[9]
            gy += cute.Float32(3.0 * _C3_0) * c1 * vb[9]
            gx += cute.Float32(2.0 * _C3_1) * yz * vb[10]
            gy += cute.Float32(2.0 * _C3_1) * xz * vb[10]
            gz += cute.Float32(_C3_1) * s1 * vb[10]
            gy += (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * vb[11]
            gz += cute.Float32(2.0 * _C3_2A) * yz * vb[11]
            gz += (cute.Float32(3.0 * _C3_3A) * zz - cute.Float32(_C3_3B)) * vb[12]
            gx += (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * vb[13]
            gz += cute.Float32(2.0 * _C3_2A) * xz * vb[13]
            gx += cute.Float32(2.0 * _C3_1) * xz * vb[14]
            gy += cute.Float32(-2.0 * _C3_1) * yz * vb[14]
            gz += cute.Float32(_C3_1) * c1 * vb[14]
            gx += cute.Float32(3.0 * _C3_0) * c1 * vb[15]
            gy += cute.Float32(-3.0 * _C3_0) * s1 * vb[15]
            if cutlass.const_expr(degree >= 4):
                gx += cute.Float32(4.0 * _C4_0) * s2 * vb[16]
                gy += cute.Float32(4.0 * _C4_0) * c2 * vb[16]
                gx += cute.Float32(3.0 * _C4_1) * z * s1 * vb[17]
                gy += cute.Float32(3.0 * _C4_1) * z * c1 * vb[17]
                gz += cute.Float32(_C4_1) * s2 * vb[17]
                f18 = cute.Float32(_C4_2A) * zz - cute.Float32(_C4_2B)
                gx += cute.Float32(2.0) * f18 * y * vb[18]
                gy += cute.Float32(2.0) * f18 * x * vb[18]
                gz += cute.Float32(2.0 * _C4_2A) * z * s1 * vb[18]
                gy += z * (cute.Float32(_C4_3A) * zz + cute.Float32(_C4_3B)) * vb[19]
                gz += (cute.Float32(3.0 * _C4_3A) * zz + cute.Float32(_C4_3B)) * y * vb[19]
                gz += (
                    cute.Float32(4.0 * _C4_4A * _C3_3A) * zz * z
                    - cute.Float32(2.0 * (_C4_4A * _C3_3B + _C4_4B * _C2_2)) * z
                ) * vb[20]
                gx += z * (cute.Float32(_C4_3A) * zz + cute.Float32(_C4_3B)) * vb[21]
                gz += (cute.Float32(3.0 * _C4_3A) * zz + cute.Float32(_C4_3B)) * x * vb[21]
                gx += cute.Float32(2.0) * f18 * x * vb[22]
                gy += cute.Float32(-2.0) * f18 * y * vb[22]
                gz += cute.Float32(2.0 * _C4_2A) * z * c1 * vb[22]
                gx += cute.Float32(3.0 * _C4_1) * z * c1 * vb[23]
                gy += cute.Float32(-3.0 * _C4_1) * z * s1 * vb[23]
                gz += cute.Float32(_C4_1) * c2 * vb[23]
                gx += cute.Float32(4.0 * _C4_0) * c2 * vb[24]
                gy += cute.Float32(-4.0 * _C4_0) * s2 * vb[24]
    g[0] = gx
    g[1] = gy
    g[2] = gz


# ---------------------------------------------------------------------------
# 1. Single-tensor SelectiveAdam (element-parallel for small rows, warp-row >= 16)
# ---------------------------------------------------------------------------


@cute.kernel
def _selective_adam_kernel(
    param: cute.Tensor,
    grad: cute.Tensor,
    exp_avg: cute.Tensor,
    exp_avg_sq: cute.Tensor,
    valid: cute.Tensor,
    lr_t: cute.Tensor,
    n_elems: int,
    row_dim: cutlass.Constexpr,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
    has_valid: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    idx = bidx * 256 + tid
    if idx < n_elems:
        active = True
        if cutlass.const_expr(has_valid):
            active = valid[idx // row_dim] != 0
        if active:
            g = grad[idx]
            m = b1 * exp_avg[idx] + one_m_b1 * g
            v = b2 * exp_avg_sq[idx] + one_m_b2 * g * g
            param[idx] = param[idx] - lr_t[0] * m / (cute.sqrt(v) + eps)
            exp_avg[idx] = m
            exp_avg_sq[idx] = v


@cute.kernel
def _selective_adam_warprow_kernel(
    param: cute.Tensor,
    grad: cute.Tensor,
    exp_avg: cute.Tensor,
    exp_avg_sq: cute.Tensor,
    valid: cute.Tensor,
    lr_t: cute.Tensor,
    n_rows: int,
    row_dim: cutlass.Constexpr,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
    has_valid: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5
    g_row = bidx * 8 + warp
    if g_row < n_rows:
        active = True
        if cutlass.const_expr(has_valid):
            active = valid[g_row] != 0
        if active:
            lr_val = lr_t[0]
            row_off = g_row * row_dim
            j = lane
            while j < row_dim:
                idx = row_off + j
                gv = cute.arch.load(grad.iterator + idx, cutlass.Float32, cop="cs")
                _adam_update_elem_cs(
                    param, exp_avg, exp_avg_sq, idx, gv, lr_val, b1, b2, one_m_b1, one_m_b2, eps
                )
                j += 32


@cute.jit
def launch_selective_adam(
    stream: cuda.CUstream,
    param: cute.Tensor,
    grad: cute.Tensor,
    exp_avg: cute.Tensor,
    exp_avg_sq: cute.Tensor,
    valid: cute.Tensor,
    lr_t: cute.Tensor,
    *,
    n_elems: int,
    n_rows: int,
    row_dim: cutlass.Constexpr,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
    has_valid: cutlass.Constexpr,
):
    if cutlass.const_expr(row_dim >= 16):
        _selective_adam_warprow_kernel(
            param,
            grad,
            exp_avg,
            exp_avg_sq,
            valid,
            lr_t,
            n_rows,
            row_dim,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
            has_valid,
        ).launch(grid=[(n_rows + 7) // 8, 1, 1], block=[256, 1, 1], stream=stream)
    else:
        _selective_adam_kernel(
            param,
            grad,
            exp_avg,
            exp_avg_sq,
            valid,
            lr_t,
            n_elems,
            row_dim,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
            has_valid,
        ).launch(grid=[(n_elems + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_selective_adam_call(
    n_elems: int,
    n_rows: int,
    row_dim: int,
    b1: float,
    b2: float,
    eps: float,
    has_valid: bool,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_selective_adam,
        compile_key=launch_selective_adam,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((n_elems,), jnp.float32),
            jax.ShapeDtypeStruct((n_elems,), jnp.float32),
            jax.ShapeDtypeStruct((n_elems,), jnp.float32),
        ),
        input_output_aliases={0: 0, 2: 1, 3: 2},
        use_static_tensors=True,
        vmap_method="sequential",
        n_elems=n_elems,
        n_rows=n_rows,
        row_dim=row_dim,
        b1=b1,
        b2=b2,
        one_m_b1=float(1.0 - b1),
        one_m_b2=float(1.0 - b2),
        eps=eps,
        has_valid=has_valid,
    )


def selective_adam_cute(
    param: Array,
    param_grad: Array,
    exp_avg: Array,
    exp_avg_sq: Array,
    valid: Array | None,
    lr: float | Array,
    b1: float,
    b2: float,
    eps: float,
) -> tuple[Array, Array, Array]:
    """Run CuTe selective Adam update on flat float32 buffers with in-place buffer aliasing."""
    n_rows = int(param.shape[0])
    n_elems = int(param.size)
    if n_elems == 0:
        return param, exp_avg, exp_avg_sq
    row_dim = n_elems // max(n_rows, 1)
    has_valid = valid is not None
    valid_arg = (
        jnp.zeros((1,), dtype=jnp.int8) if not has_valid else valid.astype(jnp.int8).reshape(-1)
    )
    lr_arr = jnp.asarray(lr, dtype=jnp.float32).reshape(1)
    call = _get_selective_adam_call(
        n_elems, n_rows, row_dim, float(b1), float(b2), float(eps), has_valid
    )
    p_out, m_out, v_out = call(
        param.astype(jnp.float32).reshape(-1),
        param_grad.astype(jnp.float32).reshape(-1),
        exp_avg.astype(jnp.float32).reshape(-1),
        exp_avg_sq.astype(jnp.float32).reshape(-1),
        valid_arg,
        lr_arr,
    )
    return (
        p_out.reshape(param.shape).astype(param.dtype),
        m_out.reshape(exp_avg.shape).astype(exp_avg.dtype),
        v_out.reshape(exp_avg_sq.shape).astype(exp_avg_sq.dtype),
    )


# ---------------------------------------------------------------------------
# 2. General 6-tensor fused SelectiveAdam (CTA-per-32-rows + warp-row for >8D)
# ---------------------------------------------------------------------------


@cute.jit
def _fused6_update_tensor(
    p: cute.Tensor,
    g: cute.Tensor,
    m: cute.Tensor,
    v: cute.Tensor,
    s_vis: cute.Tensor,
    lr_val: cute.Float32,
    g_base,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
    e_val: cutlass.Constexpr,
    d_val: cutlass.Constexpr,
    tid,
    lane,
    warp,
):
    if cutlass.const_expr(e_val > 0):
        if cutlass.const_expr(d_val <= 8):
            total_t = 32 * d_val
            if tid < total_t:
                r = tid // d_val
                if s_vis[r] != 0:
                    idx = g_base * d_val + tid
                    _adam_update_elem(p, m, v, idx, g[idx], lr_val, b1, b2, one_m_b1, one_m_b2, eps)
        else:
            for step in cutlass.range_constexpr(4):
                r = warp + step * 8
                if s_vis[r] != 0:
                    row_off = (g_base + r) * d_val
                    j = lane
                    while j < d_val:
                        idx = row_off + j
                        _adam_update_elem_cs(
                            p, m, v, idx, g[idx], lr_val, b1, b2, one_m_b1, one_m_b2, eps
                        )
                        j += 32


@cute.kernel
def _selective_adam_fused6_kernel(
    p0: cute.Tensor,
    g0: cute.Tensor,
    m0: cute.Tensor,
    v0: cute.Tensor,
    p1: cute.Tensor,
    g1: cute.Tensor,
    m1: cute.Tensor,
    v1: cute.Tensor,
    p2: cute.Tensor,
    g2: cute.Tensor,
    m2: cute.Tensor,
    v2: cute.Tensor,
    p3: cute.Tensor,
    g3: cute.Tensor,
    m3: cute.Tensor,
    v3: cute.Tensor,
    p4: cute.Tensor,
    g4: cute.Tensor,
    m4: cute.Tensor,
    v4: cute.Tensor,
    p5: cute.Tensor,
    g5: cute.Tensor,
    m5: cute.Tensor,
    v5: cute.Tensor,
    valid: cute.Tensor,
    lrs: cute.Tensor,  # [6] f32
    n_rows: int,
    e0: cutlass.Constexpr,
    e1: cutlass.Constexpr,
    e2: cutlass.Constexpr,
    e3: cutlass.Constexpr,
    e4: cutlass.Constexpr,
    e5: cutlass.Constexpr,
    d0: cutlass.Constexpr,
    d1: cutlass.Constexpr,
    d2: cutlass.Constexpr,
    d3: cutlass.Constexpr,
    d4: cutlass.Constexpr,
    d5: cutlass.Constexpr,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5
    g_base = bidx * 32

    smem = SmemAllocator()
    s_vis = smem.allocate_tensor(cutlass.Int32, cute.make_layout(32))
    s_any = smem.allocate_tensor(cutlass.Int32, cute.make_layout(1))

    if tid < 32:
        g = g_base + tid
        vis_i = cutlass.Int32(1) if (g < n_rows and valid[g] != 0) else cutlass.Int32(0)
        s_vis[tid] = vis_i
        any_v = cute.arch.vote_any_sync(vis_i != 0)
        if tid == 0:
            s_any[0] = cutlass.Int32(1) if any_v else cutlass.Int32(0)
    cute.arch.sync_threads()

    if s_any[0] != 0:
        _fused6_update_tensor(
            p0,
            g0,
            m0,
            v0,
            s_vis,
            lrs[0],
            g_base,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
            e0,
            d0,
            tid,
            lane,
            warp,
        )
        _fused6_update_tensor(
            p1,
            g1,
            m1,
            v1,
            s_vis,
            lrs[1],
            g_base,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
            e1,
            d1,
            tid,
            lane,
            warp,
        )
        _fused6_update_tensor(
            p2,
            g2,
            m2,
            v2,
            s_vis,
            lrs[2],
            g_base,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
            e2,
            d2,
            tid,
            lane,
            warp,
        )
        _fused6_update_tensor(
            p3,
            g3,
            m3,
            v3,
            s_vis,
            lrs[3],
            g_base,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
            e3,
            d3,
            tid,
            lane,
            warp,
        )
        _fused6_update_tensor(
            p4,
            g4,
            m4,
            v4,
            s_vis,
            lrs[4],
            g_base,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
            e4,
            d4,
            tid,
            lane,
            warp,
        )
        _fused6_update_tensor(
            p5,
            g5,
            m5,
            v5,
            s_vis,
            lrs[5],
            g_base,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
            e5,
            d5,
            tid,
            lane,
            warp,
        )


@cute.jit
def launch_selective_adam_fused6(
    stream: cuda.CUstream,
    p0: cute.Tensor,
    g0: cute.Tensor,
    m0: cute.Tensor,
    v0: cute.Tensor,
    p1: cute.Tensor,
    g1: cute.Tensor,
    m1: cute.Tensor,
    v1: cute.Tensor,
    p2: cute.Tensor,
    g2: cute.Tensor,
    m2: cute.Tensor,
    v2: cute.Tensor,
    p3: cute.Tensor,
    g3: cute.Tensor,
    m3: cute.Tensor,
    v3: cute.Tensor,
    p4: cute.Tensor,
    g4: cute.Tensor,
    m4: cute.Tensor,
    v4: cute.Tensor,
    p5: cute.Tensor,
    g5: cute.Tensor,
    m5: cute.Tensor,
    v5: cute.Tensor,
    valid: cute.Tensor,
    lrs: cute.Tensor,
    *,
    n_rows: int,
    e0: cutlass.Constexpr,
    e1: cutlass.Constexpr,
    e2: cutlass.Constexpr,
    e3: cutlass.Constexpr,
    e4: cutlass.Constexpr,
    e5: cutlass.Constexpr,
    d0: cutlass.Constexpr,
    d1: cutlass.Constexpr,
    d2: cutlass.Constexpr,
    d3: cutlass.Constexpr,
    d4: cutlass.Constexpr,
    d5: cutlass.Constexpr,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
):
    total = e0 + e1 + e2 + e3 + e4 + e5
    if total > 0 and n_rows > 0:
        l0 = cute.make_layout(max(e0, 1))
        l1 = cute.make_layout(max(e1, 1))
        l2 = cute.make_layout(max(e2, 1))
        l3 = cute.make_layout(max(e3, 1))
        l4 = cute.make_layout(max(e4, 1))
        l5 = cute.make_layout(max(e5, 1))
        _selective_adam_fused6_kernel(
            cute.make_tensor(p0.iterator, l0),
            cute.make_tensor(g0.iterator, l0),
            cute.make_tensor(m0.iterator, l0),
            cute.make_tensor(v0.iterator, l0),
            cute.make_tensor(p1.iterator, l1),
            cute.make_tensor(g1.iterator, l1),
            cute.make_tensor(m1.iterator, l1),
            cute.make_tensor(v1.iterator, l1),
            cute.make_tensor(p2.iterator, l2),
            cute.make_tensor(g2.iterator, l2),
            cute.make_tensor(m2.iterator, l2),
            cute.make_tensor(v2.iterator, l2),
            cute.make_tensor(p3.iterator, l3),
            cute.make_tensor(g3.iterator, l3),
            cute.make_tensor(m3.iterator, l3),
            cute.make_tensor(v3.iterator, l3),
            cute.make_tensor(p4.iterator, l4),
            cute.make_tensor(g4.iterator, l4),
            cute.make_tensor(m4.iterator, l4),
            cute.make_tensor(v4.iterator, l4),
            cute.make_tensor(p5.iterator, l5),
            cute.make_tensor(g5.iterator, l5),
            cute.make_tensor(m5.iterator, l5),
            cute.make_tensor(v5.iterator, l5),
            valid,
            lrs,
            n_rows,
            e0,
            e1,
            e2,
            e3,
            e4,
            e5,
            d0,
            d1,
            d2,
            d3,
            d4,
            d5,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
        ).launch(grid=[(n_rows + 31) // 32, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_selective_adam_fused6_call(
    shapes: tuple[tuple[int, ...], ...],
    n_rows: int,
    es: tuple[int, ...],
    ds: tuple[int, ...],
    b1: float,
    b2: float,
    eps: float,
):
    from cutlass.jax import cutlass_call

    out_specs_list = []
    aliases: dict[int, int] = {}
    out_idx = 0
    for k, (sh, e) in enumerate(zip(shapes, es, strict=True)):
        if e > 0:
            out_specs_list.extend(jax.ShapeDtypeStruct(sh, jnp.float32) for _ in range(3))
            aliases[4 * k] = out_idx
            aliases[4 * k + 2] = out_idx + 1
            aliases[4 * k + 3] = out_idx + 2
            out_idx += 3
    return cutlass_call(
        launch_selective_adam_fused6,
        compile_key=launch_selective_adam_fused6,
        output_shape_dtype=tuple(out_specs_list),
        input_output_aliases=aliases,
        use_static_tensors=True,
        vmap_method="sequential",
        n_rows=n_rows,
        e0=es[0],
        e1=es[1],
        e2=es[2],
        e3=es[3],
        e4=es[4],
        e5=es[5],
        d0=ds[0],
        d1=ds[1],
        d2=ds[2],
        d3=ds[3],
        d4=ds[4],
        d5=ds[5],
        b1=b1,
        b2=b2,
        one_m_b1=float(1.0 - b1),
        one_m_b2=float(1.0 - b2),
        eps=eps,
    )


def selective_adam_fused6_cute(
    params: tuple[Array, Array, Array, Array, Array, Array],
    grads: tuple[Array, Array, Array, Array, Array, Array],
    exp_avgs: tuple[Array, Array, Array, Array, Array, Array],
    exp_avg_sqs: tuple[Array, Array, Array, Array, Array, Array],
    valid: Array,
    lrs: Array,
    b1: float,
    b2: float,
    eps: float,
) -> tuple[
    tuple[Array, ...],
    tuple[Array, ...],
    tuple[Array, ...],
]:
    """Fused single-launch in-place CuTe SelectiveAdam for all 6 splat parameter tensors."""
    n_rows = int(params[0].shape[0])
    es = tuple(int(p.size) for p in params)
    if n_rows == 0 or sum(es) == 0:
        return params, exp_avgs, exp_avg_sqs
    shapes = tuple(tuple(int(x) for x in p.shape) for p in params)
    ds = tuple(max(e // max(n_rows, 1), 1) for e in es)
    call = _get_selective_adam_fused6_call(shapes, n_rows, es, ds, float(b1), float(b2), float(eps))
    flat_args = []
    for p, g, m, v in zip(params, grads, exp_avgs, exp_avg_sqs, strict=True):
        if p.size == 0:
            flat_args.extend(
                (
                    jnp.zeros((1,), dtype=jnp.float32),
                    jnp.zeros((1,), dtype=jnp.float32),
                    jnp.zeros((1,), dtype=jnp.float32),
                    jnp.zeros((1,), dtype=jnp.float32),
                )
            )
        else:
            flat_args.extend(
                (
                    p if p.dtype == jnp.float32 else p.astype(jnp.float32),
                    g if g.dtype == jnp.float32 else g.astype(jnp.float32),
                    m if m.dtype == jnp.float32 else m.astype(jnp.float32),
                    v if v.dtype == jnp.float32 else v.astype(jnp.float32),
                )
            )
    flat_args.append(valid.astype(jnp.int8).reshape(-1))
    flat_args.append(jnp.asarray(lrs, dtype=jnp.float32).reshape(6))
    outs = call(*flat_args)
    p_outs, m_outs, v_outs = [], [], []
    out_idx = 0
    for p, m, v in zip(params, exp_avgs, exp_avg_sqs, strict=True):
        if p.size == 0:
            p_outs.append(p)
            m_outs.append(m)
            v_outs.append(v)
        else:
            p_outs.append(outs[out_idx].astype(p.dtype))
            m_outs.append(outs[out_idx + 1].astype(m.dtype))
            v_outs.append(outs[out_idx + 2].astype(v.dtype))
            out_idx += 3
    return tuple(p_outs), tuple(m_outs), tuple(v_outs)


# ---------------------------------------------------------------------------
# 3. Fused forward prep: exp(scales) + sigmoid(opacities)
# ---------------------------------------------------------------------------


@cute.kernel
def _prep_scales_opacities_kernel(
    scales_raw: cute.Tensor,
    opacities_raw: cute.Tensor,
    scales_act: cute.Tensor,
    opacities_act: cute.Tensor,
    n_rows: int,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    if i < n_rows:
        b3 = i * 3
        scales_act[b3] = cute.exp(scales_raw[b3])
        scales_act[b3 + 1] = cute.exp(scales_raw[b3 + 1])
        scales_act[b3 + 2] = cute.exp(scales_raw[b3 + 2])
        op = opacities_raw[i]
        if op >= cute.Float32(0.0):
            opacities_act[i] = cute.Float32(1.0) / (cute.Float32(1.0) + cute.exp(-op))
        else:
            ex = cute.exp(op)
            opacities_act[i] = ex / (cute.Float32(1.0) + ex)


@cute.jit
def launch_prep_scales_opacities(
    stream: cuda.CUstream,
    scales_raw: cute.Tensor,
    opacities_raw: cute.Tensor,
    scales_act: cute.Tensor,
    opacities_act: cute.Tensor,
    *,
    n_rows: int,
):
    if n_rows > 0:
        l_s = cute.make_layout(n_rows * 3)
        l_o = cute.make_layout(n_rows)
        _prep_scales_opacities_kernel(
            cute.make_tensor(scales_raw.iterator, l_s),
            cute.make_tensor(opacities_raw.iterator, l_o),
            cute.make_tensor(scales_act.iterator, l_s),
            cute.make_tensor(opacities_act.iterator, l_o),
            n_rows,
        ).launch(grid=[(n_rows + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_prep_scales_opacities_call(
    scales_shape: tuple[int, ...],
    opacities_shape: tuple[int, ...],
    n_rows: int,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_prep_scales_opacities,
        compile_key=launch_prep_scales_opacities,
        output_shape_dtype=(
            jax.ShapeDtypeStruct(scales_shape, jnp.float32),
            jax.ShapeDtypeStruct(opacities_shape, jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_rows=n_rows,
    )


def prep_scales_opacities_cute(scales_raw: Array, opacities_raw: Array) -> tuple[Array, Array]:
    """Compute ``(exp(scales_raw), sigmoid(opacities_raw))`` in a single CuTe kernel launch."""
    n_rows = int(opacities_raw.size)
    if n_rows == 0:
        return jnp.exp(scales_raw), jax.nn.sigmoid(opacities_raw)
    sc = scales_raw if scales_raw.dtype == jnp.float32 else scales_raw.astype(jnp.float32)
    op = opacities_raw if opacities_raw.dtype == jnp.float32 else opacities_raw.astype(jnp.float32)
    call = _get_prep_scales_opacities_call(
        tuple(int(x) for x in sc.shape),
        tuple(int(x) for x in op.shape),
        n_rows,
    )
    return call(sc, op)


# ---------------------------------------------------------------------------
# 4. Fused Trainer tail: vis + stats + exp/sigmoid bwd + SH-N bwd + SelectiveAdam
# ---------------------------------------------------------------------------


@cute.kernel
def _selective_adam_trainer_tail_kernel(
    p_means: cute.Tensor,
    g_means: cute.Tensor,
    m_means: cute.Tensor,
    v_means: cute.Tensor,
    p_scales: cute.Tensor,
    g_scales: cute.Tensor,
    m_scales: cute.Tensor,
    v_scales: cute.Tensor,
    p_quats: cute.Tensor,
    g_quats: cute.Tensor,
    m_quats: cute.Tensor,
    v_quats: cute.Tensor,
    p_opa: cute.Tensor,
    g_opa: cute.Tensor,
    m_opa: cute.Tensor,
    v_opa: cute.Tensor,
    p_sh0: cute.Tensor,
    g_sh0: cute.Tensor,
    m_sh0: cute.Tensor,
    v_sh0: cute.Tensor,
    p_shN: cute.Tensor,
    g_shN: cute.Tensor,
    m_shN: cute.Tensor,
    v_shN: cute.Tensor,
    scales_act: cute.Tensor,
    opa_act: cute.Tensor,
    radii: cute.Tensor,
    o_cam_plus: cute.Tensor,
    raw_2d: cute.Tensor,
    grad2d: cute.Tensor,
    count: cute.Tensor,
    radii_stat: cute.Tensor,
    n_active: cute.Tensor,
    lrs: cute.Tensor,
    g_means_extra: cute.Tensor,
    sh_colors: cute.Tensor,
    n_rows: int,
    d_shN: cutlass.Constexpr,
    sh_degree: cutlass.Constexpr,
    active_bands: cutlass.Constexpr,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
    scale_x: float,
    scale_y: float,
    inv_max_wh: float,
    scale_reg: float,
    opacity_reg: float,
    apply_exp_sigmoid: cutlass.Constexpr,
    load_scales_act: cutlass.Constexpr,
    load_opa_act: cutlass.Constexpr,
    fuse_shN: cutlass.Constexpr,
    fuse_stats: cutlass.Constexpr,
    need_radii_stat: cutlass.Constexpr,
    is_bucketed: cutlass.Constexpr,
    has_means_extra: cutlass.Constexpr,
    fuse_sh_bwd: cutlass.Constexpr,
    load_sh_colors: cutlass.Constexpr,
    dense_scales: cutlass.Constexpr,
    dense_opacities: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
    has_scale_reg: cutlass.Constexpr,
    has_opacity_reg: cutlass.Constexpr,
    projection_updated: cutlass.Constexpr,
    use_shn_cs: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tid & 31
    g_base = bidx * 32

    active_elems: cutlass.Constexpr = active_bands * 3
    need_shn_recon: cutlass.Constexpr = fuse_shN and (d_shN > 0) and (active_bands > 0)
    # With fuse_sh_bwd, g_sh0 holds dL/dcolor and the whole SH backward happens here: the clamp
    # mask and the sh0 gradient, the shN gradient, and the gradient that reaches the means through
    # the view direction. The last one needs every coefficient of a row, which the shN pass loads
    # anyway, so the means are updated after it.
    need_dir_grad: cutlass.Constexpr = fuse_sh_bwd and need_shn_recon
    bv_stride: cutlass.Constexpr = active_bands | 1
    sm_stride: cutlass.Constexpr = active_elems | 1
    mpre_fields: cutlass.Constexpr = 5 if has_means_extra else 4
    f_mpre_m: cutlass.Constexpr = 2 if has_means_extra else 1

    smem = SmemAllocator()
    s_hvo_mask = smem.allocate_tensor(cutlass.Int32, cute.make_layout(1 if need_shn_recon else 1))
    s_means = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(96 if (need_shn_recon and not need_dir_grad) else 1)
    )
    s_vo = smem.allocate_tensor(cutlass.Float32, cute.make_layout(96 if need_shn_recon else 1))
    s_bv = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(32 * bv_stride if need_shn_recon else 1)
    )
    s_dir = smem.allocate_tensor(cutlass.Float32, cute.make_layout(128 if need_dir_grad else 1))
    s_c = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(32 * sm_stride if need_dir_grad else 1)
    )
    s_mpre = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(mpre_fields * 96 if need_dir_grad else 1)
    )

    # 1. Barrier-free per-warp visibility mask (1 int32 word or 2 cache lines of radii)
    g_l = g_base + lane
    in_act_l = g_l < n_rows
    if cutlass.const_expr(is_bucketed):
        in_act_l = in_act_l and (g_l < n_active[0])
    rx_l = cutlass.Int32(0)
    ry_l = cutlass.Int32(0)
    vis_l = False
    if in_act_l:
        if cutlass.const_expr(has_vis_words):
            w_vis = cutlass.Uint32(radii[bidx])
            vis_l = ((w_vis >> cutlass.Uint32(lane)) & cutlass.Uint32(1)) != cutlass.Uint32(0)
        else:
            rx_l = radii[g_l * 2]
            ry_l = radii[g_l * 2 + 1]
            vis_l = (rx_l > 0) and (ry_l > 0)
    vis_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(vis_l))
    eff_dense_scales: cutlass.Constexpr = (dense_scales or has_scale_reg) and (
        not projection_updated
    )
    eff_dense_opa: cutlass.Constexpr = dense_opacities or has_opacity_reg
    act_mask = (
        cutlass.Uint32(cute.arch.vote_ballot_sync(in_act_l))
        if cutlass.const_expr(eff_dense_scales or eff_dense_opa)
        else vis_mask
    )

    if vis_mask != cutlass.Uint32(0):
        n_act = cutlass.Int32(cute.arch.popc(vis_mask))

        # 2. Pass 1 (only when not projection_updated): quats (128) + scales (96) + opa (32).
        # No barrier is needed between Pass 1 and Pass 2.
        if cutlass.const_expr(not projection_updated):
            if tid < 128:
                r = tid >> 2
                if (vis_mask & (cutlass.Uint32(1) << cutlass.Uint32(r))) != cutlass.Uint32(0):
                    idx = g_base * 4 + tid
                    _adam_update_elem(
                        p_quats,
                        m_quats,
                        v_quats,
                        idx,
                        g_quats[idx],
                        lrs[2],
                        b1,
                        b2,
                        one_m_b1,
                        one_m_b2,
                        eps,
                    )
            elif tid < 224:
                t = tid - 128
                r = t // 3
                s_mask = act_mask if cutlass.const_expr(eff_dense_scales) else vis_mask
                if (s_mask & (cutlass.Uint32(1) << cutlass.Uint32(r))) != cutlass.Uint32(0):
                    idx = g_base * 3 + t
                    gv = g_scales[idx]
                    if cutlass.const_expr(has_scale_reg):
                        n_eff_s = (
                            cute.Float32(n_active[0])
                            if cutlass.const_expr(is_bucketed)
                            else cute.Float32(n_rows)
                        )
                        gv = gv + cute.Float32(scale_reg) * cute.arch.rcp_approx(
                            cute.max(cute.Float32(3.0) * n_eff_s, cute.Float32(1.0))
                        )
                    pv_s = p_scales[idx]
                    if cutlass.const_expr(apply_exp_sigmoid):
                        sa = (
                            scales_act[idx]
                            if cutlass.const_expr(load_scales_act)
                            else cute.exp(pv_s)
                        )
                        gv = gv * sa
                    _adam_update_elem_pv(
                        p_scales,
                        m_scales,
                        v_scales,
                        idx,
                        pv_s,
                        gv,
                        lrs[1],
                        b1,
                        b2,
                        one_m_b1,
                        one_m_b2,
                        eps,
                    )
            else:
                if in_act_l if cutlass.const_expr(eff_dense_opa) else vis_l:
                    gv = g_opa[g_l]
                    if cutlass.const_expr(has_opacity_reg):
                        n_eff_o = (
                            cute.Float32(n_active[0])
                            if cutlass.const_expr(is_bucketed)
                            else cute.Float32(n_rows)
                        )
                        gv = gv + cute.Float32(opacity_reg) * cute.arch.rcp_approx(
                            cute.max(n_eff_o, cute.Float32(1.0))
                        )
                    pv_o = p_opa[g_l]
                    if cutlass.const_expr(apply_exp_sigmoid):
                        oa = opa_act[g_l] if cutlass.const_expr(load_opa_act) else _sigmoid(pv_o)
                        gv = gv * oa * (cute.Float32(1.0) - oa)
                    _adam_update_elem_pv(
                        p_opa, m_opa, v_opa, g_l, pv_o, gv, lrs[3], b1, b2, one_m_b1, one_m_b2, eps
                    )

        # 3. Pass 2 (all 8 warps busy in parallel, zero prior barrier):
        #   - tid 0..95:   sh0 Adam (+ clamp & store s_vo)
        #   - tid 96..127: opa Adam (if projection_updated) + DefaultStrategy stats
        #   - tid 128..159 (need_dir_grad): Warp 4 computes s_bv, s_dir & hvo_mask
        #   - tid 160..255 (need_dir_grad): Warps 5..7 stage means state into s_mpre
        #   - tid 128..223 (not need_dir_grad): means Adam (+ store s_means if need_shn_recon)
        if tid < 96:
            r = tid // 3
            if (vis_mask & (cutlass.Uint32(1) << cutlass.Uint32(r))) != cutlass.Uint32(0):
                idx = g_base * 3 + tid
                gv = g_sh0[idx]
                if cutlass.const_expr(fuse_sh_bwd):
                    if cutlass.const_expr(load_sh_colors):
                        if sh_colors[idx] <= cute.Float32(0.0):
                            gv = cute.Float32(0.0)
                    if cutlass.const_expr(need_shn_recon):
                        s_vo[tid] = gv
                    gv = gv * cute.Float32(SH_C0)
                elif cutlass.const_expr(need_shn_recon):
                    s_vo[tid] = gv * cute.Float32(_INV_SH_C0)
                _adam_update_elem(
                    p_sh0, m_sh0, v_sh0, idx, gv, lrs[4], b1, b2, one_m_b1, one_m_b2, eps
                )
        elif tid < 128:
            if cutlass.const_expr(projection_updated):
                if in_act_l if cutlass.const_expr(eff_dense_opa) else vis_l:
                    gv = g_opa[g_l]
                    if cutlass.const_expr(has_opacity_reg):
                        n_eff_o = (
                            cute.Float32(n_active[0])
                            if cutlass.const_expr(is_bucketed)
                            else cute.Float32(n_rows)
                        )
                        gv = gv + cute.Float32(opacity_reg) * cute.arch.rcp_approx(
                            cute.max(n_eff_o, cute.Float32(1.0))
                        )
                    pv_o = p_opa[g_l]
                    if cutlass.const_expr(apply_exp_sigmoid):
                        oa = opa_act[g_l] if cutlass.const_expr(load_opa_act) else _sigmoid(pv_o)
                        gv = gv * oa * (cute.Float32(1.0) - oa)
                    _adam_update_elem_pv(
                        p_opa, m_opa, v_opa, g_l, pv_o, gv, lrs[3], b1, b2, one_m_b1, one_m_b2, eps
                    )
            if cutlass.const_expr(fuse_stats):
                if vis_l:
                    gx = raw_2d[g_l * 2] * scale_x
                    gy = raw_2d[g_l * 2 + 1] * scale_y
                    grad2d[g_l] = grad2d[g_l] + cute.sqrt(gx * gx + gy * gy)
                    count[g_l] = count[g_l] + cute.Float32(1.0)
                    if cutlass.const_expr(need_radii_stat):
                        rmax = cute.Float32(cute.max(rx_l, ry_l)) * inv_max_wh
                        radii_stat[g_l] = cute.max(radii_stat[g_l], rmax)
        elif cutlass.const_expr(need_dir_grad):
            if tid < 160:
                has_vo_r = False
                row3_g = g_l * 3
                if vis_l:
                    vo0 = g_sh0[row3_g]
                    vo1 = g_sh0[row3_g + 1]
                    vo2 = g_sh0[row3_g + 2]
                    if cutlass.const_expr(load_sh_colors):
                        if sh_colors[row3_g] <= cute.Float32(0.0):
                            vo0 = cute.Float32(0.0)
                        if sh_colors[row3_g + 1] <= cute.Float32(0.0):
                            vo1 = cute.Float32(0.0)
                        if sh_colors[row3_g + 2] <= cute.Float32(0.0):
                            vo2 = cute.Float32(0.0)
                    has_vo_r = (
                        vo0 != cute.Float32(0.0)
                        or vo1 != cute.Float32(0.0)
                        or vo2 != cute.Float32(0.0)
                    )
                hvo_m = cutlass.Uint32(cute.arch.vote_ballot_sync(has_vo_r))
                if lane == 0:
                    s_hvo_mask[0] = cutlass.Int32(hvo_m)
                if has_vo_r:
                    dx = p_means[row3_g] + o_cam_plus[0]
                    dy = p_means[row3_g + 1] + o_cam_plus[1]
                    dz = p_means[row3_g + 2] + o_cam_plus[2]
                    n2 = dx * dx + dy * dy + dz * dz
                    inv_n = cute.rsqrt(n2) if n2 > cute.Float32(1e-24) else cute.Float32(0.0)
                    ux = dx * inv_n
                    uy = dy * inv_n
                    uz = dz * inv_n
                    db = lane * 4
                    s_dir[db] = ux
                    s_dir[db + 1] = uy
                    s_dir[db + 2] = uz
                    s_dir[db + 3] = inv_n
                    num_bases: cutlass.Constexpr = (sh_degree + 1) * (sh_degree + 1)
                    bv = cute.make_rmem_tensor(num_bases, cutlass.Float32)
                    _compute_sh_bases_from_unit_dir(ux, uy, uz, bv, sh_degree)
                    bv_sm_base = lane * bv_stride
                    for k_b in cutlass.range_constexpr(1, active_bands + 1):
                        s_bv[bv_sm_base + (k_b - 1)] = bv[k_b]
            else:
                t = tid - 160
                r = t // 3
                if (vis_mask & (cutlass.Uint32(1) << cutlass.Uint32(r))) != cutlass.Uint32(0):
                    idx = g_base * 3 + t
                    s_mpre[t] = g_means[idx]
                    if cutlass.const_expr(has_means_extra):
                        s_mpre[96 + t] = g_means_extra[idx]
                    s_mpre[f_mpre_m * 96 + t] = m_means[idx]
                    s_mpre[(f_mpre_m + 1) * 96 + t] = v_means[idx]
                    s_mpre[(f_mpre_m + 2) * 96 + t] = p_means[idx]
        else:
            if tid < 224:
                t = tid - 128
                r = t // 3
                if (vis_mask & (cutlass.Uint32(1) << cutlass.Uint32(r))) != cutlass.Uint32(0):
                    idx = g_base * 3 + t
                    pv = p_means[idx]
                    if cutlass.const_expr(need_shn_recon):
                        s_means[t] = pv
                    gv = g_means[idx]
                    if cutlass.const_expr(has_means_extra):
                        gv = gv + g_means_extra[idx]
                    mv = b1 * m_means[idx] + one_m_b1 * gv
                    vv = b2 * v_means[idx] + one_m_b2 * gv * gv
                    p_means[idx] = pv - lrs[0] * mv * cute.arch.rcp_approx(cute.sqrt(vv) + eps)
                    m_means[idx] = mv
                    v_means[idx] = vv

        # 4. Pass 3: Compacted 256-thread shN update (3-wave pipelined on full 32x45 slabs)
        hvo_mask = cutlass.Uint32(0)
        if cutlass.const_expr(d_shN > 0):
            if cutlass.const_expr(need_shn_recon):
                cute.arch.sync_threads()
                if cutlass.const_expr(not need_dir_grad):
                    if tid < 32:
                        has_vo_r = False
                        if vis_l:
                            vo0 = s_vo[lane * 3]
                            vo1 = s_vo[lane * 3 + 1]
                            vo2 = s_vo[lane * 3 + 2]
                            has_vo_r = (
                                vo0 != cute.Float32(0.0)
                                or vo1 != cute.Float32(0.0)
                                or vo2 != cute.Float32(0.0)
                            )
                        hvo_m = cutlass.Uint32(cute.arch.vote_ballot_sync(has_vo_r))
                        if lane == 0:
                            s_hvo_mask[0] = cutlass.Int32(hvo_m)
                        if has_vo_r:
                            dx = s_means[lane * 3] + o_cam_plus[0]
                            dy = s_means[lane * 3 + 1] + o_cam_plus[1]
                            dz = s_means[lane * 3 + 2] + o_cam_plus[2]
                            n2 = dx * dx + dy * dy + dz * dz
                            inv_n = (
                                cute.rsqrt(n2) if n2 > cute.Float32(1e-24) else cute.Float32(0.0)
                            )
                            ux = dx * inv_n
                            uy = dy * inv_n
                            uz = dz * inv_n
                            num_bases: cutlass.Constexpr = (sh_degree + 1) * (sh_degree + 1)
                            bv = cute.make_rmem_tensor(num_bases, cutlass.Float32)
                            _compute_sh_bases_from_unit_dir(ux, uy, uz, bv, sh_degree)
                            bv_sm_base = lane * bv_stride
                            for k_b in cutlass.range_constexpr(1, active_bands + 1):
                                s_bv[bv_sm_base + (k_b - 1)] = bv[k_b]
                    cute.arch.sync_threads()
                hvo_mask = cutlass.Uint32(s_hvo_mask[0])

            lr_shn = lrs[5]
            base_off = g_base * d_shN
            if cutlass.const_expr(need_shn_recon and d_shN == 45 and active_elems == 45):
                if n_act == 32:
                    # Full contiguous 32x45 = 1440-float slab: 2 batches of 3 waves in flight.
                    k0 = tid
                    k1 = tid + 256
                    k2 = tid + 512
                    g0 = base_off + k0
                    g1 = base_off + k1
                    g2 = base_off + k2
                    pv0 = _load_f32_opt_cs(p_shN, g0, use_shn_cs)
                    mv0 = _load_f32_opt_cs(m_shN, g0, use_shn_cs)
                    vv0 = _load_f32_opt_cs(v_shN, g0, use_shn_cs)
                    pv1 = _load_f32_opt_cs(p_shN, g1, use_shn_cs)
                    mv1 = _load_f32_opt_cs(m_shN, g1, use_shn_cs)
                    vv1 = _load_f32_opt_cs(v_shN, g1, use_shn_cs)
                    pv2 = _load_f32_opt_cs(p_shN, g2, use_shn_cs)
                    mv2 = _load_f32_opt_cs(m_shN, g2, use_shn_cs)
                    vv2 = _load_f32_opt_cs(v_shN, g2, use_shn_cs)
                    _finish_shn_wave(
                        p_shN,
                        m_shN,
                        v_shN,
                        s_bv,
                        s_vo,
                        s_c,
                        k0,
                        g0,
                        pv0,
                        mv0,
                        vv0,
                        hvo_mask,
                        lr_shn,
                        b1,
                        b2,
                        one_m_b1,
                        one_m_b2,
                        eps,
                        bv_stride,
                        sm_stride,
                        need_dir_grad,
                        use_shn_cs,
                    )
                    _finish_shn_wave(
                        p_shN,
                        m_shN,
                        v_shN,
                        s_bv,
                        s_vo,
                        s_c,
                        k1,
                        g1,
                        pv1,
                        mv1,
                        vv1,
                        hvo_mask,
                        lr_shn,
                        b1,
                        b2,
                        one_m_b1,
                        one_m_b2,
                        eps,
                        bv_stride,
                        sm_stride,
                        need_dir_grad,
                        use_shn_cs,
                    )
                    _finish_shn_wave(
                        p_shN,
                        m_shN,
                        v_shN,
                        s_bv,
                        s_vo,
                        s_c,
                        k2,
                        g2,
                        pv2,
                        mv2,
                        vv2,
                        hvo_mask,
                        lr_shn,
                        b1,
                        b2,
                        one_m_b1,
                        one_m_b2,
                        eps,
                        bv_stride,
                        sm_stride,
                        need_dir_grad,
                        use_shn_cs,
                    )

                    k3 = tid + 768
                    k4 = tid + 1024
                    k5 = tid + 1280
                    g3 = base_off + k3
                    g4 = base_off + k4
                    g5 = base_off + k5
                    pv3 = _load_f32_opt_cs(p_shN, g3, use_shn_cs)
                    mv3 = _load_f32_opt_cs(m_shN, g3, use_shn_cs)
                    vv3 = _load_f32_opt_cs(v_shN, g3, use_shn_cs)
                    pv4 = _load_f32_opt_cs(p_shN, g4, use_shn_cs)
                    mv4 = _load_f32_opt_cs(m_shN, g4, use_shn_cs)
                    vv4 = _load_f32_opt_cs(v_shN, g4, use_shn_cs)
                    pv5 = cute.Float32(0.0)
                    mv5 = cute.Float32(0.0)
                    vv5 = cute.Float32(0.0)
                    if tid < 160:
                        pv5 = _load_f32_opt_cs(p_shN, g5, use_shn_cs)
                        mv5 = _load_f32_opt_cs(m_shN, g5, use_shn_cs)
                        vv5 = _load_f32_opt_cs(v_shN, g5, use_shn_cs)
                    _finish_shn_wave(
                        p_shN,
                        m_shN,
                        v_shN,
                        s_bv,
                        s_vo,
                        s_c,
                        k3,
                        g3,
                        pv3,
                        mv3,
                        vv3,
                        hvo_mask,
                        lr_shn,
                        b1,
                        b2,
                        one_m_b1,
                        one_m_b2,
                        eps,
                        bv_stride,
                        sm_stride,
                        need_dir_grad,
                        use_shn_cs,
                    )
                    _finish_shn_wave(
                        p_shN,
                        m_shN,
                        v_shN,
                        s_bv,
                        s_vo,
                        s_c,
                        k4,
                        g4,
                        pv4,
                        mv4,
                        vv4,
                        hvo_mask,
                        lr_shn,
                        b1,
                        b2,
                        one_m_b1,
                        one_m_b2,
                        eps,
                        bv_stride,
                        sm_stride,
                        need_dir_grad,
                        use_shn_cs,
                    )
                    if tid < 160:
                        _finish_shn_wave(
                            p_shN,
                            m_shN,
                            v_shN,
                            s_bv,
                            s_vo,
                            s_c,
                            k5,
                            g5,
                            pv5,
                            mv5,
                            vv5,
                            hvo_mask,
                            lr_shn,
                            b1,
                            b2,
                            one_m_b1,
                            one_m_b2,
                            eps,
                            bv_stride,
                            sm_stride,
                            need_dir_grad,
                            use_shn_cs,
                        )
                else:
                    act_elems_cta = n_act * 45
                    k = tid
                    while k < act_elems_cta:
                        ai = k // 45
                        col = k - ai * 45
                        r = _fns_b32(vis_mask, cutlass.Uint32(0), ai + 1)
                        idx = base_off + r * 45 + col
                        pv_c = _load_f32_opt_cs(p_shN, idx, use_shn_cs)
                        mv_c = _load_f32_opt_cs(m_shN, idx, use_shn_cs)
                        vv_c = _load_f32_opt_cs(v_shN, idx, use_shn_cs)
                        gv = cute.Float32(0.0)
                        if (hvo_mask & (cutlass.Uint32(1) << cutlass.Uint32(r))) != cutlass.Uint32(
                            0
                        ):
                            if cutlass.const_expr(need_dir_grad):
                                s_c[r * sm_stride + col] = pv_c
                            band = col // 3
                            ch = col - band * 3
                            gv = s_bv[r * bv_stride + band] * s_vo[r * 3 + ch]
                        _adam_update_elem_pmv(
                            p_shN,
                            m_shN,
                            v_shN,
                            idx,
                            pv_c,
                            mv_c,
                            vv_c,
                            gv,
                            lr_shn,
                            b1,
                            b2,
                            one_m_b1,
                            one_m_b2,
                            eps,
                            use_shn_cs,
                        )
                        k += 256
            else:
                act_elems_cta = n_act * d_shN
                k = tid
                while k < act_elems_cta:
                    ai = k // d_shN
                    col = k - ai * d_shN
                    r = _fns_b32(vis_mask, cutlass.Uint32(0), ai + 1)
                    idx = base_off + r * d_shN + col
                    pv_c = _load_f32_opt_cs(p_shN, idx, use_shn_cs)
                    mv_c = _load_f32_opt_cs(m_shN, idx, use_shn_cs)
                    vv_c = _load_f32_opt_cs(v_shN, idx, use_shn_cs)
                    gv = cute.Float32(0.0)
                    if cutlass.const_expr(need_shn_recon):
                        if (hvo_mask & (cutlass.Uint32(1) << cutlass.Uint32(r))) != cutlass.Uint32(
                            0
                        ) and col < active_elems:
                            if cutlass.const_expr(need_dir_grad):
                                s_c[r * sm_stride + col] = pv_c
                            band = col // 3
                            ch = col - band * 3
                            gv = s_bv[r * bv_stride + band] * s_vo[r * 3 + ch]
                    elif cutlass.const_expr(not fuse_shN):
                        gv = _load_f32_opt_cs(g_shN, idx, use_shn_cs)
                    _adam_update_elem_pmv(
                        p_shN,
                        m_shN,
                        v_shN,
                        idx,
                        pv_c,
                        mv_c,
                        vv_c,
                        gv,
                        lr_shn,
                        b1,
                        b2,
                        one_m_b1,
                        one_m_b2,
                        eps,
                        use_shn_cs,
                    )
                    k += 256

        # 5. Pass 4 (need_dir_grad only): Warp 0 computes view-dir grad & updates means from s_mpre!
        # Warps 1..7 exit immediately after the single sync (no trailing barrier).
        if cutlass.const_expr(need_dir_grad):
            if hvo_mask != cutlass.Uint32(0):
                cute.arch.sync_threads()
            if tid < 32:
                if vis_l:
                    gm_x = cute.Float32(0.0)
                    gm_y = cute.Float32(0.0)
                    gm_z = cute.Float32(0.0)
                    if (hvo_mask & (cutlass.Uint32(1) << cutlass.Uint32(tid))) != cutlass.Uint32(0):
                        db = tid * 4
                        inv_n = s_dir[db + 3]
                        if inv_n > cute.Float32(0.0):
                            x = s_dir[db]
                            y = s_dir[db + 1]
                            z = s_dir[db + 2]
                            n_bases: cutlass.Constexpr = active_bands + 1
                            vb = cute.make_rmem_tensor(n_bases, cutlass.Float32)
                            sc_b = tid * sm_stride
                            vo0 = s_vo[tid * 3]
                            vo1 = s_vo[tid * 3 + 1]
                            vo2 = s_vo[tid * 3 + 2]
                            for kb in cutlass.range_constexpr(1, n_bases):
                                c_off = sc_b + (kb - 1) * 3
                                vb[kb] = (
                                    vo0 * s_c[c_off] + vo1 * s_c[c_off + 1] + vo2 * s_c[c_off + 2]
                                )
                            g_dir = cute.make_rmem_tensor(3, cutlass.Float32)
                            _sh_dir_grad_from_vb(x, y, z, vb, g_dir, sh_degree)
                            dot_gd = g_dir[0] * x + g_dir[1] * y + g_dir[2] * z
                            gm_x = (g_dir[0] - dot_gd * x) * inv_n
                            gm_y = (g_dir[1] - dot_gd * y) * inv_n
                            gm_z = (g_dir[2] - dot_gd * z) * inv_n
                    lr_m = lrs[0]
                    e_base = tid * 3
                    row3_g = g_base * 3 + e_base
                    gm_vals = (gm_x, gm_y, gm_z)
                    for d_i in cutlass.range_constexpr(3):
                        e_i = e_base + d_i
                        gv_m = s_mpre[e_i] + gm_vals[d_i]
                        if cutlass.const_expr(has_means_extra):
                            gv_m = gv_m + s_mpre[96 + e_i]
                        _adam_update_elem_pmv(
                            p_means,
                            m_means,
                            v_means,
                            row3_g + d_i,
                            s_mpre[(f_mpre_m + 2) * 96 + e_i],
                            s_mpre[f_mpre_m * 96 + e_i],
                            s_mpre[(f_mpre_m + 1) * 96 + e_i],
                            gv_m,
                            lr_m,
                            b1,
                            b2,
                            one_m_b1,
                            one_m_b2,
                            eps,
                            False,
                        )
    elif cutlass.const_expr(eff_dense_scales or eff_dense_opa):
        if act_mask != cutlass.Uint32(0):
            if tid < 96:
                if cutlass.const_expr(eff_dense_scales):
                    r = tid // 3
                    if (act_mask & (cutlass.Uint32(1) << cutlass.Uint32(r))) != cutlass.Uint32(0):
                        idx = g_base * 3 + tid
                        gv = g_scales[idx]
                        if cutlass.const_expr(has_scale_reg):
                            n_eff_s = (
                                cute.Float32(n_active[0])
                                if cutlass.const_expr(is_bucketed)
                                else cute.Float32(n_rows)
                            )
                            gv = gv + cute.Float32(scale_reg) * cute.arch.rcp_approx(
                                cute.max(cute.Float32(3.0) * n_eff_s, cute.Float32(1.0))
                            )
                        pv_s = p_scales[idx]
                        if cutlass.const_expr(apply_exp_sigmoid):
                            sa = (
                                scales_act[idx]
                                if cutlass.const_expr(load_scales_act)
                                else cute.exp(pv_s)
                            )
                            gv = gv * sa
                        _adam_update_elem_pv(
                            p_scales,
                            m_scales,
                            v_scales,
                            idx,
                            pv_s,
                            gv,
                            lrs[1],
                            b1,
                            b2,
                            one_m_b1,
                            one_m_b2,
                            eps,
                        )
            elif tid < 128:
                if cutlass.const_expr(eff_dense_opa):
                    if in_act_l:
                        gv = g_opa[g_l]
                        if cutlass.const_expr(has_opacity_reg):
                            n_eff_o = (
                                cute.Float32(n_active[0])
                                if cutlass.const_expr(is_bucketed)
                                else cute.Float32(n_rows)
                            )
                            gv = gv + cute.Float32(opacity_reg) * cute.arch.rcp_approx(
                                cute.max(n_eff_o, cute.Float32(1.0))
                            )
                        pv_o = p_opa[g_l]
                        if cutlass.const_expr(apply_exp_sigmoid):
                            oa = (
                                opa_act[g_l] if cutlass.const_expr(load_opa_act) else _sigmoid(pv_o)
                            )
                            gv = gv * oa * (cute.Float32(1.0) - oa)
                        _adam_update_elem_pv(
                            p_opa,
                            m_opa,
                            v_opa,
                            g_l,
                            pv_o,
                            gv,
                            lrs[3],
                            b1,
                            b2,
                            one_m_b1,
                            one_m_b2,
                            eps,
                        )


@cute.jit
def launch_selective_adam_trainer_tail(
    stream: cuda.CUstream,
    p_means: cute.Tensor,
    g_means: cute.Tensor,
    m_means: cute.Tensor,
    v_means: cute.Tensor,
    p_scales: cute.Tensor,
    g_scales: cute.Tensor,
    m_scales: cute.Tensor,
    v_scales: cute.Tensor,
    p_quats: cute.Tensor,
    g_quats: cute.Tensor,
    m_quats: cute.Tensor,
    v_quats: cute.Tensor,
    p_opa: cute.Tensor,
    g_opa: cute.Tensor,
    m_opa: cute.Tensor,
    v_opa: cute.Tensor,
    p_sh0: cute.Tensor,
    g_sh0: cute.Tensor,
    m_sh0: cute.Tensor,
    v_sh0: cute.Tensor,
    p_shN: cute.Tensor,
    g_shN: cute.Tensor,
    m_shN: cute.Tensor,
    v_shN: cute.Tensor,
    scales_act: cute.Tensor,
    opa_act: cute.Tensor,
    radii: cute.Tensor,
    o_cam_plus: cute.Tensor,
    raw_2d: cute.Tensor,
    grad2d: cute.Tensor,
    count: cute.Tensor,
    radii_stat: cute.Tensor,
    n_active: cute.Tensor,
    lrs: cute.Tensor,
    g_means_extra: cute.Tensor,
    sh_colors: cute.Tensor,
    *,
    n_rows: int,
    d_shN: cutlass.Constexpr,
    sh_degree: cutlass.Constexpr,
    active_bands: cutlass.Constexpr,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
    scale_x: float,
    scale_y: float,
    inv_max_wh: float,
    scale_reg: float,
    opacity_reg: float,
    apply_exp_sigmoid: cutlass.Constexpr,
    load_scales_act: cutlass.Constexpr,
    load_opa_act: cutlass.Constexpr,
    fuse_shN: cutlass.Constexpr,
    fuse_stats: cutlass.Constexpr,
    need_radii_stat: cutlass.Constexpr,
    is_bucketed: cutlass.Constexpr,
    has_means_extra: cutlass.Constexpr,
    fuse_sh_bwd: cutlass.Constexpr,
    load_sh_colors: cutlass.Constexpr,
    dense_scales: cutlass.Constexpr,
    dense_opacities: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
    has_scale_reg: cutlass.Constexpr,
    has_opacity_reg: cutlass.Constexpr,
    projection_updated: cutlass.Constexpr,
    use_shn_cs: cutlass.Constexpr,
):
    if n_rows > 0:
        l_r3 = cute.make_layout(n_rows * 3)
        l_r3_s = cute.make_layout(1 if projection_updated else n_rows * 3)
        l_r4_q = cute.make_layout(1 if projection_updated else n_rows * 4)
        l_r1 = cute.make_layout(n_rows)
        l_r2 = cute.make_layout((n_rows + 31) // 32 if has_vis_words else n_rows * 2)
        l_rn = cute.make_layout(max(n_rows * d_shN, 1))
        l_sa = cute.make_layout(n_rows * 3 if load_scales_act else 1)
        l_oa = cute.make_layout(n_rows if load_opa_act else 1)
        l_r2d = cute.make_layout(n_rows * 2 if fuse_stats else 1)
        l_st = cute.make_layout(n_rows if fuse_stats else 1)
        l_rs = cute.make_layout(n_rows if (fuse_stats and need_radii_stat) else 1)
        l_gn = cute.make_layout(max(n_rows * d_shN, 1) if (d_shN > 0 and not fuse_shN) else 1)
        l_gm_ex = cute.make_layout(n_rows * 3 if has_means_extra else 1)
        l_col = cute.make_layout(n_rows * 3 if load_sh_colors else 1)
        _selective_adam_trainer_tail_kernel(
            cute.make_tensor(p_means.iterator, l_r3),
            cute.make_tensor(g_means.iterator, l_r3),
            cute.make_tensor(m_means.iterator, l_r3),
            cute.make_tensor(v_means.iterator, l_r3),
            cute.make_tensor(p_scales.iterator, l_r3_s),
            cute.make_tensor(g_scales.iterator, l_r3_s),
            cute.make_tensor(m_scales.iterator, l_r3_s),
            cute.make_tensor(v_scales.iterator, l_r3_s),
            cute.make_tensor(p_quats.iterator, l_r4_q),
            cute.make_tensor(g_quats.iterator, l_r4_q),
            cute.make_tensor(m_quats.iterator, l_r4_q),
            cute.make_tensor(v_quats.iterator, l_r4_q),
            cute.make_tensor(p_opa.iterator, l_r1),
            cute.make_tensor(g_opa.iterator, l_r1),
            cute.make_tensor(m_opa.iterator, l_r1),
            cute.make_tensor(v_opa.iterator, l_r1),
            cute.make_tensor(p_sh0.iterator, l_r3),
            cute.make_tensor(g_sh0.iterator, l_r3),
            cute.make_tensor(m_sh0.iterator, l_r3),
            cute.make_tensor(v_sh0.iterator, l_r3),
            cute.make_tensor(p_shN.iterator, l_rn),
            cute.make_tensor(g_shN.iterator, l_gn),
            cute.make_tensor(m_shN.iterator, l_rn),
            cute.make_tensor(v_shN.iterator, l_rn),
            cute.make_tensor(scales_act.iterator, l_sa),
            cute.make_tensor(opa_act.iterator, l_oa),
            cute.make_tensor(radii.iterator, l_r2),
            o_cam_plus,
            cute.make_tensor(raw_2d.iterator, l_r2d),
            cute.make_tensor(grad2d.iterator, l_st),
            cute.make_tensor(count.iterator, l_st),
            cute.make_tensor(radii_stat.iterator, l_rs),
            n_active,
            lrs,
            cute.make_tensor(g_means_extra.iterator, l_gm_ex),
            cute.make_tensor(sh_colors.iterator, l_col),
            n_rows,
            d_shN,
            sh_degree,
            active_bands,
            b1,
            b2,
            one_m_b1,
            one_m_b2,
            eps,
            scale_x,
            scale_y,
            inv_max_wh,
            scale_reg,
            opacity_reg,
            apply_exp_sigmoid,
            load_scales_act,
            load_opa_act,
            fuse_shN,
            fuse_stats,
            need_radii_stat,
            is_bucketed,
            has_means_extra,
            fuse_sh_bwd,
            load_sh_colors,
            dense_scales,
            dense_opacities,
            has_vis_words,
            has_scale_reg,
            has_opacity_reg,
            projection_updated,
            use_shn_cs,
        ).launch(grid=[(n_rows + 31) // 32, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_trainer_tail_call(
    shapes: tuple[tuple[int, ...], ...],
    n_rows: int,
    d_shN: int,
    sh_degree: int,
    active_bands: int,
    b1: float,
    b2: float,
    eps: float,
    scale_x: float,
    scale_y: float,
    inv_max_wh: float,
    scale_reg: float,
    opacity_reg: float,
    apply_exp_sigmoid: bool,
    load_scales_act: bool,
    load_opa_act: bool,
    fuse_shN: bool,
    fuse_stats: bool,
    need_radii_stat: bool,
    is_bucketed: bool,
    has_means_extra: bool,
    fuse_sh_bwd: bool,
    load_sh_colors: bool,
    dense_scales: bool = False,
    dense_opacities: bool = False,
    has_vis_words: bool = False,
    projection_updated: bool = False,
    use_shn_cs: bool = True,
):
    from cutlass.jax import cutlass_call

    has_shN = d_shN > 0
    out_specs_list = []
    aliases: dict[int, int] = {}
    out_idx = 0

    for k in range(5):
        if projection_updated and k in (1, 2):
            continue
        sh = shapes[k]
        out_specs_list.extend(jax.ShapeDtypeStruct(sh, jnp.float32) for _ in range(3))
        aliases[4 * k] = out_idx
        aliases[4 * k + 2] = out_idx + 1
        aliases[4 * k + 3] = out_idx + 2
        out_idx += 3

    if has_shN:
        sh = shapes[5]
        out_specs_list.extend(jax.ShapeDtypeStruct(sh, jnp.float32) for _ in range(3))
        aliases[20] = out_idx
        aliases[22] = out_idx + 1
        aliases[23] = out_idx + 2
        out_idx += 3

    if fuse_stats:
        out_specs_list.append(jax.ShapeDtypeStruct((n_rows,), jnp.float32))
        aliases[29] = out_idx
        out_idx += 1
        out_specs_list.append(jax.ShapeDtypeStruct((n_rows,), jnp.float32))
        aliases[30] = out_idx
        out_idx += 1
        if need_radii_stat:
            out_specs_list.append(jax.ShapeDtypeStruct((n_rows,), jnp.float32))
            aliases[31] = out_idx
            out_idx += 1

    return cutlass_call(
        launch_selective_adam_trainer_tail,
        compile_key=launch_selective_adam_trainer_tail,
        output_shape_dtype=tuple(out_specs_list),
        input_output_aliases=aliases,
        use_static_tensors=True,
        vmap_method="sequential",
        n_rows=n_rows,
        d_shN=d_shN,
        sh_degree=sh_degree,
        active_bands=active_bands,
        b1=b1,
        b2=b2,
        one_m_b1=float(1.0 - b1),
        one_m_b2=float(1.0 - b2),
        eps=eps,
        scale_x=scale_x,
        scale_y=scale_y,
        inv_max_wh=inv_max_wh,
        scale_reg=scale_reg,
        opacity_reg=opacity_reg,
        apply_exp_sigmoid=apply_exp_sigmoid,
        load_scales_act=load_scales_act,
        load_opa_act=load_opa_act,
        fuse_shN=fuse_shN,
        fuse_stats=fuse_stats,
        need_radii_stat=need_radii_stat,
        is_bucketed=is_bucketed,
        has_means_extra=has_means_extra,
        fuse_sh_bwd=fuse_sh_bwd,
        load_sh_colors=load_sh_colors,
        dense_scales=dense_scales,
        dense_opacities=dense_opacities,
        has_vis_words=has_vis_words,
        has_scale_reg=scale_reg > 0.0,
        has_opacity_reg=opacity_reg > 0.0,
        projection_updated=projection_updated,
        use_shn_cs=use_shn_cs,
    )


def selective_adam_trainer_tail_cute(
    params: tuple[Array, Array, Array, Array, Array, Array],
    grads: tuple[Array, Array, Array, Array, Array, Array],
    exp_avgs: tuple[Array, Array, Array, Array, Array, Array],
    exp_avg_sqs: tuple[Array, Array, Array, Array, Array, Array],
    *,
    scales_act: Array | None,
    opacities_act: Array | None,
    radii: Array,
    o_cam_plus: Array,
    raw_2d: Array,
    grad2d: Array,
    count: Array,
    radii_stat: Array,
    n_active: Array,
    lrs: Array,
    sh_degree: int,
    b1: float,
    b2: float,
    eps: float,
    scale_x: float,
    scale_y: float,
    inv_max_wh: float,
    apply_exp_sigmoid: bool = True,
    fuse_shN: bool = True,
    fuse_stats: bool = True,
    need_radii_stat: bool = False,
    is_bucketed: bool = False,
    g_means_extra: Array | None = None,
    sh_colors: Array | None = None,
    sh_grad_masked: bool = False,
    dense_scales: bool = False,
    dense_opacities: bool = False,
    scale_reg: float = 0.0,
    opacity_reg: float = 0.0,
    vis_words: Array | None = None,
    projection_updated: bool = False,
) -> tuple[
    tuple[Array, Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array, Array],
    Array,
    Array,
    Array,
]:
    """Single-launch fused trainer tail: vis + stats + exp/sigmoid bwd + SH-N bwd + SelectiveAdam.

    With ``sh_colors`` (or ``sh_grad_masked=True`` when the rasterizer already masked the clamp
    derivative), the kernel does the whole SH backward pass: ``grads[4]`` is then ``dL/dcolors``
    instead of the ``sh0`` gradient, and ``grads[0]`` must not contain the part that reaches the
    means through the view direction. ``scales_act=None`` / ``opacities_act=None`` recomputes
    ``exp`` / ``sigmoid`` inline from the pre-update parameters. ``vis_words`` replaces the
    ``radii`` read when ``need_radii_stat`` is off. ``projection_updated=True`` forwards already-
    updated ``scales`` and ``quats`` untouched.
    """
    n_rows = int(params[0].shape[0])
    if n_rows == 0:
        return params, exp_avgs, exp_avg_sqs, grad2d, count, radii_stat
    shapes = tuple(tuple(int(x) for x in p.shape) for p in params)
    d_shN = int(params[5].size) // max(n_rows, 1)
    active_bands = min((sh_degree + 1) ** 2 - 1, d_shN // 3)
    has_means_extra = g_means_extra is not None
    load_sh_colors = sh_colors is not None
    fuse_sh_bwd = load_sh_colors or bool(sh_grad_masked)
    if fuse_sh_bwd and (has_means_extra or not (fuse_shN or d_shN == 0)):
        raise ValueError("sh_colors/sh_grad_masked needs fuse_shN=True and no g_means_extra")
    load_scales_act = bool(apply_exp_sigmoid and scales_act is not None and not projection_updated)
    load_opa_act = bool(apply_exp_sigmoid and opacities_act is not None)
    use_words = bool(
        vis_words is not None and not need_radii_stat and int(vis_words.size) == (n_rows + 31) // 32
    )
    use_shn_cs = (not _is_blackwell()) or n_rows <= _SHN_CS_MAX_ROWS_BLACKWELL
    call = _get_trainer_tail_call(
        shapes,
        n_rows,
        d_shN,
        int(sh_degree),
        int(active_bands),
        float(b1),
        float(b2),
        float(eps),
        float(scale_x),
        float(scale_y),
        float(inv_max_wh),
        float(scale_reg),
        float(opacity_reg),
        bool(apply_exp_sigmoid),
        load_scales_act,
        load_opa_act,
        bool(fuse_shN),
        bool(fuse_stats),
        bool(need_radii_stat),
        bool(is_bucketed),
        bool(has_means_extra),
        bool(fuse_sh_bwd),
        load_sh_colors,
        bool(dense_scales),
        bool(dense_opacities),
        use_words,
        bool(projection_updated),
        use_shn_cs,
    )

    dummy1 = jnp.zeros((1,), dtype=jnp.float32)
    args: list[Array] = []
    for k, (p, g, m, v) in enumerate(zip(params, grads, exp_avgs, exp_avg_sqs, strict=True)):
        if (k == 5 and d_shN == 0) or (projection_updated and k in (1, 2)):
            args.extend((dummy1, dummy1, dummy1, dummy1))
        else:
            g_arg = (
                dummy1
                if (k == 5 and fuse_shN)
                else (g if g.dtype == jnp.float32 else g.astype(jnp.float32))
            )
            args.extend(
                (
                    p if p.dtype == jnp.float32 else p.astype(jnp.float32),
                    g_arg,
                    m if m.dtype == jnp.float32 else m.astype(jnp.float32),
                    v if v.dtype == jnp.float32 else v.astype(jnp.float32),
                )
            )
    args.append(
        (scales_act if scales_act.dtype == jnp.float32 else scales_act.astype(jnp.float32))
        if (load_scales_act and scales_act is not None)
        else dummy1
    )
    args.append(
        (opacities_act if opacities_act.dtype == jnp.float32 else opacities_act.astype(jnp.float32))
        if (load_opa_act and opacities_act is not None)
        else dummy1
    )
    if use_words:
        assert vis_words is not None
        args.append(vis_words.astype(jnp.int32).reshape(-1))
    else:
        args.append(radii if radii.dtype == jnp.int32 else radii.astype(jnp.int32))
    args.append(o_cam_plus.astype(jnp.float32).reshape(3))
    args.append(
        (raw_2d if raw_2d.dtype == jnp.float32 else raw_2d.astype(jnp.float32))
        if fuse_stats
        else dummy1
    )
    args.append(
        (grad2d if grad2d.dtype == jnp.float32 else grad2d.astype(jnp.float32))
        if fuse_stats
        else dummy1
    )
    args.append(
        (count if count.dtype == jnp.float32 else count.astype(jnp.float32))
        if fuse_stats
        else dummy1
    )
    args.append(
        (radii_stat if radii_stat.dtype == jnp.float32 else radii_stat.astype(jnp.float32))
        if (fuse_stats and need_radii_stat)
        else dummy1
    )
    args.append(jnp.asarray(n_active, dtype=jnp.int32).reshape(1))
    args.append(jnp.asarray(lrs, dtype=jnp.float32).reshape(6))
    args.append(
        (
            g_means_extra
            if g_means_extra.dtype == jnp.float32
            else g_means_extra.astype(jnp.float32)
        ).reshape(-1)
        if g_means_extra is not None
        else dummy1
    )
    args.append(sh_colors.astype(jnp.float32).reshape(-1) if sh_colors is not None else dummy1)

    outs = call(*args)
    p_outs, m_outs, v_outs = [], [], []
    out_idx = 0
    for k in range(6):
        if (k == 5 and d_shN == 0) or (projection_updated and k in (1, 2)):
            p_outs.append(params[k])
            m_outs.append(exp_avgs[k])
            v_outs.append(exp_avg_sqs[k])
        else:
            p_outs.append(outs[out_idx].astype(params[k].dtype))
            m_outs.append(outs[out_idx + 1].astype(exp_avgs[k].dtype))
            v_outs.append(outs[out_idx + 2].astype(exp_avg_sqs[k].dtype))
            out_idx += 3
    if fuse_stats:
        new_grad2d = outs[out_idx]
        new_count = outs[out_idx + 1]
        new_rstat = outs[out_idx + 2] if need_radii_stat else radii_stat
    else:
        new_grad2d = grad2d
        new_count = count
        new_rstat = radii_stat
    return (
        tuple(p_outs),  # type: ignore[return-value]
        tuple(m_outs),  # type: ignore[return-value]
        tuple(v_outs),  # type: ignore[return-value]
        new_grad2d,
        new_count,
        new_rstat,
    )


@cute.kernel
def _mcmc_inject_noise_kernel(
    means: cute.Tensor,
    log_scales: cute.Tensor,
    quats: cute.Tensor,
    opacities_logit: cute.Tensor,
    seed_u32: cute.Tensor,
    noise_scale: cute.Tensor,
    n_active: cute.Tensor,
    n_rows: int,
    has_n_act: cutlass.Constexpr,
    t_val: float,
    k_val: float,
):
    """In-place MCMC SGLD Gaussian noise (Philox4x32-10 + Box-Muller + R diag(s^2) z)."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    gid = bidx * 256 + tid
    ns_v = noise_scale[0]
    lim = cute.min(n_active[0], cutlass.Int32(n_rows)) if cutlass.const_expr(has_n_act) else n_rows
    if ns_v > cute.Float32(0.0) and gid < lim:
        ol = opacities_logit[gid]
        ol_c = cute.arch.fmin(cute.arch.fmax(-ol, cute.Float32(-80.0)), cute.Float32(80.0))
        opa = cute.arch.rcp_approx(
            cute.Float32(1.0) + cute.exp2(ol_c * cute.Float32(1.4426950408889634))
        )
        k_arg = cute.Float32(k_val) * (opa - cute.Float32(t_val))
        if k_arg < cute.Float32(80.0):
            k_cl = cute.arch.fmax(k_arg, cute.Float32(-80.0))
            w = ns_v * cute.arch.rcp_approx(
                cute.Float32(1.0) + cute.exp2(k_cl * cute.Float32(1.4426950408889634))
            )
            # Philox4x32-10
            c0 = cutlass.Uint32(gid)
            c1 = cutlass.Uint32(0)
            c2 = cutlass.Uint32(0)
            c3 = cutlass.Uint32(0)
            k0 = cutlass.Uint32(seed_u32[0])
            k1 = cutlass.Uint32(seed_u32[1])
            m0 = cutlass.Uint64(0xD2511F53)
            m1 = cutlass.Uint64(0xCD9E8D57)
            w0 = cutlass.Uint32(0x9E3779B9)
            w1 = cutlass.Uint32(0xBB67AE85)
            for rnd in cutlass.range_constexpr(10):
                p0 = cutlass.Uint64(c0) * m0
                p1 = cutlass.Uint64(c2) * m1
                lo0 = cutlass.Uint32(p0)
                hi0 = cutlass.Uint32(p0 >> cutlass.Uint64(32))
                lo1 = cutlass.Uint32(p1)
                hi1 = cutlass.Uint32(p1 >> cutlass.Uint64(32))
                c0 = (hi1 ^ c1) ^ k0
                c1 = lo1
                c2 = (hi0 ^ c3) ^ k1
                c3 = lo0
                if cutlass.const_expr(rnd < 9):
                    k0 = k0 + w0
                    k1 = k1 + w1

            inv_u32 = cute.Float32(2.3283064365386963e-10)
            c_half = cute.Float32(0.5)
            c_umin = cute.Float32(1e-12)
            c_neg2ln2 = cute.Float32(-1.3862943611198906)
            c_twopi = cute.Float32(6.283185307179586)
            u0 = cute.arch.fmax((cute.Float32(c0) + c_half) * inv_u32, c_umin)
            u1 = (cute.Float32(c1) + c_half) * inv_u32
            u2 = cute.arch.fmax((cute.Float32(c2) + c_half) * inv_u32, c_umin)
            u3 = (cute.Float32(c3) + c_half) * inv_u32
            r01 = cute.sqrt(cute.arch.fmax(c_neg2ln2 * cute.log2(u0), cute.Float32(0.0)))
            a01 = c_twopi * u1
            z0 = r01 * cute.cos(a01)
            z1 = r01 * cute.sin(a01)
            r23 = cute.sqrt(cute.arch.fmax(c_neg2ln2 * cute.log2(u2), cute.Float32(0.0)))
            z2 = r23 * cute.cos(c_twopi * u3)

            g3 = gid * 3
            c_slo = cute.Float32(-80.0)
            c_shi = cute.Float32(40.0)
            c_2l2e = cute.Float32(2.8853900817779268)
            ls0 = cute.arch.fmin(cute.arch.fmax(log_scales[g3], c_slo), c_shi)
            ls1 = cute.arch.fmin(cute.arch.fmax(log_scales[g3 + 1], c_slo), c_shi)
            ls2 = cute.arch.fmin(cute.arch.fmax(log_scales[g3 + 2], c_slo), c_shi)
            sz0 = cute.exp2(ls0 * c_2l2e) * w * z0
            sz1 = cute.exp2(ls1 * c_2l2e) * w * z1
            sz2 = cute.exp2(ls2 * c_2l2e) * w * z2

            qw, qx, qy, qz = _ld_global_v4_f32(quats.iterator + gid * 4)
            qn2 = qw * qw + qx * qx + qy * qy + qz * qz
            inv_q = cute.rsqrt(cute.arch.fmax(qn2, cute.Float32(1e-24)))
            qw = qw * inv_q
            qx = qx * inv_q
            qy = qy * inv_q
            qz = qz * inv_q
            c1f = cute.Float32(1.0)
            c2f = cute.Float32(2.0)
            xx = c2f * qx * qx
            yy = c2f * qy * qy
            zz = c2f * qz * qz
            xy = c2f * qx * qy
            xz = c2f * qx * qz
            yz = c2f * qy * qz
            wx = c2f * qw * qx
            wy = c2f * qw * qy
            wz = c2f * qw * qz
            d0 = (c1f - (yy + zz)) * sz0 + (xy - wz) * sz1 + (xz + wy) * sz2
            d1 = (xy + wz) * sz0 + (c1f - (xx + zz)) * sz1 + (yz - wx) * sz2
            d2 = (xz - wy) * sz0 + (yz + wx) * sz1 + (c1f - (xx + yy)) * sz2
            means[g3] = means[g3] + d0
            means[g3 + 1] = means[g3 + 1] + d1
            means[g3 + 2] = means[g3 + 2] + d2


@cute.jit
def launch_mcmc_inject_noise(
    stream: cuda.CUstream,
    means: cute.Tensor,
    log_scales: cute.Tensor,
    quats: cute.Tensor,
    opacities_logit: cute.Tensor,
    seed_u32: cute.Tensor,
    noise_scale: cute.Tensor,
    n_active: cute.Tensor,
    *,
    n_rows: int,
    has_n_act: cutlass.Constexpr,
    t_val: float,
    k_val: float,
):
    if n_rows > 0:
        _mcmc_inject_noise_kernel(
            means,
            log_scales,
            quats,
            opacities_logit,
            seed_u32,
            noise_scale,
            n_active,
            n_rows,
            has_n_act,
            t_val,
            k_val,
        ).launch(grid=[(n_rows + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=64)
def _get_mcmc_inject_noise_call(n_rows: int, has_n_act: bool, t_val: float, k_val: float):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_mcmc_inject_noise,
        compile_key=launch_mcmc_inject_noise,
        output_shape_dtype=jax.ShapeDtypeStruct((n_rows * 3,), jnp.float32),
        input_output_aliases={0: 0},
        use_static_tensors=True,
        vmap_method="sequential",
        n_rows=n_rows,
        has_n_act=has_n_act,
        t_val=float(t_val),
        k_val=float(k_val),
    )


def mcmc_inject_noise_cute(
    means: Array,
    log_scales: Array,
    quats: Array,
    opacities_logit: Array,
    seed_u32: Array,
    noise_scale: Array,
    n_active: Array | None = None,
    *,
    t: float = 0.005,
    k: float = 100.0,
) -> Array:
    """Fused in-place MCMC SGLD Gaussian perturbation using Philox4x32-10 + Box-Muller."""
    n_rows = int(means.shape[0])
    if n_rows == 0:
        return means
    has_n_act = n_active is not None
    n_act_1d = (
        jnp.asarray(n_active, dtype=jnp.int32).reshape(1)
        if n_active is not None
        else jnp.asarray([n_rows], dtype=jnp.int32)
    )
    call = _get_mcmc_inject_noise_call(n_rows, has_n_act, float(t), float(k))
    out = call(
        means.astype(jnp.float32).reshape(-1),
        log_scales.astype(jnp.float32).reshape(-1),
        quats.astype(jnp.float32).reshape(-1),
        opacities_logit.astype(jnp.float32).reshape(-1),
        jnp.asarray(seed_u32, dtype=jnp.uint32).reshape(2),
        jnp.asarray(noise_scale, dtype=jnp.float32).reshape(1),
        n_act_1d,
    )
    return out.reshape(means.shape)
