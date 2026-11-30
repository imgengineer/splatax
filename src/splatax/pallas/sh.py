"""Pallas-Triton GPU Spherical Harmonics (degrees 0..4) forward & analytical backward kernels."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from .._constants import SH_C0

_C1 = 0.48860251190292
_C2_0 = 1.092548430592079
_C2_2 = 0.9461746957575601
_C2_2B = 0.3153915652525201
_C2_4 = 0.5462742152960395
_C3_0 = -0.5900435899266435
_C3_1 = 1.445305721320277
_C3_2A = -2.285228997322329
_C3_2B = 0.4570457994644658
_C3_3A = 1.865881662950577
_C3_3B = 1.119528997770346
_C4_0 = 0.6258357354491763
_C4_1 = -1.770130769779931
_C4_2A = 3.31161143515146
_C4_2B = 0.47308734787878
_C4_3A = -4.683325804901025
_C4_3B = 2.007139630671868
_C4_4A = 1.984313483298443
_C4_4B = 1.006230589874905


def _sh_bases_and_derivs(x, y, z, deg: int):
    """Return tuple of SH basis values (len (deg+1)^2) and optionally derivatives."""
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    yz = y * z
    xz = x * z
    z0 = jnp.zeros_like(x)
    b = [jnp.full_like(x, jnp.float32(SH_C0))]
    dbx = [z0]
    dby = [z0]
    dbz = [z0]
    if deg >= 1:
        c1 = jnp.float32(_C1)
        mc1 = jnp.float32(-_C1)
        b.extend([mc1 * y, c1 * z, mc1 * x])
        dbx.extend([z0, z0, jnp.full_like(x, mc1)])
        dby.extend([jnp.full_like(x, mc1), z0, z0])
        dbz.extend([z0, jnp.full_like(x, c1), z0])
    if deg >= 2:
        c20 = jnp.float32(_C2_0)
        mc20 = jnp.float32(-_C2_0)
        c22 = jnp.float32(_C2_2)
        c22b = jnp.float32(_C2_2B)
        c24 = jnp.float32(_C2_4)
        b.extend(
            [
                c20 * xy,
                mc20 * yz,
                c22 * zz - c22b,
                mc20 * xz,
                c24 * (xx - yy),
            ]
        )
        dbx.extend([c20 * y, z0, z0, mc20 * z, jnp.float32(2.0 * _C2_4) * x])
        dby.extend([c20 * x, mc20 * z, z0, z0, jnp.float32(-2.0 * _C2_4) * y])
        dbz.extend([z0, mc20 * y, jnp.float32(2.0 * _C2_2) * z, mc20 * x, z0])
    if deg >= 3:
        c30 = jnp.float32(_C3_0)
        c31 = jnp.float32(_C3_1)
        c32a = jnp.float32(_C3_2A)
        c32b = jnp.float32(_C3_2B)
        c33a = jnp.float32(_C3_3A)
        c33b = jnp.float32(_C3_3B)
        b.extend(
            [
                c30 * y * (jnp.float32(3.0) * xx - yy),
                jnp.float32(2.0 * _C3_1) * xy * z,
                y * (c32a * zz + c32b),
                z * (c33a * zz - c33b),
                x * (c32a * zz + c32b),
                c31 * z * (xx - yy),
                c30 * x * (xx - jnp.float32(3.0) * yy),
            ]
        )
        dbx.extend(
            [
                jnp.float32(6.0 * _C3_0) * xy,
                jnp.float32(2.0 * _C3_1) * yz,
                z0,
                z0,
                c32a * zz + c32b,
                jnp.float32(2.0 * _C3_1) * xz,
                jnp.float32(3.0 * _C3_0) * (xx - yy),
            ]
        )
        dby.extend(
            [
                jnp.float32(3.0 * _C3_0) * (xx - yy),
                jnp.float32(2.0 * _C3_1) * xz,
                c32a * zz + c32b,
                z0,
                z0,
                jnp.float32(-2.0 * _C3_1) * yz,
                jnp.float32(-6.0 * _C3_0) * xy,
            ]
        )
        dbz.extend(
            [
                z0,
                jnp.float32(2.0 * _C3_1) * xy,
                jnp.float32(2.0 * _C3_2A) * yz,
                jnp.float32(3.0 * _C3_3A) * zz - c33b,
                jnp.float32(2.0 * _C3_2A) * xz,
                c31 * (xx - yy),
                z0,
            ]
        )
    if deg >= 4:
        c40 = jnp.float32(_C4_0)
        c41 = jnp.float32(_C4_1)
        c42a = jnp.float32(_C4_2A)
        c42b = jnp.float32(_C4_2B)
        c43a = jnp.float32(_C4_3A)
        c43b = jnp.float32(_C4_3B)
        f4 = jnp.float32(4.0)
        f3 = jnp.float32(3.0)
        f2 = jnp.float32(2.0)
        # Exact b[20] = c44a * z^2 * (c33a * z^2 - c33b) - c44b * (c22 * z^2 - c22b)
        p4_a = jnp.float32(_C4_4A * _C3_3A)
        p4_b = jnp.float32(-(_C4_4A * _C3_3B + _C4_4B * _C2_2))
        p4_c = jnp.float32(_C4_4B * _C2_2B)
        q42 = c42a * zz - c42b
        q43 = c43a * zz + c43b
        dq43 = f3 * c43a * zz + c43b
        b.extend(
            [
                f4 * c40 * xy * (xx - yy),
                c41 * yz * (f3 * xx - yy),
                f2 * xy * q42,
                yz * q43,
                p4_a * zz * zz + p4_b * zz + p4_c,
                xz * q43,
                (xx - yy) * q42,
                c41 * xz * (xx - f3 * yy),
                c40 * (xx * (xx - f3 * yy) - yy * (f3 * xx - yy)),
            ]
        )
        dbx.extend(
            [
                f4 * c40 * y * (f3 * xx - yy),
                jnp.float32(6.0 * _C4_1) * xy * z,
                f2 * y * q42,
                z0,
                z0,
                z * q43,
                f2 * x * q42,
                f3 * c41 * z * (xx - yy),
                f4 * c40 * x * (xx - f3 * yy),
            ]
        )
        dby.extend(
            [
                f4 * c40 * x * (xx - f3 * yy),
                f3 * c41 * z * (xx - yy),
                f2 * x * q42,
                z * q43,
                z0,
                z0,
                jnp.float32(-2.0) * y * q42,
                jnp.float32(-6.0 * _C4_1) * xy * z,
                f4 * c40 * y * (yy - f3 * xx),
            ]
        )
        dbz.extend(
            [
                z0,
                c41 * y * (f3 * xx - yy),
                f4 * c42a * xy * z,
                y * dq43,
                f4 * p4_a * zz * z + f2 * p4_b * z,
                x * dq43,
                f2 * c42a * z * (xx - yy),
                c41 * x * (xx - f3 * yy),
                z0,
            ]
        )
    return b, dbx, dby, dbz


def _sh_dense_fwd_pallas(
    means_1d: Array,
    ocam_1d: Array,
    c0_1d: Array,
    cN_1d: Array,
    mask_1d: Array,
    *,
    B: int,
    C: int,
    N: int,
    k_stride: int,
    deg: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    is_split: bool,
    clamp_rgb: bool,
) -> Array:
    num_bases = (deg + 1) ** 2
    block = 128
    bc_total = B * C
    n_blocks = pl.cdiv(N, block)
    out_elems = B * C * N * cdim

    def kernel(m_ref, oc_ref, c0_ref, cN_ref, msk_ref, out_ref):
        bc = pl.program_id(0)
        nb = pl.program_id(1)
        b_idx = bc // jnp.int32(C)
        n = nb * jnp.int32(block) + jnp.arange(block, dtype=jnp.int32)
        in_b = n < jnp.int32(N)
        idx = bc * jnp.int32(N) + n
        if has_mask:
            vis = in_b & (plgpu.load(msk_ref.at[idx], mask=in_b, other=jnp.int8(0)) != 0)
            any_vis = jnp.max(vis.astype(jnp.int32)) > jnp.int32(0)
        else:
            vis = in_b
            any_vis = jnp.bool_(True)

        def _do_vis(_):
            bn = b_idx * jnp.int32(N) + n
            if deg > 0:
                dx = (
                    plgpu.load(m_ref.at[bn * jnp.int32(3)], mask=vis, other=jnp.float32(0.0))
                    - oc_ref[bc * jnp.int32(3)]
                )
                dy = (
                    plgpu.load(
                        m_ref.at[bn * jnp.int32(3) + jnp.int32(1)], mask=vis, other=jnp.float32(0.0)
                    )
                    - oc_ref[bc * jnp.int32(3) + jnp.int32(1)]
                )
                dz = (
                    plgpu.load(
                        m_ref.at[bn * jnp.int32(3) + jnp.int32(2)], mask=vis, other=jnp.float32(0.0)
                    )
                    - oc_ref[bc * jnp.int32(3) + jnp.int32(2)]
                )
                inv_n = lax.rsqrt(jnp.maximum(dx * dx + dy * dy + dz * dz, jnp.float32(1e-12)))
                x, y, z = dx * inv_n, dy * inv_n, dz * inv_n
            else:
                x = jnp.zeros((block,), dtype=jnp.float32)
                y = x
                z = x

            bases, _, _, _ = _sh_bases_and_derivs(x, y, z, deg)
            if coeff_mode == 0:
                g_id = idx
            elif coeff_mode == 1:
                g_id = bn
            else:
                g_id = n

            if is_split:
                accs = [
                    bases[0]
                    * plgpu.load(
                        c0_ref.at[g_id * jnp.int32(cdim) + jnp.int32(ch)],
                        mask=vis,
                        other=jnp.float32(0.0),
                    )
                    for ch in range(cdim)
                ]
                for k in range(1, num_bases):
                    bk = bases[k]
                    base_k = (g_id * jnp.int32(k_stride - 1) + jnp.int32(k - 1)) * jnp.int32(cdim)
                    for ch in range(cdim):
                        ck = plgpu.load(
                            cN_ref.at[base_k + jnp.int32(ch)], mask=vis, other=jnp.float32(0.0)
                        )
                        accs[ch] = accs[ch] + bk * ck
            else:
                accs = [jnp.zeros((block,), dtype=jnp.float32) for _ in range(cdim)]
                for k in range(num_bases):
                    bk = bases[k]
                    base_k = (g_id * jnp.int32(k_stride) + jnp.int32(k)) * jnp.int32(cdim)
                    for ch in range(cdim):
                        ck = plgpu.load(
                            c0_ref.at[base_k + jnp.int32(ch)], mask=vis, other=jnp.float32(0.0)
                        )
                        accs[ch] = accs[ch] + bk * ck

            for ch in range(cdim):
                out_v = jnp.where(vis, accs[ch], jnp.float32(0.0))
                if clamp_rgb:
                    out_v = jnp.maximum(out_v + jnp.float32(0.5), jnp.float32(0.0))
                plgpu.store(out_ref.at[idx * jnp.int32(cdim) + jnp.int32(ch)], out_v, mask=in_b)
            return None

        def _do_empty(_):
            fill = jnp.full((block,), jnp.float32(0.5 if clamp_rgb else 0.0), dtype=jnp.float32)
            for ch in range(cdim):
                plgpu.store(out_ref.at[idx * jnp.int32(cdim) + jnp.int32(ch)], fill, mask=in_b)
            return None

        if has_mask:
            lax.cond(any_vis, _do_vis, _do_empty, None)
        else:
            _do_vis(None)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((out_elems,), jnp.float32),
        grid=(bc_total, n_blocks),
        compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=2),
    )(means_1d, ocam_1d, c0_1d, cN_1d, mask_1d)


def _sh_dense_bwd_pallas(
    means_1d: Array,
    ocam_1d: Array,
    c0_1d: Array,
    cN_1d: Array,
    mask_1d: Array,
    fwd_out_1d: Array,
    v_out_1d: Array,
    *,
    B: int,
    C: int,
    N: int,
    m_elems: int,
    oc_elems: int,
    c0_elems: int,
    cN_elems: int,
    k_stride: int,
    deg: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    direct_coeff_store: bool,
    single_cam: bool,
    is_split: bool,
    clamp_rgb: bool,
) -> tuple[Array, Array, Array, Array]:
    num_bases = (deg + 1) ** 2
    block = 128
    bc_total = B * C
    n_blocks = pl.cdiv(N, block)

    gm0 = jnp.zeros((m_elems,), dtype=jnp.float32)
    goc0 = jnp.zeros((oc_elems,), dtype=jnp.float32)
    gc00 = jnp.zeros((c0_elems,), dtype=jnp.float32)
    gcN0 = jnp.zeros((cN_elems,), dtype=jnp.float32)

    def kernel(
        m_ref,
        oc_ref,
        c0_ref,
        cN_ref,
        msk_ref,
        fout_ref,
        vout_ref,
        _gm_i,
        _goc_i,
        _gc0_i,
        _gcN_i,
        gm_ref,
        goc_ref,
        gc0_ref,
        gcN_ref,
    ):
        del _gm_i, _goc_i, _gc0_i, _gcN_i
        bc = pl.program_id(0)
        nb = pl.program_id(1)
        b_idx = bc // jnp.int32(C)
        n = nb * jnp.int32(block) + jnp.arange(block, dtype=jnp.int32)
        in_b = n < jnp.int32(N)
        idx = bc * jnp.int32(N) + n
        if has_mask:
            vis = in_b & (plgpu.load(msk_ref.at[idx], mask=in_b, other=jnp.int8(0)) != 0)
        else:
            vis = in_b

        v_chs = []
        v_abs_sum = jnp.zeros((block,), dtype=jnp.float32)
        for ch in range(cdim):
            v_ch = plgpu.load(
                vout_ref.at[idx * jnp.int32(cdim) + jnp.int32(ch)],
                mask=vis,
                other=jnp.float32(0.0),
            )
            if clamp_rgb:
                f_ch = plgpu.load(
                    fout_ref.at[idx * jnp.int32(cdim) + jnp.int32(ch)],
                    mask=vis,
                    other=jnp.float32(0.0),
                )
                v_ch = jnp.where(f_ch > jnp.float32(0.0), v_ch, jnp.float32(0.0))
            v_ch = jnp.where(vis, v_ch, jnp.float32(0.0))
            v_chs.append(v_ch)
            v_abs_sum = v_abs_sum + jnp.abs(v_ch)

        act = vis & (v_abs_sum > jnp.float32(0.0))
        any_act = jnp.max(act.astype(jnp.int32)) > jnp.int32(0)

        def _do_bwd(_):
            bn = b_idx * jnp.int32(N) + n
            if coeff_mode == 0:
                g_id = idx
            elif coeff_mode == 1:
                g_id = bn
            else:
                g_id = n

            if deg > 0:
                dx = (
                    plgpu.load(m_ref.at[bn * jnp.int32(3)], mask=act, other=jnp.float32(0.0))
                    - oc_ref[bc * jnp.int32(3)]
                )
                dy = (
                    plgpu.load(
                        m_ref.at[bn * jnp.int32(3) + jnp.int32(1)], mask=act, other=jnp.float32(0.0)
                    )
                    - oc_ref[bc * jnp.int32(3) + jnp.int32(1)]
                )
                dz = (
                    plgpu.load(
                        m_ref.at[bn * jnp.int32(3) + jnp.int32(2)], mask=act, other=jnp.float32(0.0)
                    )
                    - oc_ref[bc * jnp.int32(3) + jnp.int32(2)]
                )
                r2 = dx * dx + dy * dy + dz * dz
                inv_n = lax.rsqrt(jnp.maximum(r2, jnp.float32(1e-12)))
                x, y, z = dx * inv_n, dy * inv_n, dz * inv_n
            else:
                inv_n = jnp.zeros((block,), dtype=jnp.float32)
                x = y = z = inv_n

            bases, dbx, dby, dbz = _sh_bases_and_derivs(x, y, z, deg)

            vgx = jnp.zeros((block,), dtype=jnp.float32)
            vgy = jnp.zeros((block,), dtype=jnp.float32)
            vgz = jnp.zeros((block,), dtype=jnp.float32)

            if is_split:
                b0 = bases[0]
                for ch in range(cdim):
                    c0_idx = g_id * jnp.int32(cdim) + jnp.int32(ch)
                    g0_val = b0 * v_chs[ch]
                    if direct_coeff_store:
                        plgpu.store(gc0_ref.at[c0_idx], g0_val, mask=act)
                    else:
                        plgpu.atomic_add(gc0_ref, (c0_idx,), g0_val, mask=act)
                for k in range(1, num_bases):
                    bk = bases[k]
                    bx_k = dbx[k]
                    by_k = dby[k]
                    bz_k = dbz[k]
                    base_k = (g_id * jnp.int32(k_stride - 1) + jnp.int32(k - 1)) * jnp.int32(cdim)
                    vc_sum = jnp.zeros((block,), dtype=jnp.float32)
                    for ch in range(cdim):
                        c_idx = base_k + jnp.int32(ch)
                        gk_val = bk * v_chs[ch]
                        if direct_coeff_store:
                            plgpu.store(gcN_ref.at[c_idx], gk_val, mask=act)
                        else:
                            plgpu.atomic_add(gcN_ref, (c_idx,), gk_val, mask=act)
                        if deg > 0:
                            ck = plgpu.load(cN_ref.at[c_idx], mask=act, other=jnp.float32(0.0))
                            vc_sum = vc_sum + v_chs[ch] * ck
                    if deg > 0:
                        vgx = vgx + vc_sum * bx_k
                        vgy = vgy + vc_sum * by_k
                        vgz = vgz + vc_sum * bz_k
            else:
                for k in range(num_bases):
                    bk = bases[k]
                    base_k = (g_id * jnp.int32(k_stride) + jnp.int32(k)) * jnp.int32(cdim)
                    vc_sum = jnp.zeros((block,), dtype=jnp.float32)
                    for ch in range(cdim):
                        c_idx = base_k + jnp.int32(ch)
                        gk_val = bk * v_chs[ch]
                        if direct_coeff_store:
                            plgpu.store(gc0_ref.at[c_idx], gk_val, mask=act)
                        else:
                            plgpu.atomic_add(gc0_ref, (c_idx,), gk_val, mask=act)
                        if deg > 0 and k > 0:
                            ck = plgpu.load(c0_ref.at[c_idx], mask=act, other=jnp.float32(0.0))
                            vc_sum = vc_sum + v_chs[ch] * ck
                    if deg > 0 and k > 0:
                        vgx = vgx + vc_sum * dbx[k]
                        vgy = vgy + vc_sum * dby[k]
                        vgz = vgz + vc_sum * dbz[k]

            if deg > 0:
                dot = vgx * x + vgy * y + vgz * z
                gd0 = jnp.where(act, (vgx - dot * x) * inv_n, jnp.float32(0.0))
                gd1 = jnp.where(act, (vgy - dot * y) * inv_n, jnp.float32(0.0))
                gd2 = jnp.where(act, (vgz - dot * z) * inv_n, jnp.float32(0.0))
                if single_cam:
                    plgpu.store(gm_ref.at[bn * jnp.int32(3)], gd0, mask=act)
                    plgpu.store(gm_ref.at[bn * jnp.int32(3) + jnp.int32(1)], gd1, mask=act)
                    plgpu.store(gm_ref.at[bn * jnp.int32(3) + jnp.int32(2)], gd2, mask=act)
                else:
                    plgpu.atomic_add(gm_ref, (bn * jnp.int32(3),), gd0, mask=act)
                    plgpu.atomic_add(gm_ref, (bn * jnp.int32(3) + jnp.int32(1),), gd1, mask=act)
                    plgpu.atomic_add(gm_ref, (bn * jnp.int32(3) + jnp.int32(2),), gd2, mask=act)

                goc0_s = jnp.float32(-1.0) * jnp.sum(gd0)
                goc1_s = jnp.float32(-1.0) * jnp.sum(gd1)
                goc2_s = jnp.float32(-1.0) * jnp.sum(gd2)
                plgpu.atomic_add(
                    goc_ref, (bc * jnp.int32(3),), goc0_s, mask=(goc0_s != jnp.float32(0.0))
                )
                plgpu.atomic_add(
                    goc_ref,
                    (bc * jnp.int32(3) + jnp.int32(1),),
                    goc1_s,
                    mask=(goc1_s != jnp.float32(0.0)),
                )
                plgpu.atomic_add(
                    goc_ref,
                    (bc * jnp.int32(3) + jnp.int32(2),),
                    goc2_s,
                    mask=(goc2_s != jnp.float32(0.0)),
                )
            return None

        lax.cond(any_act, _do_bwd, lambda _: None, None)

    return pl.pallas_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((m_elems,), jnp.float32),
            jax.ShapeDtypeStruct((oc_elems,), jnp.float32),
            jax.ShapeDtypeStruct((c0_elems,), jnp.float32),
            jax.ShapeDtypeStruct((cN_elems,), jnp.float32),
        ),
        grid=(bc_total, n_blocks),
        input_output_aliases={7: 0, 8: 1, 9: 2, 10: 3},
        compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=2),
    )(means_1d, ocam_1d, c0_1d, cN_1d, mask_1d, fwd_out_1d, v_out_1d, gm0, goc0, gc00, gcN0)


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20),
)
def _sh_dense_pallas_op(
    m_flat,
    oc_flat,
    c0_flat,
    cN_flat,
    msk_flat,
    B: int,
    C: int,
    N: int,
    m_elems: int,
    oc_elems: int,
    c0_elems: int,
    cN_elems: int,
    k_stride: int,
    deg: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    direct_coeff_store: bool,
    single_cam: bool,
    is_split: bool,
    clamp_rgb: bool,
):
    del m_elems, oc_elems, c0_elems, cN_elems, direct_coeff_store, single_cam
    return _sh_dense_fwd_pallas(
        m_flat,
        oc_flat,
        c0_flat,
        cN_flat,
        msk_flat,
        B=B,
        C=C,
        N=N,
        k_stride=k_stride,
        deg=deg,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
        is_split=is_split,
        clamp_rgb=clamp_rgb,
    )


def _sh_dense_pallas_fwd(
    m_flat,
    oc_flat,
    c0_flat,
    cN_flat,
    msk_flat,
    B,
    C,
    N,
    m_elems,
    oc_elems,
    c0_elems,
    cN_elems,
    k_stride,
    deg,
    cdim,
    coeff_mode,
    has_mask,
    direct_coeff_store,
    single_cam,
    is_split,
    clamp_rgb,
):
    del m_elems, oc_elems, c0_elems, cN_elems, direct_coeff_store, single_cam
    out = _sh_dense_fwd_pallas(
        m_flat,
        oc_flat,
        c0_flat,
        cN_flat,
        msk_flat,
        B=B,
        C=C,
        N=N,
        k_stride=k_stride,
        deg=deg,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
        is_split=is_split,
        clamp_rgb=clamp_rgb,
    )
    return out, (
        m_flat,
        oc_flat,
        c0_flat,
        cN_flat,
        msk_flat,
        out if clamp_rgb else jnp.zeros((1,), dtype=jnp.float32),
    )


def _sh_dense_pallas_bwd(
    B,
    C,
    N,
    m_elems,
    oc_elems,
    c0_elems,
    cN_elems,
    k_stride,
    deg,
    cdim,
    coeff_mode,
    has_mask,
    direct_coeff_store,
    single_cam,
    is_split,
    clamp_rgb,
    res,
    v_out,
):
    m_flat, oc_flat, c0_flat, cN_flat, msk_flat, fwd_out = res
    gm, goc, gc0, gcN = _sh_dense_bwd_pallas(
        m_flat,
        oc_flat,
        c0_flat,
        cN_flat,
        msk_flat,
        fwd_out,
        v_out.astype(jnp.float32).reshape(-1),
        B=B,
        C=C,
        N=N,
        m_elems=m_elems,
        oc_elems=oc_elems,
        c0_elems=c0_elems,
        cN_elems=cN_elems,
        k_stride=k_stride,
        deg=deg,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
        direct_coeff_store=direct_coeff_store,
        single_cam=single_cam,
        is_split=is_split,
        clamp_rgb=clamp_rgb,
    )
    return gm, goc, gc0, gcN, None


_sh_dense_pallas_op.defvjp(_sh_dense_pallas_fwd, _sh_dense_pallas_bwd)


def spherical_harmonics_pallas(
    degrees_to_use: int,
    means: Array,
    viewmats: Array,
    coeffs: Array | tuple[Array, Array],
    masks: Array | None = None,
    batch_ids: Array | None = None,
    camera_ids: Array | None = None,
    gaussian_ids: Array | None = None,
    viewmats_rs: Array | None = None,
    *,
    clamp_rgb: bool = False,
) -> Array:
    """Pallas-Triton GPU spherical harmonics (degrees 0..4) matching spherical_harmonics_cute."""
    from .._impl.sh import _spherical_harmonics

    num_bases = (degrees_to_use + 1) ** 2
    is_split = isinstance(coeffs, tuple)

    # Dense non-RS fast path (handles 99%+ of 3DGS / 2DGS / 3DGUT training & rendering)
    if gaussian_ids is None and viewmats_rs is None and means.shape[:-2] == viewmats.shape[:-3]:
        batch_shape = means.shape[:-2]
        B = int(math.prod(batch_shape)) if batch_shape else 1
        n_cams = int(viewmats.shape[-3])
        n_gauss = int(means.shape[-2])
        out_batch_shape = (*batch_shape, n_cams, n_gauss)
        if is_split:
            sh0, shN = coeffs[0], coeffs[1]
            k_stride = int(sh0.shape[-2]) + int(shN.shape[-2])
            cdim = int(sh0.shape[-1])
            c_ndim = sh0.ndim
        else:
            k_stride = int(coeffs.shape[-2])
            cdim = int(coeffs.shape[-1])
            c_ndim = coeffs.ndim
        if k_stride < num_bases:
            raise ValueError(
                f"coeffs needs at least {num_bases} bases for degree {degrees_to_use}, "
                f"got {k_stride}"
            )
        if B * n_cams * n_gauss == 0:
            return jnp.zeros((*out_batch_shape, cdim), dtype=jnp.float32)

        if c_ndim == len(out_batch_shape) + 2:
            coeff_mode = 0
        elif c_ndim == len(batch_shape) + 3:
            coeff_mode = 1
        else:
            coeff_mode = 2
        direct_coeff_store = (
            coeff_mode == 0
            or (coeff_mode == 1 and n_cams == 1)
            or (coeff_mode == 2 and B * n_cams == 1)
        )

        R = viewmats[..., :3, :3].astype(jnp.float32)
        t = viewmats[..., :3, 3].astype(jnp.float32)
        ocam = -jnp.einsum("...ji,...j->...i", R, t)

        m_flat = means.astype(jnp.float32).reshape(-1)
        oc_flat = ocam.astype(jnp.float32).reshape(-1)
        has_mask = masks is not None
        mask_arg = (
            jnp.zeros((1,), dtype=jnp.int8)
            if not has_mask
            else jnp.broadcast_to(masks, out_batch_shape).astype(jnp.int8).reshape(-1)
        )
        if is_split:
            c0_flat = coeffs[0].astype(jnp.float32).reshape(-1)
            cN_flat = (
                coeffs[1].astype(jnp.float32).reshape(-1)
                if coeffs[1].size > 0
                else jnp.zeros((1,), dtype=jnp.float32)
            )
            c0_elems = max(int(c0_flat.size), 1)
            cN_elems = max(int(cN_flat.size), 1)
        else:
            c0_flat = coeffs.astype(jnp.float32).reshape(-1)
            cN_flat = jnp.zeros((1,), dtype=jnp.float32)
            c0_elems = max(int(c0_flat.size), 1)
            cN_elems = 1

        out_flat = _sh_dense_pallas_op(
            m_flat,
            oc_flat,
            c0_flat,
            cN_flat,
            mask_arg,
            B,
            n_cams,
            n_gauss,
            max(int(m_flat.size), 1),
            max(int(oc_flat.size), 1),
            c0_elems,
            cN_elems,
            k_stride,
            degrees_to_use,
            cdim,
            coeff_mode,
            has_mask,
            direct_coeff_store,
            n_cams == 1,
            is_split,
            clamp_rgb,
        )
        return out_flat.reshape(*out_batch_shape, cdim)

    # Packed / rolling-shutter fallback via exact JAX implementation
    coeffs_flat = jnp.concatenate([coeffs[0], coeffs[1]], axis=-2) if is_split else coeffs
    out = _spherical_harmonics(
        degrees_to_use,
        means,
        viewmats,
        coeffs_flat,
        masks=masks,
        batch_ids=batch_ids,
        camera_ids=camera_ids,
        gaussian_ids=gaussian_ids,
        viewmats_rs=viewmats_rs,
    )
    return jnp.maximum(out + 0.5, 0.0) if clamp_rgb else out


__all__ = ["spherical_harmonics_pallas"]
