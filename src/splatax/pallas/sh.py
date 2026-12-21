# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU Spherical Harmonics (degrees 0..4) forward & analytical backward kernels."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import (
    Array,
    lax,
)
from jax.pallas import cdiv

from ._mgpu import (
    mgpu_any_cta,
    mgpu_arange,
    mgpu_call,
    mgpu_full,
    mgpu_load,
    mgpu_program_id,
    mgpu_store,
    mgpu_zeros,
)
from ._sh_bwd_kernels import (
    _sh_dense_bwd_coalesced_pallas as _sh_dense_bwd_coalesced_pallas,
    _sh_dense_bwd_pallas as _sh_dense_bwd_pallas,
    _sh_dirs_bwd_pallas as _sh_dirs_bwd_pallas,
)
from ._sh_common import (
    _compute_o_cam as _compute_o_cam,
    _mlir_load_ocam as _mlir_load_ocam,
    _mlir_ptr_aligned_16 as _mlir_ptr_aligned_16,
    _mlir_sh_bases_eval as _mlir_sh_bases_eval,
    _mlir_sh_deriv_accum as _mlir_sh_deriv_accum,
    _mlir_view_sh_bases as _mlir_view_sh_bases,
    _sh_bases_and_derivs as _sh_bases_and_derivs,
    _sh_view_dirs as _sh_view_dirs,
)
from ._sh_fwd_kernels import (
    _sh_dense_fwd_coalesced_pallas as _sh_dense_fwd_coalesced_pallas,
    _sh_dirs_fwd_pallas as _sh_dirs_fwd_pallas,
    _sh_rgb3_masked_pallas as _sh_rgb3_masked_pallas,
)
from ._vma import (
    vary_outputs,
    vma_bwd,
    vma_fwd,
)


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=tuple(range(7, 30)),
)
@vary_outputs
def _sh_dense_pallas_op(
    m_flat,
    oc_flat,
    c0_flat,
    cN_flat,
    msk_flat,
    act_deg_flat,
    v_gate_flat,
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
    skip_shN_grad: bool,
    compute_cam_grad: bool,
    defer_bwd: bool,
    visible_only: bool,
    inline_vm: bool,
    has_act_deg: bool,
    has_v_gate: bool,
):
    del (
        m_elems,
        oc_elems,
        c0_elems,
        cN_elems,
        direct_coeff_store,
        single_cam,
        skip_shN_grad,
        compute_cam_grad,
        defer_bwd,
        visible_only,
    )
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
        inline_vm=inline_vm,
        active_deg_1d=act_deg_flat if (has_act_deg or has_v_gate) else None,
        v_gate_1d=v_gate_flat if has_v_gate else None,
    )


def _sh_dense_pallas_fwd(
    m_flat,
    oc_flat,
    c0_flat,
    cN_flat,
    msk_flat,
    act_deg_flat,
    v_gate_flat,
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
    skip_shN_grad,
    compute_cam_grad,
    defer_bwd,
    visible_only,
    inline_vm,
    has_act_deg,
    has_v_gate,
):
    del (
        m_elems,
        oc_elems,
        c0_elems,
        cN_elems,
        direct_coeff_store,
        single_cam,
        skip_shN_grad,
        compute_cam_grad,
    )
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
        inline_vm=inline_vm,
        active_deg_1d=act_deg_flat if (has_act_deg or has_v_gate) else None,
        v_gate_1d=v_gate_flat if has_v_gate else None,
        visible_only=visible_only,
    )
    if defer_bwd:
        z1 = jnp.zeros((1,), dtype=jnp.float32)
        return out, (z1, z1, z1, z1, z1, z1)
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
    skip_shN_grad,
    compute_cam_grad,
    defer_bwd,
    visible_only,
    inline_vm,
    has_act_deg,
    has_v_gate,
    res,
    v_out,
):
    del has_act_deg, has_v_gate, visible_only
    if defer_bwd:
        return (
            jnp.broadcast_to(jnp.float32(0.0), (m_elems,)),
            jnp.broadcast_to(jnp.float32(0.0), (max(B * C * 16, 1) if inline_vm else oc_elems,)),
            v_out.astype(jnp.float32).reshape(-1),
            jnp.broadcast_to(jnp.float32(0.0), (cN_elems,)),
            None,
            None,
            None,
        )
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
        skip_shN_grad=skip_shN_grad,
        compute_cam_grad=compute_cam_grad,
        inline_vm=inline_vm,
    )
    if not compute_cam_grad:
        goc_ret = jnp.broadcast_to(jnp.float32(0.0), oc_flat.shape)
    elif inline_vm:
        # Exact VJP of o_cam = -R^T @ t back into flattened (B*C, 4, 4) viewmats.
        vm_b = oc_flat.reshape(B * C, 4, 4)
        goc_b = goc.reshape(B * C, 3)
        R_b = vm_b[:, :3, :3]
        t_b = vm_b[:, :3, 3]
        g_R = -t_b[:, :, None] * goc_b[:, None, :]
        g_t = -jnp.einsum("bij,bj->bi", R_b, goc_b, precision=jax.lax.Precision.HIGHEST)
        g_vm = jnp.zeros_like(vm_b).at[:, :3, :3].set(g_R).at[:, :3, 3].set(g_t)
        goc_ret = g_vm.reshape(-1)
    else:
        goc_ret = goc
    gcN_ret = (
        jnp.broadcast_to(jnp.float32(0.0), cN_flat.shape) if (skip_shN_grad and is_split) else gcN
    )
    return gm, goc_ret, gc0, gcN_ret, None, None, None


_sh_dense_pallas_op.defvjp(vma_fwd(_sh_dense_pallas_fwd), vma_bwd(_sh_dense_pallas_bwd))


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
)
@vary_outputs
def _sh_dirs_pallas_op(
    dirs_1d,
    coeffs_1d,
    mask_1d,
    m_count: int,
    c_total_elems: int,
    n_cams: int,
    n_gauss: int,
    k_stride: int,
    deg: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    direct_coeff_store: bool,
):
    del c_total_elems, direct_coeff_store
    return _sh_dirs_fwd_pallas(
        dirs_1d,
        coeffs_1d,
        mask_1d,
        m_count=m_count,
        n_cams=n_cams,
        n_gauss=n_gauss,
        k_stride=k_stride,
        deg=deg,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
    )


def _sh_dirs_pallas_fwd(
    dirs_1d,
    coeffs_1d,
    mask_1d,
    m_count,
    c_total_elems,
    n_cams,
    n_gauss,
    k_stride,
    deg,
    cdim,
    coeff_mode,
    has_mask,
    direct_coeff_store,
):
    out = _sh_dirs_fwd_pallas(
        dirs_1d,
        coeffs_1d,
        mask_1d,
        m_count=m_count,
        n_cams=n_cams,
        n_gauss=n_gauss,
        k_stride=k_stride,
        deg=deg,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
    )
    return out, (dirs_1d, coeffs_1d, mask_1d)


def _sh_dirs_pallas_bwd(
    m_count,
    c_total_elems,
    n_cams,
    n_gauss,
    k_stride,
    deg,
    cdim,
    coeff_mode,
    has_mask,
    direct_coeff_store,
    res,
    v_out,
):
    dirs_1d, coeffs_1d, mask_1d = res
    gd, gc = _sh_dirs_bwd_pallas(
        dirs_1d,
        coeffs_1d,
        mask_1d,
        v_out.astype(jnp.float32).reshape(-1),
        m_count=m_count,
        c_total_elems=c_total_elems,
        n_cams=n_cams,
        n_gauss=n_gauss,
        k_stride=k_stride,
        deg=deg,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
        direct_coeff_store=direct_coeff_store,
    )
    return gd, gc, None


_sh_dirs_pallas_op.defvjp(vma_fwd(_sh_dirs_pallas_fwd), vma_bwd(_sh_dirs_pallas_bwd))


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
    skip_shN_grad: bool = False,
    compute_cam_grad: bool = True,
    defer_bwd: bool = False,
    visible_only: bool = False,
    radii_mask: Array | None = None,
    active_degree: Array | None = None,
    shn_v_gate: tuple[Array, Array] | None = None,
) -> Array:
    """Pallas Mosaic GPU spherical harmonics (degrees 0..4, FP32/FP16/BF16, dense & packed)."""
    if not 0 <= degrees_to_use <= 4:
        raise ValueError(f"degrees_to_use must be in [0, 4], got {degrees_to_use}")
    num_bases = (degrees_to_use + 1) ** 2
    is_split = isinstance(coeffs, tuple)

    # Dense fast path (handles 3DGS / 2DGS / 3DGUT training, rendering, and rolling shutter)
    if gaussian_ids is None and means.shape[:-2] == viewmats.shape[:-3]:
        batch_shape = means.shape[:-2]
        B = int(math.prod(batch_shape)) if batch_shape else 1
        n_cams = int(viewmats.shape[-3])
        n_gauss = int(means.shape[-2])
        out_batch_shape = (*batch_shape, n_cams, n_gauss)
        if is_split:
            sh0, shN = coeffs[0], coeffs[1]
            c_lead_ok = int(sh0.shape[-2]) == 1
            k_stride = int(sh0.shape[-2]) + int(shN.shape[-2])
            cdim = int(sh0.shape[-1])
            c_lead = sh0.shape[:-2]
            c_dtype = sh0.dtype
        else:
            c_lead_ok = True
            k_stride = int(coeffs.shape[-2])
            cdim = int(coeffs.shape[-1])
            c_lead = coeffs.shape[:-2]
            c_dtype = coeffs.dtype
        if k_stride < num_bases:
            raise ValueError(
                f"coeffs needs at least {num_bases} bases for degree {degrees_to_use}, "
                f"got {k_stride}"
            )
        if B * n_cams * n_gauss == 0:
            return jnp.zeros((*out_batch_shape, cdim), dtype=jnp.float32)

        coeff_mode: int | None = None
        if c_lead_ok:
            if c_lead == out_batch_shape:
                coeff_mode = 0
            elif c_lead == (*batch_shape, n_gauss) or (
                len(c_lead) == len(out_batch_shape)
                and c_lead[:-2] == batch_shape
                and c_lead[-2] == 1
                and c_lead[-1] == n_gauss
            ):
                coeff_mode = 1
            elif c_lead == (n_gauss,) or (
                len(c_lead) >= 1 and all(d == 1 for d in c_lead[:-1]) and c_lead[-1] == n_gauss
            ):
                coeff_mode = 2
        if coeff_mode is not None:
            direct_coeff_store = (
                coeff_mode == 0
                or (coeff_mode == 1 and n_cams == 1)
                or (coeff_mode == 2 and B * n_cams == 1)
            )

            vm_o = viewmats if compute_cam_grad else jax.lax.stop_gradient(viewmats)
            vm_rs_o = (
                viewmats_rs
                if (viewmats_rs is None or compute_cam_grad)
                else jax.lax.stop_gradient(viewmats_rs)
            )
            inline_vm = bool(
                viewmats_rs is None
                and degrees_to_use >= 1
                and cdim <= 4
                and k_stride <= 25
                and direct_coeff_store
                and n_cams == 1
            )
            if inline_vm:
                oc_flat = vm_o.astype(jnp.float32).reshape(-1)
                oc_grad_elems = max(B * n_cams * 3, 1)
            else:
                ocam = _compute_o_cam(vm_o, vm_rs_o)
                oc_flat = ocam.astype(jnp.float32).reshape(-1)
                oc_grad_elems = max(int(oc_flat.size), 1)

            m_flat = means.astype(jnp.float32).reshape(-1)
            use_rad_mask = (
                radii_mask is not None
                and radii_mask.dtype == jnp.int32
                and radii_mask.shape == (*out_batch_shape, 2)
            )
            has_mask = use_rad_mask or (masks is not None)
            if use_rad_mask:
                assert radii_mask is not None
                mask_arg = radii_mask.reshape(-1)
            elif masks is not None:
                mask_arg = jnp.broadcast_to(masks, out_batch_shape).astype(jnp.int8).reshape(-1)
            else:
                mask_arg = jnp.zeros((1,), dtype=jnp.int8)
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
            if defer_bwd and not (
                is_split
                and c_dtype == jnp.float32
                and n_cams == 1
                and direct_coeff_store
                and int(c0_flat.size) == B * n_cams * n_gauss * cdim
            ):
                raise ValueError(
                    "defer_bwd needs split float32 coefficients (sh0, shN) of a single camera"
                )

            if active_degree is not None and not defer_bwd:
                raise ValueError("active_degree requires defer_bwd=True")
            has_act_deg = active_degree is not None
            has_v_gate = shn_v_gate is not None
            if has_v_gate and not (defer_bwd and has_mask and is_split and B * n_cams == 1):
                raise ValueError(
                    "shn_v_gate requires single-camera masked split SH with defer_bwd=True"
                )
            meta_deg: list[Array] = []
            if active_degree is not None:
                meta_deg.append(jnp.asarray(active_degree, dtype=jnp.int32).reshape(1))
            if shn_v_gate is not None:
                vg_arr, vg_thr = shn_v_gate
                meta_deg.append(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(vg_thr, dtype=jnp.float32).reshape(1), jnp.int32
                    )
                )
                v_gate_arg = jnp.asarray(vg_arr, dtype=jnp.float32).reshape(-1)
            else:
                v_gate_arg = jnp.zeros((1,), dtype=jnp.float32)
            act_deg_arg = (
                jnp.concatenate(meta_deg, axis=0) if meta_deg else jnp.zeros((1,), dtype=jnp.int32)
            )
            out_flat = _sh_dense_pallas_op(
                m_flat,
                oc_flat,
                c0_flat,
                cN_flat,
                mask_arg,
                act_deg_arg,
                v_gate_arg,
                B,
                n_cams,
                n_gauss,
                max(int(m_flat.size), 1),
                oc_grad_elems,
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
                bool(skip_shN_grad and is_split),
                bool(compute_cam_grad),
                bool(defer_bwd),
                bool(visible_only and defer_bwd and use_rad_mask),
                inline_vm,
                has_act_deg,
                has_v_gate,
            )
            return out_flat.reshape(*out_batch_shape, cdim)

    # Packed / broadcast Pallas Mosaic GPU path
    if defer_bwd:
        raise ValueError("defer_bwd is not supported for packed or broadcast inputs")
    vm_d = viewmats if compute_cam_grad else jax.lax.stop_gradient(viewmats)
    vm_rs_d = (
        viewmats_rs
        if (viewmats_rs is None or compute_cam_grad)
        else jax.lax.stop_gradient(viewmats_rs)
    )
    if is_split:
        shN_in = jax.lax.stop_gradient(coeffs[1]) if skip_shN_grad else coeffs[1]
        coeffs_arr = jnp.concatenate([coeffs[0], shN_in], axis=-2)
    else:
        coeffs_arr = coeffs
    if coeffs_arr.shape[-2] < num_bases:
        raise ValueError(
            f"coeffs needs at least {num_bases} bases for degree {degrees_to_use}, "
            f"got {coeffs_arr.shape[-2]}"
        )

    dirs = _sh_view_dirs(means, vm_d, vm_rs_d, batch_ids, camera_ids, gaussian_ids)
    out_batch_shape = dirs.shape[:-1]
    m_count = int(math.prod(out_batch_shape)) if out_batch_shape else 1
    k_stride = int(coeffs_arr.shape[-2])
    cdim = int(coeffs_arr.shape[-1])
    if gaussian_ids is not None:
        coeff_mode = 0
        n_cams = 1
        n_gauss = m_count
    else:
        n_cams = int(viewmats.shape[-3])
        n_gauss = int(means.shape[-2])
        if coeffs_arr.ndim == 3 and dirs.ndim >= 4:
            coeff_mode = 2
        elif coeffs_arr.ndim == dirs.ndim:
            coeff_mode = 1
        else:
            coeff_mode = 0

    if m_count == 0:
        return jnp.zeros((*out_batch_shape, cdim), dtype=jnp.float32)

    has_mask = masks is not None
    mask_arg = (
        jnp.zeros((1,), dtype=jnp.int8)
        if not has_mask
        else jnp.broadcast_to(masks, out_batch_shape).astype(jnp.int8).reshape(-1)
    )
    c_total_elems = int(coeffs_arr.size)
    direct_coeff_store = (
        coeff_mode == 0
        or (coeff_mode == 1 and n_cams == 1)
        or (coeff_mode == 2 and m_count == n_gauss)
    )
    out_flat = _sh_dirs_pallas_op(
        dirs.astype(jnp.float32).reshape(-1),
        coeffs_arr.astype(jnp.float32).reshape(-1),
        mask_arg,
        m_count,
        c_total_elems,
        n_cams,
        n_gauss,
        k_stride,
        degrees_to_use,
        cdim,
        coeff_mode,
        has_mask,
        direct_coeff_store,
    )
    out = out_flat.reshape(*out_batch_shape, cdim)
    return jnp.maximum(out + 0.5, 0.0) if clamp_rgb else out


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
    inline_vm: bool = False,
    active_deg_1d: Array | None = None,
    v_gate_1d: Array | None = None,
    visible_only: bool = False,
) -> Array:
    if (
        deg >= 1
        and cdim <= 4
        and k_stride <= 25
        and (coeff_mode == 0 or (coeff_mode == 1 and C == 1) or (coeff_mode == 2 and B * C == 1))
    ):
        return _sh_dense_fwd_coalesced_pallas(
            means_1d,
            ocam_1d,
            c0_1d,
            cN_1d,
            mask_1d,
            B=B,
            C=C,
            N=N,
            k_stride=k_stride,
            deg=deg,
            cdim=cdim,
            has_mask=has_mask,
            is_split=is_split,
            clamp_rgb=clamp_rgb,
            inline_vm=inline_vm,
            active_deg_1d=active_deg_1d,
            v_gate_1d=v_gate_1d,
            visible_only=visible_only,
        )
    if active_deg_1d is not None:
        raise ValueError("active_degree requires the coalesced dense Pallas SH forward path")
    num_bases = (deg + 1) ** 2
    block = 128
    bc_total = B * C
    n_blocks = cdiv(N, block)
    out_elems = B * C * N * cdim

    def kernel(m_ref, oc_ref, c0_ref, cN_ref, msk_ref, out_ref):
        bc = mgpu_program_id(0)
        nb = mgpu_program_id(1)
        b_idx = bc // jnp.int32(C)
        n = nb * jnp.int32(block) + mgpu_arange(block, dtype=jnp.int32)
        in_b = n < jnp.int32(N)
        idx = bc * jnp.int32(N) + n
        if has_mask:
            if mask_1d.dtype == jnp.int32:
                idx2 = idx * jnp.int32(2)
                vis = (
                    in_b
                    & (mgpu_load(msk_ref, idx2, mask=in_b, other=0) > jnp.int32(0))
                    & (mgpu_load(msk_ref, idx2 + jnp.int32(1), mask=in_b, other=0) > jnp.int32(0))
                )
            else:
                vis = in_b & (
                    mgpu_load(msk_ref, idx, mask=in_b, other=0, upcast_i8_to_i32=True) != 0
                )
            any_vis = mgpu_any_cta(vis)
        else:
            vis = in_b
            any_vis = jnp.bool_(True)

        def _do_vis(_):
            bn = b_idx * jnp.int32(N) + n
            if deg > 0:
                dx = (
                    mgpu_load(m_ref, bn * jnp.int32(3), mask=vis, other=0.0)
                    - oc_ref[bc * jnp.int32(3)]
                )
                dy = (
                    mgpu_load(m_ref, bn * jnp.int32(3) + jnp.int32(1), mask=vis, other=0.0)
                    - oc_ref[bc * jnp.int32(3) + jnp.int32(1)]
                )
                dz = (
                    mgpu_load(m_ref, bn * jnp.int32(3) + jnp.int32(2), mask=vis, other=0.0)
                    - oc_ref[bc * jnp.int32(3) + jnp.int32(2)]
                )
                r2 = dx * dx + dy * dy + dz * dz
                inv_n = jnp.where(
                    r2 > jnp.float32(1e-24),
                    lax.rsqrt(jnp.maximum(r2, jnp.float32(1e-24))),
                    jnp.float32(0.0),
                )
                x, y, z = dx * inv_n, dy * inv_n, dz * inv_n
            else:
                x = mgpu_zeros(block, jnp.float32)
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
                    * mgpu_load(
                        c0_ref,
                        g_id * jnp.int32(cdim) + jnp.int32(ch),
                        mask=vis,
                        other=0.0,
                    )
                    for ch in range(cdim)
                ]
                for k in range(1, num_bases):
                    bk = bases[k]
                    base_k = (g_id * jnp.int32(k_stride - 1) + jnp.int32(k - 1)) * jnp.int32(cdim)
                    for ch in range(cdim):
                        ck = mgpu_load(cN_ref, base_k + jnp.int32(ch), mask=vis, other=0.0)
                        accs[ch] = accs[ch] + bk * ck
            else:
                accs = [mgpu_zeros(block, jnp.float32) for _ in range(cdim)]
                for k in range(num_bases):
                    bk = bases[k]
                    base_k = (g_id * jnp.int32(k_stride) + jnp.int32(k)) * jnp.int32(cdim)
                    for ch in range(cdim):
                        ck = mgpu_load(c0_ref, base_k + jnp.int32(ch), mask=vis, other=0.0)
                        accs[ch] = accs[ch] + bk * ck

            for ch in range(cdim):
                out_v = jnp.where(vis, accs[ch], jnp.float32(0.0))
                if clamp_rgb:
                    out_v = jnp.maximum(out_v + jnp.float32(0.5), jnp.float32(0.0))
                mgpu_store(out_ref, idx * jnp.int32(cdim) + jnp.int32(ch), out_v, mask=in_b)
            return None

        def _do_empty(_):
            fill = mgpu_full(block, 0.5 if clamp_rgb else 0.0, jnp.float32)
            for ch in range(cdim):
                mgpu_store(out_ref, idx * jnp.int32(cdim) + jnp.int32(ch), fill, mask=in_b)
            return None

        if has_mask:
            lax.cond(any_vis, _do_vis, _do_empty, None)
        else:
            _do_vis(None)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((out_elems,), jnp.float32),
        grid=(bc_total, n_blocks),
        compiler_params=None,
    )(means_1d, ocam_1d, c0_1d, cN_1d, mask_1d)


__all__ = ["spherical_harmonics_pallas"]
