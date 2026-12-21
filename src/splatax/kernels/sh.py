# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL GPU Spherical Harmonics (degrees 0..4) forward & backward kernels."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import Array

from ..pallas._vma import (
    vary_outputs,
    vma_bwd,
    vma_fwd,
)
from ._sh_kernels import (
    _sh_bwd_kernel as _sh_bwd_kernel,
    _sh_dense_bwd_coalesced_kernel as _sh_dense_bwd_coalesced_kernel,
    _sh_dense_bwd_kernel as _sh_dense_bwd_kernel,
    _sh_dense_fwd_coalesced_kernel as _sh_dense_fwd_coalesced_kernel,
    _sh_dense_fwd_kernel as _sh_dense_fwd_kernel,
    _sh_fwd_kernel as _sh_fwd_kernel,
    _zero_sh_bwd_kernel as _zero_sh_bwd_kernel,
    _zero_sh_dense_bwd_kernel as _zero_sh_dense_bwd_kernel,
    launch_sh_bwd as launch_sh_bwd,
    launch_sh_dense_bwd as launch_sh_dense_bwd,
    launch_sh_dense_fwd as launch_sh_dense_fwd,
    launch_sh_fwd as launch_sh_fwd,
)


@functools.lru_cache(maxsize=256)
def _get_sh_fwd_call(
    m_count: int,
    n_cams: int,
    n_gauss: int,
    k_stride: int,
    degree: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_sh_fwd,
        compile_key=launch_sh_fwd,
        output_shape_dtype=jax.ShapeDtypeStruct((m_count * cdim,), jnp.float32),
        use_static_tensors=True,
        vmap_method="sequential",
        m_count=m_count,
        n_cams=n_cams,
        n_gauss=n_gauss,
        k_stride=k_stride,
        degree=degree,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
    )


@functools.lru_cache(maxsize=256)
def _get_sh_bwd_call(
    m_count: int,
    c_total_elems: int,
    n_cams: int,
    n_gauss: int,
    k_stride: int,
    degree: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    direct_coeff_store: bool,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_sh_bwd,
        compile_key=launch_sh_bwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((m_count * 3,), jnp.float32),
            jax.ShapeDtypeStruct((max(c_total_elems, 1),), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        m_count=m_count,
        c_total_elems=c_total_elems,
        n_cams=n_cams,
        n_gauss=n_gauss,
        k_stride=k_stride,
        degree=degree,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
        direct_coeff_store=direct_coeff_store,
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6, 7, 8, 9, 10, 11, 12))
@vary_outputs
def _sh_cute_op(
    d_flat,
    c_flat,
    m_arg,
    m_count: int,
    c_total_elems: int,
    n_cams: int,
    n_gauss: int,
    k_stride: int,
    degree: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    direct_coeff_store: bool,
):
    del c_total_elems, direct_coeff_store
    fwd = _get_sh_fwd_call(m_count, n_cams, n_gauss, k_stride, degree, cdim, coeff_mode, has_mask)
    return fwd(d_flat, c_flat, m_arg)


def _sh_cute_fwd(
    d_flat,
    c_flat,
    m_arg,
    m_count,
    c_total_elems,
    n_cams,
    n_gauss,
    k_stride,
    degree,
    cdim,
    coeff_mode,
    has_mask,
    direct_coeff_store,
):
    out = _sh_cute_op(
        d_flat,
        c_flat,
        m_arg,
        m_count,
        c_total_elems,
        n_cams,
        n_gauss,
        k_stride,
        degree,
        cdim,
        coeff_mode,
        has_mask,
        direct_coeff_store,
    )
    return out, (d_flat, c_flat, m_arg)


def _sh_cute_bwd(
    m_count,
    c_total_elems,
    n_cams,
    n_gauss,
    k_stride,
    degree,
    cdim,
    coeff_mode,
    has_mask,
    direct_coeff_store,
    res,
    v_out,
):
    d_flat, c_flat, m_arg = res
    bwd = _get_sh_bwd_call(
        m_count,
        c_total_elems,
        n_cams,
        n_gauss,
        k_stride,
        degree,
        cdim,
        coeff_mode,
        has_mask,
        direct_coeff_store,
    )
    gd, gc = bwd(d_flat, c_flat, m_arg, v_out.astype(jnp.float32).reshape(-1))
    return gd, gc[:c_total_elems].astype(c_flat.dtype), None


_sh_cute_op.defvjp(vma_fwd(_sh_cute_fwd), vma_bwd(_sh_cute_bwd))


@functools.lru_cache(maxsize=256)
def _get_sh_dense_fwd_call(
    m_count: int,
    n_cams: int,
    n_gauss: int,
    k_stride: int,
    degree: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    mask_is_radii: bool,
    visible_only: bool,
    direct_coeff_store: bool,
    single_cam: bool,
    split_sh: bool,
    clamp_rgb: bool,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_sh_dense_fwd,
        compile_key=launch_sh_dense_fwd,
        output_shape_dtype=jax.ShapeDtypeStruct((m_count * cdim,), jnp.float32),
        use_static_tensors=True,
        vmap_method="sequential",
        m_count=m_count,
        n_cams=n_cams,
        n_gauss=n_gauss,
        k_stride=k_stride,
        degree=degree,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
        mask_is_radii=mask_is_radii,
        visible_only=visible_only,
        direct_coeff_store=direct_coeff_store,
        single_cam=single_cam,
        split_sh=split_sh,
        clamp_rgb=clamp_rgb,
    )


@functools.lru_cache(maxsize=256)
def _get_sh_dense_bwd_call(
    m_count: int,
    bn_elems: int,
    bc_elems: int,
    c0_elems: int,
    cn_elems: int,
    n_cams: int,
    n_gauss: int,
    k_stride: int,
    degree: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    mask_is_radii: bool,
    direct_coeff_store: bool,
    single_cam: bool,
    split_sh: bool,
    clamp_rgb: bool,
    skip_shN_grad: bool,
    compute_cam_grad: bool,
):
    from cutlass.jax import cutlass_call

    need_means_grad = degree >= 1
    goc_elems = bc_elems if (degree >= 1 and compute_cam_grad) else 1
    return cutlass_call(
        launch_sh_dense_bwd,
        compile_key=launch_sh_dense_bwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((bn_elems if need_means_grad else 1,), jnp.float32),
            jax.ShapeDtypeStruct((goc_elems,), jnp.float32),
            jax.ShapeDtypeStruct((c0_elems,), jnp.float32),
            jax.ShapeDtypeStruct(
                (cn_elems if (split_sh and not skip_shN_grad) else 1,), jnp.float32
            ),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        m_count=m_count,
        bn_elems=bn_elems,
        bc_elems=bc_elems,
        c0_elems=c0_elems,
        cn_elems=cn_elems,
        n_cams=n_cams,
        n_gauss=n_gauss,
        k_stride=k_stride,
        degree=degree,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
        mask_is_radii=mask_is_radii,
        direct_coeff_store=direct_coeff_store,
        single_cam=single_cam,
        split_sh=split_sh,
        clamp_rgb=clamp_rgb,
        skip_shN_grad=skip_shN_grad,
        need_means_grad=need_means_grad,
        zero_direct_means=bool(
            need_means_grad and single_cam and m_count > 0 and bn_elems == m_count * 3
        ),
        zero_direct_c0=bool(
            direct_coeff_store and split_sh and m_count > 0 and c0_elems == m_count * cdim
        ),
        zero_direct_cN=bool((not split_sh) or skip_shN_grad),
        compute_cam_grad=compute_cam_grad,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=tuple(range(5, 26)),
)
@vary_outputs
def _sh_dense_cute_op(
    m_flat,
    ocam_flat,
    c0_flat,
    cn_flat,
    m_arg,
    m_count: int,
    bn_elems: int,
    bc_elems: int,
    c0_elems: int,
    cn_elems: int,
    n_cams: int,
    n_gauss: int,
    k_stride: int,
    degree: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    mask_is_radii: bool,
    visible_only: bool,
    direct_coeff_store: bool,
    single_cam: bool,
    split_sh: bool,
    clamp_rgb: bool,
    skip_shN_grad: bool,
    compute_cam_grad: bool,
    defer_bwd: bool,
):
    del (
        bn_elems,
        bc_elems,
        c0_elems,
        cn_elems,
        skip_shN_grad,
        compute_cam_grad,
        defer_bwd,
    )
    fwd = _get_sh_dense_fwd_call(
        m_count,
        n_cams,
        n_gauss,
        k_stride,
        degree,
        cdim,
        coeff_mode,
        has_mask,
        mask_is_radii,
        visible_only,
        direct_coeff_store,
        single_cam,
        split_sh,
        clamp_rgb,
    )
    return fwd(m_flat, ocam_flat, c0_flat, cn_flat, m_arg)


def _sh_dense_cute_fwd(
    m_flat,
    ocam_flat,
    c0_flat,
    cn_flat,
    m_arg,
    m_count,
    bn_elems,
    bc_elems,
    c0_elems,
    cn_elems,
    n_cams,
    n_gauss,
    k_stride,
    degree,
    cdim,
    coeff_mode,
    has_mask,
    mask_is_radii,
    visible_only,
    direct_coeff_store,
    single_cam,
    split_sh,
    clamp_rgb,
    skip_shN_grad,
    compute_cam_grad,
    defer_bwd,
):
    out = _sh_dense_cute_op(
        m_flat,
        ocam_flat,
        c0_flat,
        cn_flat,
        m_arg,
        m_count,
        bn_elems,
        bc_elems,
        c0_elems,
        cn_elems,
        n_cams,
        n_gauss,
        k_stride,
        degree,
        cdim,
        coeff_mode,
        has_mask,
        mask_is_radii,
        visible_only,
        direct_coeff_store,
        single_cam,
        split_sh,
        clamp_rgb,
        skip_shN_grad,
        compute_cam_grad,
        defer_bwd,
    )
    saved_out = out if clamp_rgb else jnp.zeros((1,), dtype=jnp.float32)
    return out, (m_flat, ocam_flat, c0_flat, cn_flat, m_arg, saved_out)


def _sh_dense_cute_bwd(
    m_count,
    bn_elems,
    bc_elems,
    c0_elems,
    cn_elems,
    n_cams,
    n_gauss,
    k_stride,
    degree,
    cdim,
    coeff_mode,
    has_mask,
    mask_is_radii,
    visible_only,
    direct_coeff_store,
    single_cam,
    split_sh,
    clamp_rgb,
    skip_shN_grad,
    compute_cam_grad,
    defer_bwd,
    res,
    v_out,
):
    del visible_only
    m_flat, ocam_flat, c0_flat, cn_flat, m_arg, saved_out = res
    if defer_bwd:
        # The caller does the backward pass itself (the trainer's fused tail kernel, which loads
        # the coefficients anyway). It gets dL/dcolors in the place of the sh0 gradient.
        return None, None, v_out.astype(c0_flat.dtype).reshape(c0_flat.shape), None, None
    bwd = _get_sh_dense_bwd_call(
        m_count,
        bn_elems,
        bc_elems,
        c0_elems,
        cn_elems,
        n_cams,
        n_gauss,
        k_stride,
        degree,
        cdim,
        coeff_mode,
        has_mask,
        mask_is_radii,
        direct_coeff_store,
        single_cam,
        split_sh,
        clamp_rgb,
        skip_shN_grad,
        compute_cam_grad,
    )
    gm, go, gc0, gcn = bwd(
        m_flat,
        ocam_flat,
        c0_flat,
        cn_flat,
        m_arg,
        saved_out,
        v_out.astype(jnp.float32).reshape(-1),
    )
    gm_ret = gm if degree >= 1 else jnp.zeros_like(m_flat)
    go_ret = go if (degree >= 1 and compute_cam_grad) else jnp.zeros_like(ocam_flat)
    gcn_ret = (
        gcn.astype(cn_flat.dtype) if (split_sh and not skip_shN_grad) else jnp.zeros_like(cn_flat)
    )
    return gm_ret, go_ret, gc0.astype(c0_flat.dtype), gcn_ret, None


_sh_dense_cute_op.defvjp(vma_fwd(_sh_dense_cute_fwd), vma_bwd(_sh_dense_cute_bwd))


def _compute_o_cam(viewmats: Array, viewmats_rs: Array | None = None) -> Array:
    p = jax.lax.Precision.HIGHEST
    R0 = viewmats[..., :3, :3]
    t0 = viewmats[..., :3, 3]
    o_cam = jnp.einsum("...ji,...j->...i", R0, t0, precision=p)
    if viewmats_rs is not None:
        R1 = viewmats_rs[..., :3, :3]
        t1 = viewmats_rs[..., :3, 3]
        o_cam = 0.5 * (o_cam + jnp.einsum("...ji,...j->...i", R1, t1, precision=p))
    return o_cam


def spherical_harmonics_cute(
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
) -> Array:
    """CuTe GPU Spherical Harmonics evaluation with fused view-dir & optional split (sh0, shN).

    ``defer_bwd`` is for a caller that does the backward pass itself: the gradient w.r.t. ``sh0``
    is then ``dL/dcolors`` as it arrives (no clamp mask, no SH factor), and the gradients w.r.t.
    the means, the cameras and ``shN`` are zero. Only for split float32 coefficients of one camera.
    """
    from .._impl.sh import _sh_view_dirs

    if not 0 <= degrees_to_use <= 4:
        raise ValueError(f"degrees_to_use must be in [0, 4], got {degrees_to_use}")
    num_bases = (degrees_to_use + 1) ** 2
    is_split = isinstance(coeffs, tuple)

    # Fused dense path: computes normalized view directions in registers (zero [B, C, N, 3] temp)
    if gaussian_ids is None and means.shape[:-2] == viewmats.shape[:-3]:
        batch_shape = means.shape[:-2]
        n_cams = int(viewmats.shape[-3])
        n_gauss = int(means.shape[-2])
        out_batch_shape = (*batch_shape, n_cams, n_gauss)
        m_count = int(math.prod(out_batch_shape)) if out_batch_shape else 1

        if is_split:
            sh0, shN = coeffs
            cdim = int(sh0.shape[-1])
            k_n = int(shN.shape[-2])
            if 1 + k_n < num_bases:
                raise ValueError(
                    f"split coeffs need at least {num_bases} bases for degree {degrees_to_use}, "
                    f"got {1 + k_n}"
                )
            k_stride = max(k_n, 1)
        else:
            cdim = int(coeffs.shape[-1])
            if coeffs.shape[-2] < num_bases:
                raise ValueError(
                    f"coeffs needs at least {num_bases} bases for degree {degrees_to_use}, "
                    f"got {coeffs.shape[-2]}"
                )
            k_stride = int(coeffs.shape[-2])

        if m_count == 0:
            return jnp.zeros((*out_batch_shape, cdim), dtype=jnp.float32)

        c_lead = coeffs[0].shape[:-2] if is_split else coeffs.shape[:-2]
        batch_shape_m = means.shape[:-2]
        coeff_mode: int | None = None
        if c_lead == out_batch_shape:
            coeff_mode = 0
        elif c_lead == (*batch_shape_m, n_gauss) or (
            len(c_lead) == len(out_batch_shape)
            and c_lead[:-2] == batch_shape_m
            and c_lead[-2] == 1
            and c_lead[-1] == n_gauss
        ):
            coeff_mode = 1
        elif c_lead == (n_gauss,) or (
            len(c_lead) >= 1 and all(d == 1 for d in c_lead[:-1]) and c_lead[-1] == n_gauss
        ):
            coeff_mode = 2
        if coeff_mode is not None:
            use_radii_mask = radii_mask is not None and tuple(radii_mask.shape) == (
                *out_batch_shape,
                2,
            )
            has_mask = use_radii_mask or (masks is not None)
            if use_radii_mask:
                assert radii_mask is not None
                mask_arg = radii_mask.astype(jnp.int32).reshape(-1)
            elif masks is not None:
                mask_arg = jnp.broadcast_to(masks, out_batch_shape).astype(jnp.int8).reshape(-1)
            else:
                mask_arg = jnp.zeros((1,), dtype=jnp.int8)
            direct_coeff_store = (
                coeff_mode == 0
                or (coeff_mode == 1 and n_cams == 1)
                or (coeff_mode == 2 and m_count == n_gauss)
            )
            vm_o = viewmats if compute_cam_grad else jax.lax.stop_gradient(viewmats)
            vm_rs_o = (
                viewmats_rs
                if (viewmats_rs is None or compute_cam_grad)
                else jax.lax.stop_gradient(viewmats_rs)
            )
            o_cam = _compute_o_cam(vm_o, vm_rs_o)
            m_flat = means.astype(jnp.float32).reshape(-1)
            ocam_flat = o_cam.astype(jnp.float32).reshape(-1)
            if is_split:
                sh0, shN = coeffs
                c_dtype = (
                    sh0.dtype
                    if sh0.dtype == shN.dtype
                    and sh0.dtype in (jnp.float32, jnp.float16, jnp.bfloat16)
                    else jnp.float32
                )
                c0_flat = sh0.astype(c_dtype).reshape(-1)
                cn_flat = (
                    shN.astype(c_dtype).reshape(-1)
                    if shN.size > 0
                    else jnp.zeros((1,), dtype=c_dtype)
                )
                c0_elems = max(int(c0_flat.size), 1)
                cn_elems = max(int(cn_flat.size), 1)
            else:
                c_dtype = (
                    coeffs.dtype
                    if coeffs.dtype in (jnp.float32, jnp.float16, jnp.bfloat16)
                    else jnp.float32
                )
                c0_flat = coeffs.astype(c_dtype).reshape(-1)
                cn_flat = jnp.zeros((1,), dtype=c_dtype)
                c0_elems = max(int(c0_flat.size), 1)
                cn_elems = 1
            if defer_bwd and not (
                is_split
                and c_dtype == jnp.float32
                and n_cams == 1
                and direct_coeff_store
                and int(c0_flat.size) == m_count * cdim
            ):
                raise ValueError(
                    "defer_bwd needs split float32 coefficients (sh0, shN) of a single camera"
                )

            out_flat = _sh_dense_cute_op(
                m_flat,
                ocam_flat,
                c0_flat,
                cn_flat,
                mask_arg,
                m_count,
                max(int(m_flat.size), 1),
                max(int(ocam_flat.size), 1),
                c0_elems,
                cn_elems,
                n_cams,
                n_gauss,
                k_stride,
                degrees_to_use,
                cdim,
                coeff_mode,
                has_mask,
                use_radii_mask,
                bool(visible_only and has_mask),
                direct_coeff_store,
                n_cams == 1,
                is_split,
                clamp_rgb,
                bool(skip_shN_grad and is_split),
                bool(compute_cam_grad),
                bool(defer_bwd),
            )
            return out_flat.reshape(*out_batch_shape, cdim)

    # Packed / broadcast fallback path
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

    c_dtype = (
        coeffs_arr.dtype
        if coeffs_arr.dtype in (jnp.float32, jnp.float16, jnp.bfloat16)
        else jnp.float32
    )
    out_flat = _sh_cute_op(
        dirs.astype(jnp.float32).reshape(-1),
        coeffs_arr.astype(c_dtype).reshape(-1),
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


__all__ = ["spherical_harmonics_cute"]
