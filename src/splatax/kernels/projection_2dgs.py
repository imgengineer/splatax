# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL GPU fused 2DGS (surfel) projection forward & analytical backward kernels."""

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
from ._projection_2dgs_kernels import (
    _conics_from_2dgs_kernel as _conics_from_2dgs_kernel,
    _eval_2dgs_ell_conic as _eval_2dgs_ell_conic,
    _proj_2dgs_bwd_kernel as _proj_2dgs_bwd_kernel,
    _proj_2dgs_fwd_kernel as _proj_2dgs_fwd_kernel,
    _store_2dgs_ell_conic as _store_2dgs_ell_conic,
    _zero_proj2d_grads_kernel as _zero_proj2d_grads_kernel,
    launch_conics_from_2dgs as launch_conics_from_2dgs,
    launch_proj_2dgs_bwd as launch_proj_2dgs_bwd,
    launch_proj_2dgs_fwd as launch_proj_2dgs_fwd,
)
from .isect import _bucket_pairs


@functools.lru_cache(maxsize=64)
def _get_conics_from_2dgs_call(n_entries: int, include_lp_pad: bool):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_conics_from_2dgs,
        compile_key=launch_conics_from_2dgs,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((n_entries * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_entries * 3,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_entries=n_entries,
        include_lp_pad=include_lp_pad,
    )


def conics_from_2dgs_cute(
    means2d: Array,
    radii: Array,
    ray_transforms: Array,
    opacities: Array,
    *,
    include_lp_pad: bool = True,
) -> tuple[Array, Array]:
    """Build conservative opacity-aware enclosing AccuTile ellipses for 2DGS surfels."""
    orig_m2d_shape = means2d.shape
    n_entries = int(opacities.size)
    if n_entries == 0:
        return (
            means2d.astype(jnp.float32),
            jnp.zeros((*orig_m2d_shape[:-1], 3), dtype=jnp.float32),
        )
    call = _get_conics_from_2dgs_call(n_entries, bool(include_lp_pad))
    em2, econ = call(
        means2d.astype(jnp.float32).reshape(-1),
        radii.astype(jnp.int32).reshape(-1),
        ray_transforms.astype(jnp.float32).reshape(-1),
        opacities.astype(jnp.float32).reshape(-1),
    )
    return em2.reshape(orig_m2d_shape), econ.reshape(*orig_m2d_shape[:-1], 3)


@functools.lru_cache(maxsize=256)
def _get_proj_2dgs_fwd_call(
    n_bc: int,
    n_cams: int,
    n_gauss: int,
    width: int,
    height: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    packed_mode: int = 0,
    out_n: int = 0,
    has_ell_opa: bool = False,
    ell_include_lp_pad: bool = True,
    visible_only: bool = False,
    emit_words: bool = False,
):
    from cutlass.jax import cutlass_call

    n_total = n_bc * n_gauss
    n_vis_words = (n_gauss + 31) // 32
    n_o = n_total if packed_mode == 0 else max(out_n, 1)
    vis_n = n_total if packed_mode == 1 else 1
    bcg_n = n_o if packed_mode == 2 else 1
    geom_n = 1 if packed_mode == 1 else n_o
    ell_m_n = n_total * 2 if (packed_mode == 0 and has_ell_opa) else 1
    ell_c_n = n_total * 3 if (packed_mode == 0 and has_ell_opa) else 1
    vw_n = n_bc * n_vis_words if (packed_mode == 0 and emit_words) else 1
    return cutlass_call(
        launch_proj_2dgs_fwd,
        compile_key=launch_proj_2dgs_fwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((vis_n,), jnp.int8),
            jax.ShapeDtypeStruct((bcg_n,), jnp.int32),
            jax.ShapeDtypeStruct((bcg_n,), jnp.int32),
            jax.ShapeDtypeStruct((bcg_n,), jnp.int32),
            jax.ShapeDtypeStruct((geom_n * 2,), jnp.int32),
            jax.ShapeDtypeStruct((geom_n * 2,), jnp.float32),
            jax.ShapeDtypeStruct((geom_n,), jnp.float32),
            jax.ShapeDtypeStruct((geom_n * 9,), jnp.float32),
            jax.ShapeDtypeStruct((geom_n * 3,), jnp.float32),
            jax.ShapeDtypeStruct((ell_m_n,), jnp.float32),
            jax.ShapeDtypeStruct((ell_c_n,), jnp.float32),
            jax.ShapeDtypeStruct((vw_n,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_bc=n_bc,
        n_cams=n_cams,
        n_gauss=n_gauss,
        n_vis_words=n_vis_words,
        width=width,
        height=height,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        packed_mode=packed_mode,
        has_ell_opa=has_ell_opa and packed_mode == 0,
        ell_include_lp_pad=ell_include_lp_pad,
        visible_only=visible_only and packed_mode == 0,
        emit_words=emit_words and packed_mode == 0,
    )


@functools.lru_cache(maxsize=256)
def _get_proj_2dgs_bwd_call(
    n_total: int,
    bn_count: int,
    bc_count: int,
    n_cams: int,
    n_gauss: int,
    single_cam: bool,
    compute_cam_grad: bool,
    packed: bool = False,
    visible_only: bool = False,
    has_vis_words: bool = False,
):
    from cutlass.jax import cutlass_call

    gvm_alloc = bc_count * 16 if compute_cam_grad else 1
    n_vis_words = (n_gauss + 31) // 32
    return cutlass_call(
        launch_proj_2dgs_bwd,
        compile_key=launch_proj_2dgs_bwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((bn_count * 3,), jnp.float32),
            jax.ShapeDtypeStruct((bn_count * 4,), jnp.float32),
            jax.ShapeDtypeStruct((bn_count * 3,), jnp.float32),
            jax.ShapeDtypeStruct((gvm_alloc,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_total=n_total,
        bn_count=bn_count,
        bc_count=bc_count,
        n_cams=n_cams,
        n_gauss=n_gauss,
        n_vis_words=n_vis_words,
        single_cam=single_cam,
        compute_cam_grad=compute_cam_grad,
        packed=packed,
        visible_only=visible_only,
        has_vis_words=has_vis_words,
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(6, 19)))
@vary_outputs
def _proj_2dgs_cute_op(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    ell_opa_f,
    B: int,
    C: int,
    N: int,
    width: int,
    height: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    compute_cam_grad: bool,
    has_ell_opa: bool,
    ell_include_lp_pad: bool,
    visible_only: bool,
    vis_words: bool,
):
    del compute_cam_grad
    n_bc = B * C
    n_total = n_bc * N
    fwd = _get_proj_2dgs_fwd_call(
        n_bc,
        C,
        N,
        width,
        height,
        near_plane,
        far_plane,
        radius_clip,
        0,
        n_total,
        has_ell_opa,
        ell_include_lp_pad,
        visible_only,
        vis_words,
    )
    d_i8 = jnp.zeros((1,), dtype=jnp.int8)
    d_i32 = jnp.zeros((1,), dtype=jnp.int32)
    _, _, _, _, radii, m2d, depths, rt, normals, ell_m2d, ell_con, vw = fwd(
        m_f, q_f, s_f, vm_f, k_f, d_i8, d_i32, ell_opa_f
    )
    out: tuple[Array, ...] = (radii, m2d, depths, rt, normals)
    if has_ell_opa:
        out = (*out, ell_m2d, ell_con)
    if vis_words:
        out = (*out, vw)
    return out


def _proj_2dgs_cute_fwd(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    ell_opa_f,
    B,
    C,
    N,
    width,
    height,
    near_plane,
    far_plane,
    radius_clip,
    compute_cam_grad,
    has_ell_opa,
    ell_include_lp_pad,
    visible_only,
    vis_words,
):
    out = _proj_2dgs_cute_op(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        ell_opa_f,
        B,
        C,
        N,
        width,
        height,
        near_plane,
        far_plane,
        radius_clip,
        compute_cam_grad,
        has_ell_opa,
        ell_include_lp_pad,
        visible_only,
        vis_words,
    )
    radii, m2d, _, rt, _ = out[:5]
    rad_or_vw = out[-1] if vis_words else radii
    return out, (m_f, q_f, s_f, vm_f, k_f, rad_or_vw, rt, m2d)


def _proj_2dgs_cute_bwd(
    B,
    C,
    N,
    width,
    height,
    near_plane,
    far_plane,
    radius_clip,
    compute_cam_grad,
    has_ell_opa,
    ell_include_lp_pad,
    visible_only,
    vis_words,
    res,
    g_out,
):
    del width, height, near_plane, far_plane, radius_clip, has_ell_opa, ell_include_lp_pad
    m_f, q_f, s_f, vm_f, k_f, rad_or_vw, rt, m2d = res
    _, v_m2d, v_dep, v_rt, v_nor = g_out[:5]
    n_total = B * C * N
    bwd = _get_proj_2dgs_bwd_call(
        n_total,
        max(B * N, 1),
        max(B * C, 1),
        C,
        N,
        C == 1,
        compute_cam_grad,
        False,
        visible_only,
        vis_words,
    )
    d_i32 = jnp.zeros((1,), dtype=jnp.int32)
    gm, gq, gs, gvm = bwd(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        d_i32,
        d_i32,
        d_i32,
        rad_or_vw,
        rt,
        m2d,
        v_m2d.astype(jnp.float32).reshape(-1),
        v_dep.astype(jnp.float32).reshape(-1),
        v_rt.astype(jnp.float32).reshape(-1),
        v_nor.astype(jnp.float32).reshape(-1),
    )
    gvm_ret = gvm if compute_cam_grad else jnp.zeros_like(vm_f)
    return gm, gq, gs, gvm_ret, jnp.zeros_like(k_f), None


_proj_2dgs_cute_op.defvjp(vma_fwd(_proj_2dgs_cute_fwd), vma_bwd(_proj_2dgs_cute_bwd))


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(7, 17)))
@vary_outputs
def _proj_2dgs_packed_op(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    vis_a,
    slots_a,
    B: int,
    C: int,
    N: int,
    width: int,
    height: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    nnz: int,
    compute_cam_grad: bool,
):
    del compute_cam_grad
    n_bc = B * C
    alloc_nnz = _bucket_pairs(nnz)
    fwd = _get_proj_2dgs_fwd_call(
        n_bc, C, N, width, height, near_plane, far_plane, radius_clip, 2, alloc_nnz
    )
    d_f32 = jnp.zeros((1,), dtype=jnp.float32)
    _, b_ids, c_ids, g_ids, radii, m2d, depths, rt, normals, _, _, _ = fwd(
        m_f, q_f, s_f, vm_f, k_f, vis_a, slots_a, d_f32
    )
    return (
        b_ids[:nnz],
        c_ids[:nnz],
        g_ids[:nnz],
        radii[: nnz * 2],
        m2d[: nnz * 2],
        depths[:nnz],
        rt[: nnz * 9],
        normals[: nnz * 3],
    )


def _proj_2dgs_packed_fwd(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    vis_a,
    slots_a,
    B,
    C,
    N,
    width,
    height,
    near_plane,
    far_plane,
    radius_clip,
    nnz,
    compute_cam_grad,
):
    out = _proj_2dgs_packed_op(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        vis_a,
        slots_a,
        B,
        C,
        N,
        width,
        height,
        near_plane,
        far_plane,
        radius_clip,
        nnz,
        compute_cam_grad,
    )
    b_ids, c_ids, g_ids, radii, m2d, _, rt, _ = out
    return out, (m_f, q_f, s_f, vm_f, k_f, b_ids, c_ids, g_ids, radii, rt, m2d)


def _proj_2dgs_packed_bwd(
    B, C, N, width, height, near_plane, far_plane, radius_clip, nnz, compute_cam_grad, res, g_out
):
    del width, height, near_plane, far_plane, radius_clip
    m_f, q_f, s_f, vm_f, k_f, b_ids, c_ids, g_ids, radii, rt, m2d = res
    _, _, _, _, v_m2d, v_dep, v_rt, v_nor = g_out
    alloc_nnz = _bucket_pairs(nnz)
    pad = alloc_nnz - nnz
    vm2d_f = v_m2d.astype(jnp.float32).reshape(-1)
    vdep_f = v_dep.astype(jnp.float32).reshape(-1)
    vrt_f = v_rt.astype(jnp.float32).reshape(-1)
    vnor_f = v_nor.astype(jnp.float32).reshape(-1)
    if pad > 0:
        id_pad_mode = "edge" if nnz > 0 else "constant"
        b_ids = jnp.pad(b_ids, (0, pad), mode=id_pad_mode)
        c_ids = jnp.pad(c_ids, (0, pad), mode=id_pad_mode)
        g_ids = jnp.pad(g_ids, (0, pad))
        radii = jnp.pad(radii, (0, pad * 2))
        rt = jnp.pad(rt, (0, pad * 9))
        m2d = jnp.pad(m2d, (0, pad * 2))
        vm2d_f = jnp.pad(vm2d_f, (0, pad * 2))
        vdep_f = jnp.pad(vdep_f, (0, pad))
        vrt_f = jnp.pad(vrt_f, (0, pad * 9))
        vnor_f = jnp.pad(vnor_f, (0, pad * 3))
    bwd = _get_proj_2dgs_bwd_call(
        alloc_nnz, max(B * N, 1), max(B * C, 1), C, N, C == 1, compute_cam_grad, True
    )
    gm, gq, gs, gvm = bwd(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        b_ids,
        c_ids,
        g_ids,
        radii,
        rt,
        m2d,
        vm2d_f,
        vdep_f,
        vrt_f,
        vnor_f,
    )
    gvm_ret = gvm if compute_cam_grad else jnp.zeros_like(vm_f)
    return gm, gq, gs, gvm_ret, jnp.zeros_like(k_f), None, None


_proj_2dgs_packed_op.defvjp(vma_fwd(_proj_2dgs_packed_fwd), vma_bwd(_proj_2dgs_packed_bwd))


def fully_fused_projection_2dgs_cute(
    means: Array,
    quats: Array,
    scales: Array,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    compute_cam_grad: bool = True,
    packed: bool = False,
    *,
    ell_opacities: Array | None = None,
    ell_include_lp_pad: bool = True,
    visible_only: bool = False,
    vis_words: bool = False,
):
    """CuTe GPU fused 2DGS dense or packed projection with exact analytical custom_vjp."""
    if packed and (ell_opacities is not None or visible_only or vis_words):
        raise ValueError("ell_opacities/visible_only/vis_words require packed=False")
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    out_prefix = (*batch_shape, C, N)
    n_vis_words = (N + 31) // 32
    if B * C * N == 0:
        if packed:
            return (
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((B * C + 1,), dtype=jnp.int32),
                jnp.zeros((0, 2), dtype=jnp.int32),
                jnp.zeros((0, 2), dtype=jnp.float32),
                jnp.zeros((0,), dtype=jnp.float32),
                jnp.zeros((0, 3, 3), dtype=jnp.float32),
                jnp.zeros((0, 3), dtype=jnp.float32),
            )
        base_empty: tuple[Array, ...] = (
            jnp.zeros((*out_prefix, 2), dtype=jnp.int32),
            jnp.zeros((*out_prefix, 2), dtype=jnp.float32),
            jnp.zeros(out_prefix, dtype=jnp.float32),
            jnp.zeros((*out_prefix, 3, 3), dtype=jnp.float32),
            jnp.zeros((*out_prefix, 3), dtype=jnp.float32),
        )
        if ell_opacities is not None:
            base_empty = (
                *base_empty,
                jnp.zeros((*out_prefix, 2), dtype=jnp.float32),
                jnp.zeros((*out_prefix, 3), dtype=jnp.float32),
            )
        if vis_words:
            base_empty = (*base_empty, jnp.zeros((*out_prefix[:-1], n_vis_words), dtype=jnp.int32))
        return base_empty

    m_f = means.astype(jnp.float32).reshape(-1)
    q_f = quats.astype(jnp.float32).reshape(-1)
    s_f = scales.astype(jnp.float32).reshape(-1)
    vm_f = viewmats.astype(jnp.float32).reshape(-1)
    k_f = jax.lax.stop_gradient(
        jnp.broadcast_to(Ks, (*batch_shape, C, 3, 3)).astype(jnp.float32).reshape(-1)
    )

    if packed:
        n_bc = B * C
        vis_call = _get_proj_2dgs_fwd_call(
            n_bc,
            C,
            N,
            int(width),
            int(height),
            float(near_plane),
            float(far_plane),
            float(radius_clip),
            1,
            1,
        )
        d_i8 = jnp.zeros((1,), dtype=jnp.int8)
        d_i32 = jnp.zeros((1,), dtype=jnp.int32)
        d_f32 = jnp.zeros((1,), dtype=jnp.float32)
        vis_u8 = vis_call(
            jax.lax.stop_gradient(m_f),
            jax.lax.stop_gradient(q_f),
            jax.lax.stop_gradient(s_f),
            jax.lax.stop_gradient(vm_f),
            k_f,
            d_i8,
            d_i32,
            d_f32,
        )[0]
        slots = jnp.cumsum(vis_u8.astype(jnp.int32), dtype=jnp.int32)
        indptr = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), slots[N - 1 :: N]])
        if isinstance(slots, jax.core.Tracer):
            raise ValueError(
                "fully_fused_projection_2dgs(..., packed=True) has data-dependent output length "
                "and cannot be traced under jax.jit/vmap; pass packed=False inside @jax.jit."
            )
        nnz = int(slots[-1])
        if nnz == 0:
            return (
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                indptr,
                jnp.zeros((0, 2), dtype=jnp.int32),
                jnp.zeros((0, 2), dtype=jnp.float32),
                jnp.zeros((0,), dtype=jnp.float32),
                jnp.zeros((0, 3, 3), dtype=jnp.float32),
                jnp.zeros((0, 3), dtype=jnp.float32),
            )
        b_ids, c_ids, g_ids, radii, m2d, depths, rt, normals = _proj_2dgs_packed_op(
            m_f,
            q_f,
            s_f,
            vm_f,
            k_f,
            vis_u8,
            slots,
            B,
            C,
            N,
            int(width),
            int(height),
            float(near_plane),
            float(far_plane),
            float(radius_clip),
            nnz,
            bool(compute_cam_grad),
        )
        return (
            b_ids,
            c_ids,
            g_ids,
            indptr,
            radii.reshape(nnz, 2),
            m2d.reshape(nnz, 2),
            depths.reshape(nnz),
            rt.reshape(nnz, 3, 3),
            normals.reshape(nnz, 3),
        )

    has_ell_opa = ell_opacities is not None
    ell_opa_f = (
        jax.lax.stop_gradient(ell_opacities).astype(jnp.float32).reshape(-1)
        if has_ell_opa
        else jnp.zeros((1,), dtype=jnp.float32)
    )
    out = _proj_2dgs_cute_op(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        ell_opa_f,
        B,
        C,
        N,
        int(width),
        int(height),
        float(near_plane),
        float(far_plane),
        float(radius_clip),
        bool(compute_cam_grad),
        has_ell_opa,
        bool(ell_include_lp_pad),
        bool(visible_only),
        bool(vis_words),
    )
    radii, m2d, depths, rt, normals = out[:5]
    base_out: tuple[Array, ...] = (
        radii.reshape(*out_prefix, 2),
        m2d.reshape(*out_prefix, 2),
        depths.reshape(*out_prefix),
        rt.reshape(*out_prefix, 3, 3),
        normals.reshape(*out_prefix, 3),
    )
    if has_ell_opa:
        base_out = (
            *base_out,
            jax.lax.stop_gradient(out[5].reshape(*out_prefix, 2)),
            jax.lax.stop_gradient(out[6].reshape(*out_prefix, 3)),
        )
    if vis_words:
        base_out = (*base_out, out[-1].reshape(*out_prefix[:-1], n_vis_words))
    return base_out


__all__ = ["conics_from_2dgs_cute", "fully_fused_projection_2dgs_cute"]
