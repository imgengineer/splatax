# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU 2DGS projection kernels and custom-VJP entrypoints."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import cdiv

from .._backend_utils import _unpack_cot_f32
from ._projection_2dgs_bwd import _proj_2dgs_bwd_pallas as _proj_2dgs_bwd_pallas
from ._projection_2dgs_fwd import _proj_2dgs_fwd_pallas as _proj_2dgs_fwd_pallas
from ._projection_common import _mask_packed_flat
from ._vma import (
    vary_outputs,
    vma_bwd,
    vma_fwd,
)


def _projection_2dgs_adam_pallas(
    params: dict[str, Array],
    exp_avgs: dict[str, Array],
    exp_avg_sqs: dict[str, Array],
    viewmats: Array,
    Ks: Array,
    radii: Array,
    ray_transforms: Array,
    means2d: Array,
    g_means2d: Array,
    g_depths: Array,
    g_ray_transforms: Array,
    g_normals: Array,
    *,
    n_active: Array,
    lrs: Array,
    b1: float,
    b2: float,
    eps: float,
    scale_reg: float = 0.0,
    vis_words: Array | None = None,
    has_dep_grad: bool = True,
    has_nor_grad: bool = True,
):
    """Trainer-only 2DGS projection pullback with fused quats/scales Adam."""
    n = params["means"].shape[0]
    moments = (exp_avgs["quats"], exp_avg_sqs["quats"], exp_avgs["scales"], exp_avg_sqs["scales"])
    dummy = jnp.zeros((1,), jnp.float32)
    gm, q, s, mq, vq, ms, vs = _proj_2dgs_bwd_pallas(
        params["means"].reshape(-1),
        params["quats"].reshape(-1),
        params["scales"].reshape(-1),
        viewmats.astype(jnp.float32).reshape(-1),
        Ks.astype(jnp.float32).reshape(-1),
        radii.reshape(-1),
        ray_transforms.reshape(-1),
        means2d.reshape(-1),
        g_means2d.reshape(-1),
        g_depths.reshape(-1) if has_dep_grad else dummy,
        g_ray_transforms.reshape(-1),
        g_normals.reshape(-1) if has_nor_grad else dummy,
        B=1,
        C=1,
        N=n,
        compute_cam_grad=False,
        has_m2d_grad=True,
        has_dep_grad=has_dep_grad,
        has_rt_grad=True,
        has_nor_grad=has_nor_grad,
        vis_words_1d=None if vis_words is None else vis_words.reshape(-1),
        visible_only=True,
        fuse_activations=True,
        adam=(moments, lrs.astype(jnp.float32), jnp.asarray(n_active, jnp.int32), b1, b2, eps),
        scale_reg=scale_reg,
    )
    return (
        gm.reshape(n, 3),
        {**params, "quats": q.reshape(n, 4), "scales": s.reshape(n, 3)},
        {**exp_avgs, "quats": mq.reshape(n, 4), "scales": ms.reshape(n, 3)},
        {**exp_avg_sqs, "quats": vq.reshape(n, 4), "scales": vs.reshape(n, 3)},
    )


@functools.partial(
    jax.custom_vjp, nondiff_argnums=(6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)
)
@vary_outputs
def _proj_2dgs_pallas_op(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    op_f,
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
    emit_words: bool,
    defer_activation_bwd: bool,
    tile_count_spec: tuple[int, int, int] | tuple[int, int, int, bool] | None,
):
    del compute_cam_grad
    return _proj_2dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        ell_opa_1d=op_f if has_ell_opa else None,
        ell_include_lp_pad=ell_include_lp_pad,
        visible_only=visible_only,
        emit_words=emit_words,
        fuse_activations=defer_activation_bwd,
        tile_count_spec=tile_count_spec,
    )


def _proj_2dgs_pallas_fwd(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    op_f,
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
    emit_words,
    defer_activation_bwd,
    tile_count_spec,
):
    del compute_cam_grad
    m_f, q_f, s_f, vm_f, k_f, op_f = (
        m_f.value,
        q_f.value,
        s_f.value,
        vm_f.value,
        k_f.value,
        op_f.value,
    )
    out = _proj_2dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        ell_opa_1d=op_f if has_ell_opa else None,
        ell_include_lp_pad=ell_include_lp_pad,
        visible_only=visible_only,
        emit_words=emit_words,
        fuse_activations=defer_activation_bwd,
        tile_count_spec=tile_count_spec,
    )
    rad, m2d, _dep, rt, _nor = out[:5]
    # With words the backward reads its visibility from them, not from the radii.
    return out, (m_f, q_f, s_f, vm_f, k_f, out[-1] if emit_words else rad, rt, m2d)


def _proj_2dgs_pallas_bwd(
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
    emit_words,
    defer_activation_bwd,
    tile_count_spec,
    res,
    cotangents,
):
    del width, height, near_plane, far_plane, radius_clip, ell_include_lp_pad, tile_count_spec
    m_f, q_f, s_f, vm_f, k_f, rad, rt, m2d = res
    _, v_m2d, v_dep, v_rt, v_nor = cotangents[:5]
    hm2d, vm2d_a = _unpack_cot_f32(v_m2d)
    hdep, vdep_a = _unpack_cot_f32(v_dep)
    hrt, vrt_a = _unpack_cot_f32(v_rt)
    hnor, vnor_a = _unpack_cot_f32(v_nor)
    gm, gq, gs, gvm = _proj_2dgs_bwd_pallas(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        rad,
        rt,
        m2d,
        vm2d_a,
        vdep_a,
        vrt_a,
        vnor_a,
        B=B,
        C=C,
        N=N,
        compute_cam_grad=compute_cam_grad,
        has_m2d_grad=hm2d,
        has_dep_grad=hdep,
        has_rt_grad=hrt,
        has_nor_grad=hnor,
        vis_words_1d=rad if emit_words else None,
        visible_only=visible_only,
        fuse_activations=defer_activation_bwd,
    )
    if defer_activation_bwd:
        hop, vop_a = _unpack_cot_f32(cotangents[7])
        g_op = vop_a if hop else jnp.broadcast_to(jnp.float32(0.0), (B * N,))
    else:
        g_op = jnp.broadcast_to(jnp.float32(0.0), (B * N,) if has_ell_opa else (1,))
    return (
        gm,
        gq,
        gs,
        gvm if compute_cam_grad else jnp.broadcast_to(jnp.float32(0.0), vm_f.shape),
        jnp.broadcast_to(jnp.float32(0.0), k_f.shape),
        g_op,
    )


_proj_2dgs_pallas_op.defvjp(
    vma_fwd(_proj_2dgs_pallas_fwd), vma_bwd(_proj_2dgs_pallas_bwd), symbolic_zeros=True
)


@functools.partial(jax.custom_vjp, nondiff_argnums=(6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16))
@vary_outputs
def _proj_2dgs_packed_pallas_op(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    slots,
    B: int,
    C: int,
    N: int,
    nnz: int,
    width: int,
    height: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    compute_cam_grad: bool,
    padded: bool,
):
    del compute_cam_grad
    out = _proj_2dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        packed_mode=2,
        slots_1d=slots,
        nnz=nnz,
    )
    return _mask_packed_flat(slots, nnz, out) if padded else out


def _proj_2dgs_packed_pallas_fwd(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    slots,
    B,
    C,
    N,
    nnz,
    width,
    height,
    near_plane,
    far_plane,
    radius_clip,
    compute_cam_grad,
    padded,
):
    del compute_cam_grad
    m_f, q_f, s_f, vm_f, k_f, slots = (
        m_f.value,
        q_f.value,
        s_f.value,
        vm_f.value,
        k_f.value,
        slots.value,
    )
    out = _proj_2dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        packed_mode=2,
        slots_1d=slots,
        nnz=nnz,
    )
    if padded:
        out = _mask_packed_flat(slots, nnz, out)
    b_ids, c_ids, g_ids, rad, m2d, _dep, rt, _nor = out
    return out, (m_f, q_f, s_f, vm_f, k_f, b_ids, c_ids, g_ids, rad, rt, m2d)


def _proj_2dgs_packed_pallas_bwd(
    B,
    C,
    N,
    nnz,
    width,
    height,
    near_plane,
    far_plane,
    radius_clip,
    compute_cam_grad,
    padded,
    res,
    cotangents,
):
    del width, height, near_plane, far_plane, radius_clip, padded
    m_f, q_f, s_f, vm_f, k_f, b_ids, c_ids, g_ids, rad, rt, m2d = res
    _, _, _, _, v_m2d, v_dep, v_rt, v_nor = cotangents
    hm2d, vm2d_a = _unpack_cot_f32(v_m2d)
    hdep, vdep_a = _unpack_cot_f32(v_dep)
    hrt, vrt_a = _unpack_cot_f32(v_rt)
    hnor, vnor_a = _unpack_cot_f32(v_nor)
    gm, gq, gs, gvm = _proj_2dgs_bwd_pallas(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        rad,
        rt,
        m2d,
        vm2d_a,
        vdep_a,
        vrt_a,
        vnor_a,
        B=B,
        C=C,
        N=N,
        compute_cam_grad=compute_cam_grad,
        packed_ids=(b_ids, c_ids, g_ids),
        nnz=nnz,
        has_m2d_grad=hm2d,
        has_dep_grad=hdep,
        has_rt_grad=hrt,
        has_nor_grad=hnor,
    )
    return (
        gm,
        gq,
        gs,
        gvm if compute_cam_grad else jnp.broadcast_to(jnp.float32(0.0), vm_f.shape),
        jnp.broadcast_to(jnp.float32(0.0), k_f.shape),
        None,
    )


_proj_2dgs_packed_pallas_op.defvjp(
    vma_fwd(_proj_2dgs_packed_pallas_fwd),
    vma_bwd(_proj_2dgs_packed_pallas_bwd),
    symbolic_zeros=True,
)


def fully_fused_projection_2dgs_pallas(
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
    packed_slots: tuple[Array, int] | None = None,
    count_only: bool = False,
    ell_opacities: Array | None = None,
    ell_include_lp_pad: bool = True,
    visible_only: bool = False,
    vis_words: bool = False,
    defer_activation_bwd: bool = False,
    tile_count_spec: tuple[int, int, int] | tuple[int, int, int, bool] | None = None,
):
    """Pallas Mosaic GPU fused 2DGS projection (dense & packed) matching fully_fused_projection_2dgs_cute.

    Dense only (for the fused trainer): ``visible_only`` leaves the outputs of culled rows
    (and, with one camera, their gradients) unwritten except for radii and fused tile counts.
    ``vis_words`` appends visibility words (``int32``, shape ``(*batch_shape, C, ceil(N / 32))``).
    ``defer_activation_bwd`` fuses ``exp(scales)`` and ``sigmoid(ell_opacities)`` and appends
    the activated opacities; ``tile_count_spec = (tile_size, tile_width, tile_height)`` appends
    inline 2DGS AccuTile tile counts.
    """
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    if packed and (
        visible_only or vis_words or defer_activation_bwd or tile_count_spec is not None
    ):
        raise ValueError(
            "visible_only, vis_words, defer_activation_bwd and tile_count_spec need dense projection"
        )
    if defer_activation_bwd and (ell_opacities is None or C != 1):
        raise ValueError("defer_activation_bwd requires ell_opacities and single camera")
    if tile_count_spec is not None and ell_opacities is None:
        raise ValueError("tile_count_spec for 2DGS requires ell_opacities")
    out_prefix = (*batch_shape, C, N)
    if B * C * N == 0:
        if count_only:
            return jnp.zeros((0,), dtype=jnp.int32)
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
        base_empty = (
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
        if defer_activation_bwd:
            base_empty = (*base_empty, jnp.zeros(out_prefix, dtype=jnp.float32))
        if tile_count_spec is not None:
            base_empty = (*base_empty, jnp.zeros(out_prefix, dtype=jnp.int32))
        if vis_words:
            base_empty = (*base_empty, jnp.zeros((*out_prefix[:-1], cdiv(N, 32)), jnp.int32))
        return base_empty

    m_f = means.astype(jnp.float32).reshape(-1)
    q_f = quats.astype(jnp.float32).reshape(-1)
    s_f = scales.astype(jnp.float32).reshape(-1)
    vm_f = viewmats.astype(jnp.float32).reshape(-1)
    k_f = Ks.astype(jnp.float32).reshape(-1)

    if packed:
        if packed_slots is not None:
            slots, cap = packed_slots
            slots = jax.lax.stop_gradient(jnp.asarray(slots, dtype=jnp.int32).reshape(-1))
            if int(slots.shape[0]) != B * C * N:
                raise ValueError(
                    f"packed_slots length {int(slots.shape[0])} does not match B*C*N={B * C * N}"
                )
            indptr = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), slots[N - 1 :: N]])
            nnz = int(cap)
            padded = True
        else:
            vis_u8 = _proj_2dgs_fwd_pallas(
                jax.lax.stop_gradient(m_f),
                jax.lax.stop_gradient(q_f),
                jax.lax.stop_gradient(s_f),
                jax.lax.stop_gradient(vm_f),
                k_f,
                B=B,
                C=C,
                N=N,
                width=int(width),
                height=int(height),
                near_plane=float(near_plane),
                far_plane=float(far_plane),
                radius_clip=float(radius_clip),
                packed_mode=1,
            )
            slots = jnp.cumsum(vis_u8.astype(jnp.int32), dtype=jnp.int32)
            if count_only:
                return slots
            indptr = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), slots[N - 1 :: N]])
            if isinstance(slots, jax.core.Tracer):
                raise ValueError(
                    "fully_fused_projection_2dgs(..., packed=True) has data-dependent output length "
                    "and cannot be traced under jax.jit/vmap; pass packed=False inside @jax.jit."
                )
            nnz = int(slots[-1])
            padded = False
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
        b_ids, c_ids, g_ids, rad, m2d, dep, rt, nor = _proj_2dgs_packed_pallas_op(
            m_f,
            q_f,
            s_f,
            vm_f,
            k_f,
            slots,
            B,
            C,
            N,
            nnz,
            int(width),
            int(height),
            float(near_plane),
            float(far_plane),
            float(radius_clip),
            bool(compute_cam_grad),
            padded,
        )
        return (
            b_ids,
            c_ids,
            g_ids,
            indptr,
            rad.reshape(nnz, 2),
            m2d.reshape(nnz, 2),
            dep.reshape(nnz),
            rt.reshape(nnz, 3, 3),
            nor.reshape(nnz, 3),
        )

    has_ell_opa = ell_opacities is not None
    op_f = (
        (ell_opacities if defer_activation_bwd else jax.lax.stop_gradient(ell_opacities))
        .astype(jnp.float32)
        .reshape(-1)
        if has_ell_opa
        else jnp.zeros((1,), dtype=jnp.float32)
    )
    out = _proj_2dgs_pallas_op(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        op_f,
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
        bool(defer_activation_bwd),
        tile_count_spec,
    )
    rad, m2d, dep, rt, nor = out[:5]
    base_out = (
        rad.reshape(*out_prefix, 2),
        m2d.reshape(*out_prefix, 2),
        dep.reshape(*out_prefix),
        rt.reshape(*out_prefix, 3, 3),
        nor.reshape(*out_prefix, 3),
    )
    o_idx = 5
    if has_ell_opa:
        base_out = (
            *base_out,
            jax.lax.stop_gradient(out[o_idx].reshape(*out_prefix, 2)),
            jax.lax.stop_gradient(out[o_idx + 1].reshape(*out_prefix, 3)),
        )
        o_idx += 2
    if defer_activation_bwd:
        base_out = (*base_out, out[o_idx].reshape(*out_prefix))
        o_idx += 1
    if tile_count_spec is not None:
        base_out = (*base_out, jax.lax.stop_gradient(out[o_idx].reshape(*out_prefix)))
        o_idx += 1
    if vis_words:
        base_out = (*base_out, out[-1].reshape(*out_prefix[:-1], cdiv(N, 32)))
    return base_out


__all__ = ["fully_fused_projection_2dgs_pallas"]
