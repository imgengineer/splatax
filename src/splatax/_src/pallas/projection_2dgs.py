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

from ..kernel_utils import _unpack_cot_f32
from ..vma import vary_outputs, vma_bwd, vma_fwd
from ._projection_2dgs_bwd import _proj_2dgs_bwd_pallas
from ._projection_2dgs_fwd import _proj_2dgs_fwd_pallas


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
    rounding_seed: Array,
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
    n_active, rounding_seed = (
        jnp.asarray(x, jnp.int32).reshape(()) for x in (n_active, rounding_seed)
    )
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
        adam=(moments, lrs, n_active, rounding_seed, b1, b2, eps),
        scale_reg=scale_reg,
    )
    return (
        gm.reshape(n, 3),
        {**params, "quats": q.reshape(n, 4), "scales": s.reshape(n, 3)},
        {**exp_avgs, "quats": mq.reshape(n, 4), "scales": ms.reshape(n, 3)},
        {**exp_avg_sqs, "quats": vq.reshape(n, 4), "scales": vs.reshape(n, 3)},
    )


@functools.partial(
    jax.custom_vjp, nondiff_argnums=(7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22)
)
@vary_outputs
def _proj_2dgs_pallas_op(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    op_f,
    num_gaussians,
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
    words_only: bool,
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
        num_gaussians=num_gaussians if words_only else None,
    )


def _proj_2dgs_pallas_fwd(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    op_f,
    num_gaussians,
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
    words_only,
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
        num_gaussians=num_gaussians.value if words_only else None,
    )
    rad, m2d, _dep, rt, _nor = out[:5]
    # With words the backward reads its visibility from them, not from the radii.
    seen = out[-2 if words_only else -1] if emit_words else rad
    return out, (m_f, q_f, s_f, vm_f, k_f, seen, rt, m2d)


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
    words_only,
    res,
    cotangents,
):
    del width, height, near_plane, far_plane, radius_clip, ell_include_lp_pad, tile_count_spec
    del words_only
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
        None,
    )


_proj_2dgs_pallas_op.defvjp(
    vma_fwd(_proj_2dgs_pallas_fwd), vma_bwd(_proj_2dgs_pallas_bwd), symbolic_zeros=True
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
    ell_opacities: Array | None = None,
    ell_include_lp_pad: bool = True,
    visible_only: bool = False,
    vis_words: bool = False,
    defer_activation_bwd: bool = False,
    tile_count_spec: tuple[int, int, int] | tuple[int, int, int, bool] | None = None,
    num_gaussians: Array | None = None,
):
    """Pallas Mosaic GPU fused 2DGS projection matching fully_fused_projection_2dgs_cute.

    For the fused trainer: ``visible_only`` leaves the outputs of culled rows (and, with one
    camera, their gradients) unwritten except for radii and fused tile counts.
    ``vis_words`` appends visibility words (``int32``, shape ``(*batch_shape, C, ceil(N / 32))``).
    ``defer_activation_bwd`` fuses ``exp(scales)`` and ``sigmoid(ell_opacities)`` and appends
    the activated opacities; ``tile_count_spec = (tile_size, tile_width, tile_height)`` appends
    inline 2DGS AccuTile tile counts.

    ``num_gaussians``, for ``visible_only`` with one camera, ``tile_count_spec`` and ``vis_words``,
    leaves out the rows of the padding. Only the visibility words then tell which rows are visible:
    nothing else, also no radii and tile counts, is written for the others. Words in the same
    layout for the surfels with a tile count above 0 are appended.
    """
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    if defer_activation_bwd and (ell_opacities is None or C != 1):
        raise ValueError("defer_activation_bwd requires ell_opacities and single camera")
    if tile_count_spec is not None and ell_opacities is None:
        raise ValueError("tile_count_spec for 2DGS requires ell_opacities")
    out_prefix = (*batch_shape, C, N)
    if B * C * N == 0:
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
        jnp.asarray(N if num_gaussians is None else num_gaussians, jnp.int32).reshape(1),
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
        num_gaussians is not None,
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
    # The visibility words, and with ``num_gaussians`` those of the surfels that touch a tile.
    return *base_out, *(words.reshape(*out_prefix[:-1], cdiv(N, 32)) for words in out[o_idx:])
