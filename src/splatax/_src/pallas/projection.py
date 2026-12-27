# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU fused 3DGS, 2DGS, and UT pinhole projection forward & backward kernels."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import cdiv

from ..kernel_utils import _unpack_cot_f32
from ..vma import vary_outputs, vma_bwd, vma_fwd
from ._projection_3dgs_bwd import _proj_3dgs_bwd_pallas
from ._projection_3dgs_fwd import _proj_3dgs_fwd_pallas


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23),
)
@vary_outputs
def _proj_3dgs_pallas_op(
    m_f,
    q_f,
    s_f,
    cov_f,
    vm_f,
    k_f,
    op_f,
    B: int,
    C: int,
    N: int,
    width: int,
    height: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    use_covars: bool,
    calc_comp: bool,
    has_opa: bool,
    is_ortho: bool,
    compute_cam_grad: bool,
    visible_only: bool,
    defer_activation_bwd: bool,
    tile_count_spec: tuple[int, int, int, bool] | None,
):
    del compute_cam_grad, visible_only
    return _proj_3dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        cov_f,
        vm_f,
        k_f,
        op_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        use_covars=use_covars,
        calc_comp=calc_comp,
        has_opa=has_opa,
        is_ortho=is_ortho,
        fuse_activations=defer_activation_bwd,
        tile_count_spec=tile_count_spec,
    )


def _proj_3dgs_pallas_fwd(
    m_f,
    q_f,
    s_f,
    cov_f,
    vm_f,
    k_f,
    op_f,
    B,
    C,
    N,
    width,
    height,
    eps2d,
    near_plane,
    far_plane,
    radius_clip,
    use_covars,
    calc_comp,
    has_opa,
    is_ortho,
    compute_cam_grad,
    visible_only,
    defer_activation_bwd,
    tile_count_spec,
):
    del compute_cam_grad
    m_f, q_f, s_f, cov_f, vm_f, k_f, op_f = (
        m_f.value,
        q_f.value,
        s_f.value,
        cov_f.value,
        vm_f.value,
        k_f.value,
        op_f.value,
    )
    out = _proj_3dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        cov_f,
        vm_f,
        k_f,
        op_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        use_covars=use_covars,
        calc_comp=calc_comp,
        has_opa=has_opa,
        is_ortho=is_ortho,
        visible_only=visible_only,
        fuse_activations=defer_activation_bwd,
        tile_count_spec=tile_count_spec,
    )
    return out, (m_f, q_f, s_f, cov_f, vm_f, k_f, op_f, out[0], out[4])


def _proj_3dgs_pallas_bwd(
    B,
    C,
    N,
    width,
    height,
    eps2d,
    near_plane,
    far_plane,
    radius_clip,
    use_covars,
    calc_comp,
    has_opa,
    is_ortho,
    compute_cam_grad,
    visible_only,
    defer_activation_bwd,
    tile_count_spec,
    res,
    cotangents,
):
    del near_plane, far_plane, radius_clip, has_opa, tile_count_spec
    m_f, q_f, s_f, cov_f, vm_f, k_f, op_f, rad, cmp_ = res
    _, v_m2d, v_dep, v_con, v_cmp = cotangents[:5]
    hm2d, vm2d_a = _unpack_cot_f32(v_m2d)
    hdep, vdep_a = _unpack_cot_f32(v_dep)
    hcon, vcon_a = _unpack_cot_f32(v_con)
    hcmp, vcmp_a = _unpack_cot_f32(v_cmp)
    # The trainer tail applies exp' and sigmoid'. Without calc_comp, pass dL/d(activated opacity)
    # straight through; with calc_comp, the backward splits dL/d(sig*comp) into v_cov2d and g_op.
    fuse_comp_opa = bool(defer_activation_bwd and calc_comp and hcmp)
    g_op = vcmp_a if (defer_activation_bwd and not calc_comp and hcmp) else None
    if defer_activation_bwd:
        cmp_ = jnp.zeros((1,), dtype=jnp.float32)
        if not calc_comp:
            hcmp = False
            vcmp_a = cmp_
    bwd_out = _proj_3dgs_bwd_pallas(
        m_f,
        q_f,
        s_f,
        cov_f,
        vm_f,
        k_f,
        rad,
        cmp_,
        vm2d_a,
        vdep_a,
        vcon_a,
        vcmp_a,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        eps2d=eps2d,
        use_covars=use_covars,
        calc_comp=calc_comp,
        is_ortho=is_ortho,
        compute_cam_grad=compute_cam_grad,
        has_m2d_grad=hm2d,
        has_dep_grad=hdep,
        has_con_grad=hcon,
        has_cmp_grad=hcmp,
        visible_only=visible_only,
        fuse_activations=defer_activation_bwd,
        opa_1d=op_f if fuse_comp_opa else None,
    )
    if fuse_comp_opa:
        gm, gq, gs, gcov, gvm, g_op = bwd_out
    else:
        gm, gq, gs, gcov, gvm = bwd_out
    return (
        gm,
        gq if not use_covars else jnp.broadcast_to(jnp.float32(0.0), q_f.shape),
        gs if not use_covars else jnp.broadcast_to(jnp.float32(0.0), s_f.shape),
        gcov if use_covars else jnp.broadcast_to(jnp.float32(0.0), cov_f.shape),
        gvm if compute_cam_grad else jnp.broadcast_to(jnp.float32(0.0), vm_f.shape),
        jnp.broadcast_to(jnp.float32(0.0), k_f.shape),
        g_op,
    )


_proj_3dgs_pallas_op.defvjp(
    vma_fwd(_proj_3dgs_pallas_fwd), vma_bwd(_proj_3dgs_pallas_bwd), symbolic_zeros=True
)


def fully_fused_projection_pallas(
    means: Array,
    covars: Array | None,
    quats: Array | None,
    scales: Array | None,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    eps2d: float = 0.3,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    calc_compensations: bool = False,
    camera_model: str = "pinhole",
    opacities: Array | None = None,
    compute_cam_grad: bool = True,
    visible_only: bool = False,
    defer_activation_bwd: bool = False,
    tile_count_spec: tuple[int, int, int, bool] | None = None,
):
    """Pallas Mosaic GPU fused 3DGS projection matching fully_fused_projection_cute.

    ``visible_only`` is reserved for the fused trainer. During differentiation the kernel leaves
    culled rows unwritten except for radii. Both forward and backward consumers must mask these
    rows using the radii.

    ``defer_activation_bwd`` is also trainer-only: take log-scales and opacity logits,
    return activated opacity instead of compensation, and leave both activation
    derivatives to the Adam tail.

    ``tile_count_spec`` (optional ``(tile_size, tile_width, tile_height, inline_meta)``)
    fuses 3DGS AccuTile tile counting directly into the projection with opacities and
    appends ``tile_counts`` (``int32``, shape ``(*batch_shape, C, N)``) to the returned tuple,
    followed by visibility words (``int32``, shape ``(*batch_shape, C, ceil(N / 32))``): bit
    ``j`` of word ``w`` is set when both radii of Gaussian ``32 * w + j`` are positive.
    """
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    out_prefix = (*batch_shape, C, N)
    if tile_count_spec is not None and (opacities is None):
        raise ValueError("tile_count_spec requires opacities")
    if defer_activation_bwd and (
        covars is not None
        or opacities is None
        or C != 1
        or B * N == 0
        or opacities.shape != (*batch_shape, N)
    ):
        raise ValueError("defer_activation_bwd requires single-camera scales and opacities")
    if B * C * N == 0:
        empty_dense = (
            jnp.zeros((*out_prefix, 2), dtype=jnp.int32),
            jnp.zeros((*out_prefix, 2), dtype=jnp.float32),
            jnp.zeros(out_prefix, dtype=jnp.float32),
            jnp.zeros((*out_prefix, 3), dtype=jnp.float32),
            jnp.zeros(out_prefix, dtype=jnp.float32) if calc_compensations else None,
        )
        if tile_count_spec is not None:
            return (
                *empty_dense,
                jnp.zeros(out_prefix, dtype=jnp.int32),
                jnp.zeros((*out_prefix[:-1], (out_prefix[-1] + 31) // 32), dtype=jnp.int32),
            )
        return empty_dense

    use_covars = covars is not None
    is_ortho = camera_model == "ortho"
    has_opa = opacities is not None
    m_f = means.astype(jnp.float32).reshape(-1)
    vm_f = viewmats.astype(jnp.float32).reshape(-1)
    k_f = Ks.astype(jnp.float32).reshape(-1)
    if use_covars:
        assert covars is not None
        if covars.ndim >= 3 and covars.shape[-2:] == (3, 3):
            cov6 = jnp.stack(
                [
                    covars[..., 0, 0],
                    0.5 * (covars[..., 0, 1] + covars[..., 1, 0]),
                    0.5 * (covars[..., 0, 2] + covars[..., 2, 0]),
                    covars[..., 1, 1],
                    0.5 * (covars[..., 1, 2] + covars[..., 2, 1]),
                    covars[..., 2, 2],
                ],
                axis=-1,
            )
        else:
            cov6 = covars
        cov_f = cov6.astype(jnp.float32).reshape(-1)
        q_f = jnp.zeros((1,), dtype=jnp.float32)
        s_f = jnp.zeros((1,), dtype=jnp.float32)
    else:
        assert quats is not None and scales is not None
        cov_f = jnp.zeros((1,), dtype=jnp.float32)
        q_f = quats.astype(jnp.float32).reshape(-1)
        s_f = scales.astype(jnp.float32).reshape(-1)
    if opacities is None:
        op_f = jnp.zeros((1,), dtype=jnp.float32)
    else:
        op_f = jnp.broadcast_to(opacities, (*batch_shape, N)).astype(jnp.float32).reshape(-1)
        if not defer_activation_bwd:
            op_f = jax.lax.stop_gradient(op_f)

    op_out = _proj_3dgs_pallas_op(
        m_f,
        q_f,
        s_f,
        cov_f,
        vm_f,
        k_f,
        op_f,
        B,
        C,
        N,
        int(width),
        int(height),
        float(eps2d),
        float(near_plane),
        float(far_plane),
        float(radius_clip),
        use_covars,
        bool(calc_compensations),
        has_opa,
        is_ortho,
        bool(compute_cam_grad),
        visible_only,
        defer_activation_bwd,
        tile_count_spec,
    )
    rad, m2d, dep, con, cmp_ = op_out[:5]
    dense_out = (
        rad.reshape(*out_prefix, 2),
        m2d.reshape(*out_prefix, 2),
        dep.reshape(*out_prefix),
        con.reshape(*out_prefix, 3),
        cmp_.reshape(*out_prefix) if calc_compensations or defer_activation_bwd else None,
    )
    if tile_count_spec is not None:
        return (
            *dense_out,
            op_out[5].reshape(*out_prefix),
            op_out[6].reshape(*out_prefix[:-1], cdiv(N, 32)),
        )
    return dense_out


def project_rows_pallas(
    means: Array,
    quats: Array,
    log_scales: Array,
    logit_opacities: Array,
    sh0: Array,
    shN: Array,
    sh_degree: Array,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    *,
    num_gaussians: Array,
    tile_count_spec: tuple[int, int, int, bool],
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    calc_compensations: bool,
) -> tuple[Array, Array, Array, Array, Array]:
    """Rows of the rasterizer for one pinhole camera of a training step, without a gradient.

    One kernel projects the first ``num_gaussians`` Gaussians, counts their tiles, and evaluates
    the colors of those that touch a tile. This takes fewer passes over the memory than separate
    kernels for the projection and the rows. If ``num_gaussians`` is not a multiple of 32, the rest
    of the last group of 32 has to be transparent.

    Returns the rows ``(1, N, 12)`` of :func:`_mlir_row_3dgs`, the depths and the numbers of tiles
    ``(1, N)``, and the bits of the Gaussians that are visible and of those that touch a tile, both
    ``(1, ceil(N / 32))``. The first three are only written for groups of 32 Gaussians in which one
    touches a tile.
    """
    n = int(means.shape[0])
    arrays = (means, quats, log_scales, jnp.zeros((1,)), viewmats, Ks, logit_opacities)
    row_inputs = (
        jnp.asarray(num_gaussians, jnp.int32).reshape(1),
        sh0.astype(jnp.float32).reshape(-1),
        shN.reshape(-1),
        jnp.asarray(sh_degree, jnp.int32).reshape(1),
    )
    out = _proj_3dgs_fwd_pallas(
        *(jax.lax.stop_gradient(x).astype(jnp.float32).reshape(-1) for x in arrays),
        B=1,
        C=1,
        N=n,
        width=width,
        height=height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        use_covars=False,
        calc_comp=calc_compensations,
        has_opa=True,
        is_ortho=False,
        fuse_activations=True,
        tile_count_spec=tile_count_spec,
        row_inputs=jax.lax.stop_gradient(row_inputs),
    )
    rows, depths, counts, vis_words, tile_words = (x.reshape(1, -1) for x in out)
    return rows.reshape(1, n, -1), depths, counts, vis_words, tile_words


def _projection_adam_pallas(
    params: dict[str, Array],
    exp_avgs: dict[str, Array],
    exp_avg_sqs: dict[str, Array],
    viewmats: Array,
    Ks: Array,
    radii: Array | None,
    g_means2d: Array,
    g_conics: Array,
    *,
    g_opacities: Array | None = None,
    width: int,
    height: int,
    eps2d: float,
    n_active: Array,
    rounding_seed: Array,
    lrs: Array,
    b1: float,
    b2: float,
    eps: float,
    calc_comp: bool = False,
    scale_reg: float = 0.0,
    vis_words: Array | None = None,
):
    """Trainer-only RGB pullback, which updates the means, quaternions and scales.

    The first result is ``None``: no gradient of the means is left for the rest of the update.
    ``vis_words`` (the projection's visibility words of ``radii``) replaces the radii read.
    """
    n = params["means"].shape[0]
    updated = ("quats", "scales", "means")
    moments = tuple(group[name] for name in updated for group in (exp_avgs, exp_avg_sqs))
    n_active, rounding_seed = (
        jnp.asarray(x, jnp.int32).reshape(1) for x in (n_active, rounding_seed)
    )
    dummy = jnp.zeros((1,), jnp.float32)
    res_t = _proj_3dgs_bwd_pallas(
        params["means"].reshape(-1),
        params["quats"].reshape(-1),
        params["scales"].reshape(-1),
        dummy,
        viewmats.astype(jnp.float32).reshape(-1),
        Ks.astype(jnp.float32).reshape(-1),
        None if radii is None else radii.reshape(-1),
        dummy,
        g_means2d.reshape(-1),
        dummy,
        g_conics.reshape(-1),
        g_opacities.reshape(-1) if (calc_comp and g_opacities is not None) else dummy,
        B=1,
        C=1,
        N=n,
        width=width,
        height=height,
        eps2d=eps2d,
        use_covars=False,
        calc_comp=calc_comp,
        is_ortho=False,
        compute_cam_grad=False,
        has_dep_grad=False,
        has_cmp_grad=bool(calc_comp and g_opacities is not None),
        visible_only=True,
        fuse_activations=True,
        adam=(moments, lrs, n_active, rounding_seed, b1, b2, eps),
        opa_1d=params["opacities"].reshape(-1) if calc_comp else None,
        scale_reg=scale_reg,
        vis_words_1d=None if vis_words is None else vis_words.reshape(-1),
    )
    if calc_comp and g_opacities is not None:
        means, q, s, gop, mq, vq, ms, vs, mm, vm = res_t
        g_op_out: Array | None = gop.reshape(g_opacities.shape)
    else:
        means, q, s, mq, vq, ms, vs, mm, vm = res_t
        g_op_out = g_opacities

    def replaced(group: dict[str, Array], *new: Array) -> dict[str, Array]:
        arrays = zip(updated, new, strict=True)
        return {**group, **{name: x.reshape(group[name].shape) for name, x in arrays}}

    return (
        None,
        g_op_out,
        replaced(params, q, s, means),
        replaced(exp_avgs, mq, ms, mm),
        replaced(exp_avg_sqs, vq, vs, vm),
    )
