# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL GPU Fused 3DGS Projection (pinhole & ortho) forward & backward kernels."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import Array

from ..kernel_utils import _unpack_cot_f32
from ..vma import vary_outputs, vma_bwd, vma_fwd
from ._projection_3dgs_bwd import (
    launch_proj_3dgs_adam,
    launch_proj_3dgs_bwd,
)
from ._projection_3dgs_fwd import launch_proj_3dgs_fwd


@functools.lru_cache(maxsize=256)
def _get_proj_fwd_call(
    n_bc: int,
    n_cams: int,
    n_gauss: int,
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
    visible_only: bool = False,
    fuse_activations: bool = False,
    tc_ts: int = 0,
    tc_tw: int = 0,
    tc_th: int = 0,
    tc_inl: bool = False,
):
    from cutlass.jax import cutlass_call

    n_total = n_bc * n_gauss
    has_tc = bool(has_opa and tc_ts > 0)
    n_vis_words = (n_gauss + 31) // 32
    return cutlass_call(
        launch_proj_3dgs_fwd,
        compile_key=launch_proj_3dgs_fwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((n_total * 2,), jnp.int32),
            jax.ShapeDtypeStruct((n_total * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_total,), jnp.float32),
            jax.ShapeDtypeStruct((n_total * 3,), jnp.float32),
            jax.ShapeDtypeStruct((n_total if calc_comp or fuse_activations else 1,), jnp.float32),
            jax.ShapeDtypeStruct((n_total if has_tc else 1,), jnp.int32),
            jax.ShapeDtypeStruct((n_bc * n_vis_words if has_tc else 1,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_bc=n_bc,
        n_cams=n_cams,
        n_gauss=n_gauss,
        n_vis_words=n_vis_words,
        width=width,
        height=height,
        tc_ts=tc_ts,
        tc_tw=tc_tw,
        tc_th=tc_th,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        use_covars=use_covars,
        calc_comp=calc_comp,
        has_opa=has_opa,
        is_ortho=is_ortho,
        visible_only=visible_only,
        fuse_activations=fuse_activations,
        has_tc=has_tc,
        tc_inl=bool(tc_inl and has_tc),
    )


@functools.lru_cache(maxsize=256)
def _get_proj_bwd_call(
    bn_count: int,
    bc_count: int,
    n_total: int,
    n_cams: int,
    n_gauss: int,
    width: int,
    height: int,
    eps2d: float,
    use_covars: bool,
    calc_comp: bool,
    is_ortho: bool,
    single_cam: bool,
    compute_cam_grad: bool,
    has_m2d_grad: bool = True,
    has_dep_grad: bool = True,
    has_con_grad: bool = True,
    has_cmp_grad: bool = True,
    visible_only: bool = False,
    fuse_activations: bool = False,
    fuse_comp_opa: bool = False,
    has_vis_words: bool = False,
):
    from cutlass.jax import cutlass_call

    bn_alloc = max(bn_count, 1)
    bc_alloc = max(bc_count, 1)
    gvm_alloc = bc_alloc * 16 if compute_cam_grad else 1
    gopa_alloc = bn_alloc if fuse_comp_opa else 1
    n_vis_words = (n_gauss + 31) // 32
    return cutlass_call(
        launch_proj_3dgs_bwd,
        compile_key=launch_proj_3dgs_bwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((bn_alloc * 3,), jnp.float32),
            jax.ShapeDtypeStruct((bn_alloc * 4 if not use_covars else 1,), jnp.float32),
            jax.ShapeDtypeStruct((bn_alloc * 3 if not use_covars else 1,), jnp.float32),
            jax.ShapeDtypeStruct((bn_alloc * 6 if use_covars else 1,), jnp.float32),
            jax.ShapeDtypeStruct((gvm_alloc,), jnp.float32),
            jax.ShapeDtypeStruct((gopa_alloc,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        bn_count=bn_count,
        bc_count=bc_count,
        n_total=n_total,
        n_cams=n_cams,
        n_gauss=n_gauss,
        n_vis_words=n_vis_words,
        width=width,
        height=height,
        eps2d=eps2d,
        use_covars=use_covars,
        calc_comp=calc_comp,
        is_ortho=is_ortho,
        single_cam=single_cam,
        compute_cam_grad=compute_cam_grad,
        has_m2d_grad=has_m2d_grad,
        has_dep_grad=has_dep_grad,
        has_con_grad=has_con_grad,
        has_cmp_grad=has_cmp_grad,
        visible_only=visible_only and single_cam,
        fuse_activations=fuse_activations,
        fuse_comp_opa=fuse_comp_opa,
        has_vis_words=has_vis_words,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=tuple(range(7, 25)),
)
@vary_outputs
def _proj_3dgs_op(
    m_a,
    q_a,
    s_a,
    cov_a,
    vm_a,
    ks_a,
    opa_a,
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
    single_cam: bool,
    compute_cam_grad: bool,
    visible_only: bool,
    defer_activation_bwd: bool,
    tile_count_spec: tuple[int, int, int, bool] | None,
):
    del single_cam, compute_cam_grad, visible_only
    tc_ts, tc_tw, tc_th, tc_inl = (
        (
            int(tile_count_spec[0]),
            int(tile_count_spec[1]),
            int(tile_count_spec[2]),
            bool(tile_count_spec[3]),
        )
        if (tile_count_spec is not None and has_opa)
        else (0, 0, 0, False)
    )
    fwd = _get_proj_fwd_call(
        B * C,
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
        False,
        defer_activation_bwd,
        tc_ts,
        tc_tw,
        tc_th,
        tc_inl,
    )
    r, m2d, d, con, comp, counts, vwords = fwd(m_a, q_a, s_a, cov_a, vm_a, ks_a, opa_a)
    if tc_ts > 0:
        return r, m2d, d, con, comp, counts, vwords
    return r, m2d, d, con, comp


def _proj_3dgs_fwd(
    m_a,
    q_a,
    s_a,
    cov_a,
    vm_a,
    ks_a,
    opa_a,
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
    single_cam,
    compute_cam_grad,
    visible_only,
    defer_activation_bwd,
    tile_count_spec,
):
    del single_cam, compute_cam_grad
    m_a, q_a, s_a, cov_a, vm_a, ks_a, opa_a = (
        m_a.value,
        q_a.value,
        s_a.value,
        cov_a.value,
        vm_a.value,
        ks_a.value,
        opa_a.value,
    )
    tc_ts, tc_tw, tc_th, tc_inl = (
        (
            int(tile_count_spec[0]),
            int(tile_count_spec[1]),
            int(tile_count_spec[2]),
            bool(tile_count_spec[3]),
        )
        if (tile_count_spec is not None and has_opa)
        else (0, 0, 0, False)
    )
    fwd = _get_proj_fwd_call(
        B * C,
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
        visible_only,
        defer_activation_bwd,
        tc_ts,
        tc_tw,
        tc_th,
        tc_inl,
    )
    r, m2d, d, con, comp, counts, vwords = fwd(m_a, q_a, s_a, cov_a, vm_a, ks_a, opa_a)
    out = (r, m2d, d, con, comp, counts, vwords) if tc_ts > 0 else (r, m2d, d, con, comp)
    rad_or_words = vwords if tc_ts > 0 else r
    return out, (m_a, q_a, s_a, cov_a, vm_a, ks_a, opa_a, rad_or_words, con, comp)


def _proj_3dgs_bwd(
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
    single_cam,
    compute_cam_grad,
    visible_only,
    defer_activation_bwd,
    tile_count_spec,
    res,
    cotangents,
):
    del near_plane, far_plane, radius_clip
    m_a, q_a, s_a, cov_a, vm_a, ks_a, opa_a, rad_or_words, con, comp = res
    _vr, vm2d, vd, vcon, vcomp = cotangents[:5]
    hm2d, vm2d_a = _unpack_cot_f32(vm2d)
    hdep, vd_a = _unpack_cot_f32(vd)
    hcon, vcon_a = _unpack_cot_f32(vcon)
    hcmp, vcomp_a = _unpack_cot_f32(vcomp)
    fuse_comp_opa = bool(defer_activation_bwd and calc_comp and hcmp)
    g_op_pass = (
        (vcomp_a if single_cam else jnp.sum(vcomp_a.reshape(B, C, N), axis=1).reshape(-1))
        if (defer_activation_bwd and not calc_comp and hcmp)
        else None
    )
    if defer_activation_bwd:
        comp = jnp.zeros((1,), dtype=jnp.float32)
        if not calc_comp:
            hcmp = False
            vcomp_a = comp
    has_vis_words = bool(tile_count_spec is not None and has_opa)
    bwd = _get_proj_bwd_call(
        B * N,
        B * C,
        B * C * N,
        C,
        N,
        width,
        height,
        eps2d,
        use_covars,
        calc_comp,
        is_ortho,
        single_cam,
        compute_cam_grad,
        hm2d,
        hdep,
        hcon,
        hcmp,
        visible_only,
        defer_activation_bwd,
        fuse_comp_opa,
        has_vis_words,
    )
    gm, gq, gs, gcov, gvm, gopa = bwd(
        m_a,
        q_a,
        s_a,
        cov_a,
        vm_a,
        ks_a,
        opa_a if fuse_comp_opa else jnp.zeros((1,), dtype=jnp.float32),
        rad_or_words,
        con,
        comp,
        vm2d_a,
        vd_a,
        vcon_a,
        vcomp_a,
    )
    gq_ret = jnp.zeros_like(q_a) if use_covars else gq
    gs_ret = jnp.zeros_like(s_a) if use_covars else gs
    gcov_ret = gcov if use_covars else jnp.zeros_like(cov_a)
    gvm_ret = gvm if compute_cam_grad else jnp.zeros_like(vm_a)
    if fuse_comp_opa:
        gopa_ret = gopa
    elif g_op_pass is not None:
        gopa_ret = g_op_pass
    else:
        gopa_ret = jnp.zeros_like(opa_a)
    return gm, gq_ret, gs_ret, gcov_ret, gvm_ret, jnp.zeros_like(ks_a), gopa_ret


_proj_3dgs_op.defvjp(vma_fwd(_proj_3dgs_fwd), vma_bwd(_proj_3dgs_bwd), symbolic_zeros=True)


def fully_fused_projection_cute(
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
    """CuTe GPU fused 3DGS projection with exact analytical custom_vjp."""
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    is_ortho = camera_model == "ortho"
    use_covars = covars is not None
    has_opa = opacities is not None
    single_cam = C == 1
    if tile_count_spec is not None and not has_opa:
        raise ValueError("tile_count_spec requires opacities")
    if defer_activation_bwd and (
        use_covars or opacities is None or B * N == 0 or opacities.shape != (*batch_shape, N)
    ):
        raise ValueError("defer_activation_bwd requires scales and opacities")

    if B * C * N == 0:
        out_b = (*batch_shape, C, N)
        empty_dense = (
            jnp.zeros((*out_b, 2), dtype=jnp.int32),
            jnp.zeros((*out_b, 2), dtype=jnp.float32),
            jnp.zeros(out_b, dtype=jnp.float32),
            jnp.zeros((*out_b, 3), dtype=jnp.float32),
            jnp.zeros(out_b, dtype=jnp.float32) if calc_compensations else None,
        )
        if tile_count_spec is not None:
            return (
                *empty_dense,
                jnp.zeros(out_b, dtype=jnp.int32),
                jnp.zeros((*out_b[:-1], (N + 31) // 32), dtype=jnp.int32),
            )
        return empty_dense

    means_1d = means.astype(jnp.float32).reshape(-1)
    vm_1d = viewmats.astype(jnp.float32).reshape(-1)
    ks_1d = jax.lax.stop_gradient(
        jnp.broadcast_to(Ks, (*batch_shape, C, 3, 3)).astype(jnp.float32).reshape(-1)
    )
    if not has_opa:
        opa_1d = jax.lax.stop_gradient(jnp.zeros((1,), dtype=jnp.float32))
    else:
        assert opacities is not None
        opa_1d = jnp.broadcast_to(opacities, (*batch_shape, N)).astype(jnp.float32).reshape(-1)
        if not defer_activation_bwd:
            opa_1d = jax.lax.stop_gradient(opa_1d)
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
        cov_1d = cov6.astype(jnp.float32).reshape(-1)
        q_1d = jnp.zeros((1,), dtype=jnp.float32)
        s_1d = jnp.zeros((1,), dtype=jnp.float32)
    else:
        assert quats is not None and scales is not None
        cov_1d = jnp.zeros((1,), dtype=jnp.float32)
        q_1d = quats.astype(jnp.float32).reshape(-1)
        s_1d = scales.astype(jnp.float32).reshape(-1)

    op_out = _proj_3dgs_op(
        means_1d,
        q_1d,
        s_1d,
        cov_1d,
        vm_1d,
        ks_1d,
        opa_1d,
        B,
        C,
        N,
        width,
        height,
        float(eps2d),
        float(near_plane),
        float(far_plane),
        float(radius_clip),
        use_covars,
        calc_compensations,
        has_opa,
        is_ortho,
        single_cam,
        bool(compute_cam_grad),
        bool(visible_only),
        bool(defer_activation_bwd),
        tile_count_spec,
    )
    r, m2d, d, con, comp = op_out[:5]
    out_b = (*batch_shape, C, N)
    dense_out = (
        r.reshape(*out_b, 2),
        m2d.reshape(*out_b, 2),
        d.reshape(*out_b),
        con.reshape(*out_b, 3),
        comp.reshape(*out_b) if (calc_compensations or defer_activation_bwd) else None,
    )
    if tile_count_spec is not None:
        return (
            *dense_out,
            op_out[5].reshape(*out_b),
            op_out[6].reshape(*batch_shape, C, (N + 31) // 32),
        )
    return dense_out


@functools.lru_cache(maxsize=256)
def _get_proj_3dgs_adam_call(
    n_cams: int,
    n_gauss: int,
    width: int,
    height: int,
    eps2d: float,
    calc_comp: bool,
    reduce_opa: bool,
    has_vis_words: bool,
    scale_reg: float,
    b1: float,
    b2: float,
    eps: float,
    moment_types: tuple[str, str, str, str],
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_proj_3dgs_adam,
        compile_key=launch_proj_3dgs_adam,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((n_gauss * 3,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss if (calc_comp or reduce_opa) else 1,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss * 4,), jnp.float32),
            jax.ShapeDtypeStruct((n_gauss * 3,), jnp.float32),
            *(
                jax.ShapeDtypeStruct((n_gauss * k,), dtype)
                for k, dtype in zip((4, 4, 3, 3), moment_types, strict=True)
            ),
        ),
        input_output_aliases={1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7},
        use_static_tensors=True,
        vmap_method="sequential",
        n_cams=n_cams,
        n_gauss=n_gauss,
        n_vis_words=(n_gauss + 31) // 32,
        width=width,
        height=height,
        eps2d=float(eps2d),
        calc_comp=calc_comp,
        reduce_opa=reduce_opa,
        has_vis_words=has_vis_words,
        has_scale_reg=scale_reg > 0.0,
        scale_reg=float(scale_reg),
        b1=float(b1),
        one_m_b1=float(1.0 - b1),
        b2=float(b2),
        one_m_b2=float(1.0 - b2),
        eps=float(eps),
    )


def _projection_adam_cute(
    params: dict[str, Array],
    exp_avgs: dict[str, Array],
    exp_avg_sqs: dict[str, Array],
    viewmats: Array,
    Ks: Array,
    radii: Array,
    conics: Array,
    g_means2d: Array,
    g_conics: Array,
    *,
    g_opacities: Array | None = None,
    width: int,
    height: int,
    n_active: Array,
    rounding_seed: Array,
    lrs: Array,
    b1: float,
    b2: float,
    eps: float,
    calc_comp: bool = False,
    eps2d: float = 0.3,
    scale_reg: float = 0.0,
    vis_words: Array | None = None,
):
    """Trainer-only fused 3DGS projection pullback + in-place quats/scales Adam."""
    n = int(params["means"].shape[0])
    if n == 0:
        return jnp.zeros((0, 3), jnp.float32), g_opacities, params, exp_avgs, exp_avg_sqs
    n_cams = int(viewmats.size // 16)
    n_vis_words = (n + 31) // 32
    eff_comp = bool(calc_comp and g_opacities is not None)
    reduce_opa = bool(n_cams > 1 and g_opacities is not None)
    use_words = bool(vis_words is not None and int(vis_words.size) == n_cams * n_vis_words)
    dummy = jnp.zeros((1,), dtype=jnp.float32)
    rad_arg = (
        vis_words.astype(jnp.int32).reshape(-1)
        if (use_words and vis_words is not None)
        else radii.astype(jnp.int32).reshape(-1)
    )
    moments = [x[name] for name in ("quats", "scales") for x in (exp_avgs, exp_avg_sqs)]
    call = _get_proj_3dgs_adam_call(
        n_cams,
        n,
        int(width),
        int(height),
        float(eps2d),
        eff_comp,
        reduce_opa,
        use_words,
        float(scale_reg),
        float(b1),
        float(b2),
        float(eps),
        tuple(x.dtype.name for x in moments),
    )
    gm, gop, q_new, s_new, mq_new, vq_new, ms_new, vs_new = call(
        params["means"].astype(jnp.float32).reshape(-1),
        params["quats"].astype(jnp.float32).reshape(-1),
        params["scales"].astype(jnp.float32).reshape(-1),
        *(x.reshape(-1) for x in moments),
        viewmats.astype(jnp.float32).reshape(-1),
        Ks.astype(jnp.float32).reshape(-1),
        params["opacities"].astype(jnp.float32).reshape(-1) if eff_comp else dummy,
        rad_arg,
        conics.astype(jnp.float32).reshape(-1),
        g_means2d.astype(jnp.float32).reshape(-1),
        g_conics.astype(jnp.float32).reshape(-1),
        g_opacities.astype(jnp.float32).reshape(-1)
        if ((eff_comp or reduce_opa) and g_opacities is not None)
        else dummy,
        lrs.astype(jnp.float32).reshape(6),
        jnp.stack([jnp.asarray(x, jnp.int32).reshape(()) for x in (n_active, rounding_seed)]),
    )
    if (eff_comp or reduce_opa) and g_opacities is not None:
        g_op_out: Array | None = gop.reshape(n) if reduce_opa else gop.reshape(g_opacities.shape)
    else:
        g_op_out = g_opacities
    return (
        gm.reshape(n, 3),
        g_op_out,
        {**params, "quats": q_new.reshape(n, 4), "scales": s_new.reshape(n, 3)},
        {**exp_avgs, "quats": mq_new.reshape(n, 4), "scales": ms_new.reshape(n, 3)},
        {**exp_avg_sqs, "quats": vq_new.reshape(n, 4), "scales": vs_new.reshape(n, 3)},
    )
