# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL pinhole fast-path UT projection kernel."""

from __future__ import annotations

import functools
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from jax import Array

from ..constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND, MIN_COMPENSATION
from ._common import install_cutlass_jax_rules

_LN2 = 0.6931471805599453

# Install the JAX rules for cutlass_call before this module binds a kernel. Under
# jax.shard_map, its outputs are otherwise typed as identical on every device. The other
# kernel modules install them by importing helpers from _common; this one imports none.
install_cutlass_jax_rules()


@cute.kernel
def _proj_ut_pinhole_kernel(
    means: cute.Tensor,  # [B * N * 3]
    quats: cute.Tensor,  # [B * N * 4]
    scales: cute.Tensor,  # [B * N * 3]
    opacities: cute.Tensor,  # [B * N] or [1]
    viewmats: cute.Tensor,  # [B * C * 16]
    Ks: cute.Tensor,  # [B * C * 9]
    out_radii: cute.Tensor,  # [B * C * N * 2] i32
    out_means2d: cute.Tensor,  # [B * C * N * 2] f32
    out_depths: cute.Tensor,  # [B * C * N] f32
    out_conics: cute.Tensor,  # [B * C * N * 3] f32
    out_comp: cute.Tensor,  # [B * C * N] f32 or [1]
    n_total: int,
    n_cams: int,
    n_gauss: int,
    width: int,
    height: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    w0_m: float,
    w0_c: float,
    wi: float,
    sqrt_d_lam: float,
    margin_factor: float,
    require_all_valid: cutlass.Constexpr,
    has_opacities: cutlass.Constexpr,
    calc_comp: cutlass.Constexpr,
    global_z_order: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    idx = bidx * 256 + tid
    if idx < n_total:
        bc = idx // n_gauss
        b = bc // n_cams
        n = idx - bc * n_gauss
        bn = b * n_gauss + n

        qw = quats[bn * 4]
        qx = quats[bn * 4 + 1]
        qy = quats[bn * 4 + 2]
        qz = quats[bn * 4 + 3]
        q2 = qw * qw + qx * qx + qy * qy + qz * qz
        sx = scales[bn * 3]
        sy = scales[bn * 3 + 1]
        sz = scales[bn * 3 + 2]
        eps_f = cute.Float32(1.1920929e-7)
        valid = q2 > eps_f and sx > eps_f and sy > eps_f and sz > eps_f

        rx = cutlass.Int32(0)
        ry = cutlass.Int32(0)
        mx2 = cute.Float32(0.0)
        my2 = cute.Float32(0.0)
        depth_out = cute.Float32(0.0)
        con0 = cute.Float32(0.0)
        con1 = cute.Float32(0.0)
        con2 = cute.Float32(0.0)
        comp_val = cute.Float32(0.0)

        if valid:
            vm_b = bc * 16
            R00 = viewmats[vm_b]
            R01 = viewmats[vm_b + 1]
            R02 = viewmats[vm_b + 2]
            t0 = viewmats[vm_b + 3]
            R10 = viewmats[vm_b + 4]
            R11 = viewmats[vm_b + 5]
            R12 = viewmats[vm_b + 6]
            t1 = viewmats[vm_b + 7]
            R20 = viewmats[vm_b + 8]
            R21 = viewmats[vm_b + 9]
            R22 = viewmats[vm_b + 10]
            t2 = viewmats[vm_b + 11]

            mx = means[bn * 3]
            my = means[bn * 3 + 1]
            mz = means[bn * 3 + 2]
            mc0 = R00 * mx + R01 * my + R02 * mz + t0
            mc1 = R10 * mx + R11 * my + R12 * mz + t1
            mc2 = R20 * mx + R21 * my + R22 * mz + t2

            if mc2 < near_plane or mc2 > far_plane:
                valid = False
            else:
                depth_out = (
                    mc2
                    if cutlass.const_expr(global_z_order)
                    else cute.sqrt(mc0 * mc0 + mc1 * mc1 + mc2 * mc2)
                )
                q_inv = cute.rsqrt(q2)
                w = qw * q_inv
                x = qx * q_inv
                y = qy * q_inv
                z = qz * q_inv
                # Camera-space delta vectors: d_k = sqrt_d_lam * s_k * (R_cw @ R_q[:, k])
                r00 = cute.Float32(1.0) - cute.Float32(2.0) * (y * y + z * z)
                r01 = cute.Float32(2.0) * (x * y - w * z)
                r02 = cute.Float32(2.0) * (x * z + w * y)
                r10 = cute.Float32(2.0) * (x * y + w * z)
                r11 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + z * z)
                r12 = cute.Float32(2.0) * (y * z - w * x)
                r20 = cute.Float32(2.0) * (x * z - w * y)
                r21 = cute.Float32(2.0) * (y * z + w * x)
                r22 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + y * y)

                s0 = sqrt_d_lam * sx
                s1 = sqrt_d_lam * sy
                s2 = sqrt_d_lam * sz
                d0x = (R00 * r00 + R01 * r10 + R02 * r20) * s0
                d0y = (R10 * r00 + R11 * r10 + R12 * r20) * s0
                d0z = (R20 * r00 + R21 * r10 + R22 * r20) * s0
                d1x = (R00 * r01 + R01 * r11 + R02 * r21) * s1
                d1y = (R10 * r01 + R11 * r11 + R12 * r21) * s1
                d1z = (R20 * r01 + R21 * r11 + R22 * r21) * s1
                d2x = (R00 * r02 + R01 * r12 + R02 * r22) * s2
                d2y = (R10 * r02 + R11 * r12 + R12 * r22) * s2
                d2z = (R20 * r02 + R21 * r12 + R22 * r22) * s2

                kb = bc * 9
                fx = Ks[kb]
                fy = Ks[kb + 4]
                cx = Ks[kb + 2]
                cy = Ks[kb + 5]
                wf = cute.Float32(width)
                hf = cute.Float32(height)
                x_lo = -margin_factor * wf
                x_hi = (cute.Float32(1.0) + margin_factor) * wf
                y_lo = -margin_factor * hf
                y_hi = (cute.Float32(1.0) + margin_factor) * hf

                pu = cute.make_rmem_tensor(7, cutlass.Float32)
                pv = cute.make_rmem_tensor(7, cutlass.Float32)
                n_valid_pts = cutlass.Int32(0)

                # Project 7 camera-space sigma points
                for s_idx in cutlass.range_constexpr(7):
                    px_c = mc0
                    py_c = mc1
                    pz_c = mc2
                    if cutlass.const_expr(s_idx == 1):
                        px_c = mc0 + d0x
                        py_c = mc1 + d0y
                        pz_c = mc2 + d0z
                    elif cutlass.const_expr(s_idx == 2):
                        px_c = mc0 + d1x
                        py_c = mc1 + d1y
                        pz_c = mc2 + d1z
                    elif cutlass.const_expr(s_idx == 3):
                        px_c = mc0 + d2x
                        py_c = mc1 + d2y
                        pz_c = mc2 + d2z
                    elif cutlass.const_expr(s_idx == 4):
                        px_c = mc0 - d0x
                        py_c = mc1 - d0y
                        pz_c = mc2 - d0z
                    elif cutlass.const_expr(s_idx == 5):
                        px_c = mc0 - d1x
                        py_c = mc1 - d1y
                        pz_c = mc2 - d1z
                    elif cutlass.const_expr(s_idx == 6):
                        px_c = mc0 - d2x
                        py_c = mc1 - d2y
                        pz_c = mc2 - d2z

                    if pz_c > cute.Float32(0.0):
                        inv_z = cute.Float32(1.0) / pz_c
                        u_s = px_c * inv_z * fx + cx
                        v_s = py_c * inv_z * fy + cy
                        pu[s_idx] = u_s
                        pv[s_idx] = v_s
                        if u_s >= x_lo and u_s < x_hi and v_s >= y_lo and v_s < y_hi:
                            n_valid_pts += 1
                    else:
                        pu[s_idx] = cute.Float32(0.0)
                        pv[s_idx] = cute.Float32(0.0)

                if cutlass.const_expr(require_all_valid):
                    valid = n_valid_pts == 7
                else:
                    valid = n_valid_pts > 0

                if valid:
                    mx2 = w0_m * pu[0] + wi * (pu[1] + pu[2] + pu[3] + pu[4] + pu[5] + pu[6])
                    my2 = w0_m * pv[0] + wi * (pv[1] + pv[2] + pv[3] + pv[4] + pv[5] + pv[6])
                    du0 = pu[0] - mx2
                    dv0 = pv[0] - my2
                    cov00 = w0_c * du0 * du0
                    cov01 = w0_c * du0 * dv0
                    cov11 = w0_c * dv0 * dv0
                    for s_idx in cutlass.range_constexpr(1, 7):
                        dus = pu[s_idx] - mx2
                        dvs = pv[s_idx] - my2
                        cov00 += wi * dus * dus
                        cov01 += wi * dus * dvs
                        cov11 += wi * dvs * dvs

                    det_orig = cov00 * cov11 - cov01 * cov01
                    c00 = cov00 + eps2d
                    c01 = cov01
                    c11 = cov11 + eps2d
                    det_blur = c00 * c11 - c01 * c01
                    if (
                        det_blur > cute.Float32(0.0)
                        and c00 > cute.Float32(0.0)
                        and c11 > cute.Float32(0.0)
                    ):
                        inv_det = cute.Float32(1.0) / det_blur
                        con0 = c11 * inv_det
                        con1 = -c01 * inv_det
                        con2 = c00 * inv_det
                        if cutlass.const_expr(calc_comp):
                            comp_val = cute.sqrt(
                                cute.max(
                                    cute.Float32(MIN_COMPENSATION * MIN_COMPENSATION),
                                    det_orig * inv_det,
                                )
                            )
                        extend = cute.Float32(GAUSSIAN_EXTEND)
                        if cutlass.const_expr(has_opacities):
                            eff_op = opacities[bn]
                            if cutlass.const_expr(calc_comp):
                                eff_op = eff_op * comp_val
                            if not (eff_op >= cute.Float32(ALPHA_THRESHOLD)):
                                valid = False
                            else:
                                extend = cute.min(
                                    cute.Float32(GAUSSIAN_EXTEND),
                                    cute.sqrt(
                                        cute.Float32(2.0 * _LN2)
                                        * cute.log2(eff_op * cute.Float32(1.0 / ALPHA_THRESHOLD))
                                    ),
                                )
                        if valid:
                            b_half = cute.Float32(0.5) * (c00 + c11)
                            disc = cute.max(cute.Float32(0.01), b_half * b_half - det_blur)
                            lam1 = b_half + cute.sqrt(disc)
                            r1 = extend * cute.sqrt(cute.max(cute.Float32(0.0), lam1))
                            rxf = cute.ceil(
                                cute.min(extend * cute.sqrt(cute.max(cute.Float32(0.0), c00)), r1)
                            )
                            ryf = cute.ceil(
                                cute.min(extend * cute.sqrt(cute.max(cute.Float32(0.0), c11)), r1)
                            )
                            if (
                                cute.max(rxf, ryf) > radius_clip
                                and (mx2 + rxf > cute.Float32(0.0))
                                and (mx2 - rxf < wf)
                                and (my2 + ryf > cute.Float32(0.0))
                                and (my2 - ryf < hf)
                            ):
                                rx = cutlass.Int32(rxf)
                                ry = cutlass.Int32(ryf)
                            else:
                                valid = False
                    else:
                        valid = False

        if valid:
            out_radii[idx * 2] = rx
            out_radii[idx * 2 + 1] = ry
            out_means2d[idx * 2] = mx2
            out_means2d[idx * 2 + 1] = my2
            out_depths[idx] = depth_out
            out_conics[idx * 3] = con0
            out_conics[idx * 3 + 1] = con1
            out_conics[idx * 3 + 2] = con2
            if cutlass.const_expr(calc_comp):
                out_comp[idx] = comp_val
        else:
            z0 = cute.Float32(0.0)
            out_radii[idx * 2] = cutlass.Int32(0)
            out_radii[idx * 2 + 1] = cutlass.Int32(0)
            out_means2d[idx * 2] = z0
            out_means2d[idx * 2 + 1] = z0
            out_depths[idx] = z0
            out_conics[idx * 3] = z0
            out_conics[idx * 3 + 1] = z0
            out_conics[idx * 3 + 2] = z0
            if cutlass.const_expr(calc_comp):
                out_comp[idx] = z0


@cute.jit
def launch_proj_ut_pinhole(
    stream: cuda.CUstream,
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    opacities: cute.Tensor,
    viewmats: cute.Tensor,
    Ks: cute.Tensor,
    out_radii: cute.Tensor,
    out_means2d: cute.Tensor,
    out_depths: cute.Tensor,
    out_conics: cute.Tensor,
    out_comp: cute.Tensor,
    *,
    n_total: int,
    n_cams: int,
    n_gauss: int,
    width: int,
    height: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    w0_m: float,
    w0_c: float,
    wi: float,
    sqrt_d_lam: float,
    margin_factor: float,
    require_all_valid: cutlass.Constexpr,
    has_opacities: cutlass.Constexpr,
    calc_comp: cutlass.Constexpr,
    global_z_order: cutlass.Constexpr,
):
    if n_total > 0:
        _proj_ut_pinhole_kernel(
            means,
            quats,
            scales,
            opacities,
            viewmats,
            Ks,
            out_radii,
            out_means2d,
            out_depths,
            out_conics,
            out_comp,
            n_total,
            n_cams,
            n_gauss,
            width,
            height,
            eps2d,
            near_plane,
            far_plane,
            radius_clip,
            w0_m,
            w0_c,
            wi,
            sqrt_d_lam,
            margin_factor,
            require_all_valid,
            has_opacities,
            calc_comp,
            global_z_order,
        ).launch(grid=[(n_total + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_proj_ut_pinhole_call(
    n_total: int,
    n_cams: int,
    n_gauss: int,
    width: int,
    height: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    w0_m: float,
    w0_c: float,
    wi: float,
    sqrt_d_lam: float,
    margin_factor: float,
    require_all_valid: bool,
    has_opacities: bool,
    calc_comp: bool,
    global_z_order: bool,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_proj_ut_pinhole,
        compile_key=launch_proj_ut_pinhole,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((n_total * 2,), jnp.int32),
            jax.ShapeDtypeStruct((n_total * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_total,), jnp.float32),
            jax.ShapeDtypeStruct((n_total * 3,), jnp.float32),
            jax.ShapeDtypeStruct((n_total if calc_comp else 1,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_total=n_total,
        n_cams=n_cams,
        n_gauss=n_gauss,
        width=width,
        height=height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        w0_m=w0_m,
        w0_c=w0_c,
        wi=wi,
        sqrt_d_lam=sqrt_d_lam,
        margin_factor=margin_factor,
        require_all_valid=require_all_valid,
        has_opacities=has_opacities,
        calc_comp=calc_comp,
        global_z_order=global_z_order,
    )


def fully_fused_projection_ut_pinhole_cute(
    means: Array,
    quats: Array,
    scales: Array,
    opacities: Array | None,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    *,
    eps2d: float = 0.3,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    calc_compensations: bool = False,
    ut_alpha: float = 0.1,
    ut_beta: float = 2.0,
    ut_kappa: float = 0.0,
    margin_factor: float = 0.1,
    require_all_valid: bool = True,
    global_z_order: bool = True,
) -> tuple[Array, Array, Array, Array, Array | None]:
    """Non-differentiable CuTe GPU pinhole Unscented Transform projection."""
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    out_prefix = (*batch_shape, C, N)
    n_total = B * C * N
    if n_total == 0:
        return (
            jnp.zeros((*out_prefix, 2), dtype=jnp.int32),
            jnp.zeros((*out_prefix, 2), dtype=jnp.float32),
            jnp.zeros(out_prefix, dtype=jnp.float32),
            jnp.zeros((*out_prefix, 3), dtype=jnp.float32),
            jnp.zeros(out_prefix, dtype=jnp.float32) if calc_compensations else None,
        )

    D = 3.0
    lam = ut_alpha * ut_alpha * (D + ut_kappa) - D
    denom = D + lam
    w0_m = lam / denom
    w0_c = lam / denom + (1.0 - ut_alpha * ut_alpha + ut_beta)
    wi = 1.0 / (2.0 * denom)
    sqrt_d_lam = math.sqrt(denom)

    has_op = opacities is not None
    op_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_op
        else jax.lax.stop_gradient(
            jnp.broadcast_to(opacities, (*batch_shape, N)).astype(jnp.float32).reshape(-1)
        )
    )
    ks_bcast = jnp.broadcast_to(Ks, (*batch_shape, C, 3, 3))
    call = _get_proj_ut_pinhole_call(
        n_total,
        C,
        N,
        int(width),
        int(height),
        float(eps2d),
        float(near_plane),
        float(far_plane),
        float(radius_clip),
        float(w0_m),
        float(w0_c),
        float(wi),
        float(sqrt_d_lam),
        float(margin_factor),
        bool(require_all_valid),
        has_op,
        bool(calc_compensations),
        bool(global_z_order),
    )
    radii, m2d, depths, conics, comp = call(
        jax.lax.stop_gradient(means.astype(jnp.float32).reshape(-1)),
        jax.lax.stop_gradient(quats.astype(jnp.float32).reshape(-1)),
        jax.lax.stop_gradient(scales.astype(jnp.float32).reshape(-1)),
        op_arg,
        jax.lax.stop_gradient(viewmats.astype(jnp.float32).reshape(-1)),
        jax.lax.stop_gradient(ks_bcast.astype(jnp.float32).reshape(-1)),
    )
    return (
        radii.reshape(*out_prefix, 2),
        m2d.reshape(*out_prefix, 2),
        depths.reshape(*out_prefix),
        conics.reshape(*out_prefix, 3),
        comp.reshape(*out_prefix) if calc_compensations else None,
    )
