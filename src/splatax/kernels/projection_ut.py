# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL GPU fused pinhole Unscented Transform (3DGUT) projection kernel."""

from __future__ import annotations

import functools
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.math as cmath
import jax
import jax.numpy as jnp
from jax import Array

from .._cameras import (
    BivariateWindshieldModelParameters,
    CameraModel,
    ExternalDistortionModelParameters,
    ExternalDistortionReferencePolynomial,
    FThetaCameraDistortionParameters,
    FThetaPolynomialType,
    OpenCVFisheyeCameraModel,
    RollingShutterType,
    interpolate_pose7,
    ref_compute_order,
    viewmat_to_pose7,
)
from .._constants import (
    ALPHA_THRESHOLD,
    ANGLE_TO_PIXEL_SCALING_FACTOR,
    GAUSSIAN_EXTEND,
    MIN_COMPENSATION,
)
from .._lidar import RowOffsetStructuredSpinningLidarModelParametersExt, SpinningDirection
from ._common import install_cutlass_jax_rules

# Install the JAX rules for cutlass_call before this module binds a kernel. Under
# jax.shard_map, its outputs are otherwise typed as identical on every device. The other
# kernel modules install them by importing helpers from _common; this one imports none.
install_cutlass_jax_rules()


_LN2 = 0.6931471805599453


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
                        if u_s >= x_lo and u_s < x_hi and v_s >= y_lo and v_s < y_hi:
                            pu[s_idx] = u_s
                            pv[s_idx] = v_s
                            n_valid_pts += 1
                        else:
                            pu[s_idx] = cute.Float32(0.0)
                            pv[s_idx] = cute.Float32(0.0)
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


# ---------------------------------------------------------------------------
# General CuTe DSL UT projection kernel (all camera models, distortions, RS, LiDAR)
# ---------------------------------------------------------------------------

_TWO_PI = 6.283185307179586
_CAM_PINHOLE = 0
_CAM_OPENCV_PINHOLE = 1
_CAM_ORTHO = 2
_CAM_FISHEYE = 3
_CAM_FTHETA = 4
_CAM_LIDAR = 5


@cute.jit
def _pos_mod_2pi(x):
    two_pi = cute.Float32(_TWO_PI)
    return x - two_pi * cmath.floor(x / two_pi)


@cute.jit
def _quat_rotate_cute(qw, qx, qy, qz, vx, vy, vz):
    # q is unit wxyz; v + 2 * (w * (q_xyz x v) + q_xyz x (q_xyz x v))
    ux = qy * vz - qz * vy
    uy = qz * vx - qx * vz
    uz = qx * vy - qy * vx
    uux = qy * uz - qz * uy
    uuy = qz * ux - qx * uz
    uuz = qx * uy - qy * ux
    two = cute.Float32(2.0)
    return (
        vx + two * (qw * ux + uux),
        vy + two * (qw * uy + uuy),
        vz + two * (qw * uz + uuz),
    )


@cute.jit
def _quat_slerp_cute(w0, x0, y0, z0, w1, x1, y1, z1, tau):
    dot = w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1
    q1w = -w1 if dot < cute.Float32(0.0) else w1
    q1x = -x1 if dot < cute.Float32(0.0) else x1
    q1y = -y1 if dot < cute.Float32(0.0) else y1
    q1z = -z1 if dot < cute.Float32(0.0) else z1
    cos_t = cute.min(cmath.absf(dot), cute.Float32(1.0))
    one = cute.Float32(1.0)
    omt = one - tau
    ow = omt * w0 + tau * q1w
    ox = omt * x0 + tau * q1x
    oy = omt * y0 + tau * q1y
    oz = omt * z0 + tau * q1z
    if cos_t <= cute.Float32(1.0 - 1e-6):
        theta = cmath.acos(cute.min(cos_t, cute.Float32(1.0 - 1e-7)))
        sin_t = cmath.sin(theta)
        inv_s = one / sin_t if sin_t > cute.Float32(1e-7) else one
        a = cmath.sin(omt * theta) * inv_s
        b = cmath.sin(tau * theta) * inv_s
        ow = a * w0 + b * q1w
        ox = a * x0 + b * q1x
        oy = a * y0 + b * q1y
        oz = a * z0 + b * q1z
    inv_n = cute.rsqrt(cute.max(ow * ow + ox * ox + oy * oy + oz * oz, cute.Float32(1e-12)))
    return ow * inv_n, ox * inv_n, oy * inv_n, oz * inv_n


@cute.jit
def _eval_bivariate_poly_cute(
    coeffs: cute.Tensor, offset: cutlass.Constexpr, order: cutlass.Constexpr, x, y
):
    acc = cute.Float32(0.0)
    for step in cutlass.range_constexpr(order + 1):
        k: cutlass.Constexpr = order - step
        # start = sum_{m=0}^{k-1} (order - m + 1)
        start: cutlass.Constexpr = k * (order + 1) - (k * (k - 1)) // 2
        length: cutlass.Constexpr = order - k + 1
        inner = coeffs[offset + start + length - 1]
        for j_step in cutlass.range_constexpr(length - 1):
            j: cutlass.Constexpr = length - 2 - j_step
            inner = inner * x + coeffs[offset + start + j]
        acc = acc * y + inner
    return acc


@cute.jit
def _distort_ext_ray_cute(
    x,
    y,
    z,
    ext_coeffs: cute.Tensor,
    h_order: cutlass.Constexpr,
    v_order: cutlass.Constexpr,
):
    n2 = x * x + y * y + z * z
    norm = cute.sqrt(n2)
    ox = x
    oy = y
    oz = z
    if norm >= cute.Float32(1e-6):
        inv_n = cute.Float32(1.0) / norm
        ux = x * inv_n
        uy = y * inv_n
        uz = z * inv_n
        phi = cmath.asin(cute.max(cute.Float32(-1.0), cute.min(cute.Float32(1.0), ux)))
        theta = cmath.asin(cute.max(cute.Float32(-1.0), cute.min(cute.Float32(1.0), uy)))
        adj_phi = _eval_bivariate_poly_cute(ext_coeffs, 0, h_order, phi, theta)
        adj_theta = _eval_bivariate_poly_cute(ext_coeffs, 21, v_order, phi, theta)
        xp = cmath.sin(adj_phi)
        yp = cmath.sin(adj_theta)
        zp_mag = cute.sqrt(
            cute.max(
                cute.Float32(0.0),
                cute.Float32(1.0) - cute.min(xp * xp + yp * yp, cute.Float32(1.0)),
            )
        )
        ox = xp
        oy = yp
        oz = -zp_mag if uz < cute.Float32(0.0) else zp_mag
    return ox, oy, oz


@cute.jit
def _project_cam_pt_cute(
    px_c,
    py_c,
    pz_c,
    cam_params: cute.Tensor,
    cam_base,
    extra_params: cute.Tensor,
    ext_coeffs: cute.Tensor,
    x_lo,
    x_hi,
    y_lo,
    y_hi,
    margin_factor,
    cam_mode: cutlass.Constexpr,
    has_ext_dist: cutlass.Constexpr,
    ext_h_order: cutlass.Constexpr,
    ext_v_order: cutlass.Constexpr,
    ftheta_ref_poly: cutlass.Constexpr,
    lidar_h_ccw: cutlass.Constexpr,
    lidar_v_ccw: cutlass.Constexpr,
):
    zero = cute.Float32(0.0)
    one = cute.Float32(1.0)
    eps_f = cute.Float32(1.1920929e-7)
    u_out = zero
    v_out = zero
    ok = False

    if cutlass.const_expr(cam_mode == _CAM_PINHOLE):
        dx = px_c
        dy = py_c
        dz = pz_c
        if cutlass.const_expr(has_ext_dist):
            dx, dy, dz = _distort_ext_ray_cute(dx, dy, dz, ext_coeffs, ext_h_order, ext_v_order)
        if dz > zero:
            inv_z = one / dz
            fx = cam_params[cam_base]
            fy = cam_params[cam_base + 1]
            cx = cam_params[cam_base + 2]
            cy = cam_params[cam_base + 3]
            u = dx * inv_z * fx + cx
            v = dy * inv_z * fy + cy
            if u >= x_lo and u < x_hi and v >= y_lo and v < y_hi:
                u_out = u
                v_out = v
                ok = True

    elif cutlass.const_expr(cam_mode == _CAM_OPENCV_PINHOLE):
        dx = px_c
        dy = py_c
        dz = pz_c
        if cutlass.const_expr(has_ext_dist):
            dx, dy, dz = _distort_ext_ray_cute(dx, dy, dz, ext_coeffs, ext_h_order, ext_v_order)
        if dz > zero:
            inv_z = one / dz
            u0 = dx * inv_z
            v0 = dy * inv_z
            r2 = u0 * u0 + v0 * v0
            k1 = cam_params[cam_base + 4]
            k2 = cam_params[cam_base + 5]
            k3 = cam_params[cam_base + 6]
            k4 = cam_params[cam_base + 7]
            k5 = cam_params[cam_base + 8]
            k6 = cam_params[cam_base + 9]
            p1 = cam_params[cam_base + 10]
            p2 = cam_params[cam_base + 11]
            s1 = cam_params[cam_base + 12]
            s2 = cam_params[cam_base + 13]
            s3 = cam_params[cam_base + 14]
            s4 = cam_params[cam_base + 15]
            num = one + r2 * (k1 + r2 * (k2 + r2 * k3))
            den = one + r2 * (k4 + r2 * (k5 + r2 * k6))
            safe_den = den if cmath.absf(den) > cute.Float32(1e-12) else one
            icd = num / safe_den
            if icd > cute.Float32(0.8):
                two = cute.Float32(2.0)
                ddx = two * p1 * u0 * v0 + p2 * (r2 + two * u0 * u0) + r2 * (s1 + r2 * s2)
                ddy = p1 * (r2 + two * v0 * v0) + two * p2 * u0 * v0 + r2 * (s3 + r2 * s4)
                ud = icd * u0 + ddx
                vd = icd * v0 + ddy
                fx = cam_params[cam_base]
                fy = cam_params[cam_base + 1]
                cx = cam_params[cam_base + 2]
                cy = cam_params[cam_base + 3]
                u = ud * fx + cx
                v = vd * fy + cy
                if u >= x_lo and u < x_hi and v >= y_lo and v < y_hi:
                    u_out = u
                    v_out = v
                    ok = True

    elif cutlass.const_expr(cam_mode == _CAM_ORTHO):
        if pz_c > zero:
            ox = px_c
            oy = py_c
            ext_ok = True
            if cutlass.const_expr(has_ext_dist):
                dx, dy, dz = _distort_ext_ray_cute(
                    ox, oy, one, ext_coeffs, ext_h_order, ext_v_order
                )
                if dz > zero:
                    inv_dz = one / dz
                    ox = dx * inv_dz
                    oy = dy * inv_dz
                    ext_ok = cmath.isfinite(ox) and cmath.isfinite(oy)
                else:
                    ext_ok = False
            if ext_ok:
                fx = cam_params[cam_base]
                fy = cam_params[cam_base + 1]
                cx = cam_params[cam_base + 2]
                cy = cam_params[cam_base + 3]
                u = ox * fx + cx
                v = oy * fy + cy
                if u >= x_lo and u < x_hi and v >= y_lo and v < y_hi:
                    u_out = u
                    v_out = v
                    ok = True

    elif cutlass.const_expr(cam_mode == _CAM_FISHEYE):
        dx = px_c
        dy = py_c
        dz = pz_c
        if cutlass.const_expr(has_ext_dist):
            dx, dy, dz = _distort_ext_ray_cute(dx, dy, dz, ext_coeffs, ext_h_order, ext_v_order)
        if dz > zero:
            r_xy = cute.max(cute.sqrt(dx * dx + dy * dy), eps_f)
            theta_full = cmath.atan2(r_xy, dz)
            max_ang = cam_params[cam_base + 8]
            if theta_full < max_ang:
                t2 = theta_full * theta_full
                k1 = cam_params[cam_base + 4]
                k2 = cam_params[cam_base + 5]
                k3 = cam_params[cam_base + 6]
                k4 = cam_params[cam_base + 7]
                poly_val = theta_full * (one + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
                delta = poly_val / r_xy
                if delta > zero:
                    fx = cam_params[cam_base]
                    fy = cam_params[cam_base + 1]
                    cx = cam_params[cam_base + 2]
                    cy = cam_params[cam_base + 3]
                    u = delta * dx * fx + cx
                    v = delta * dy * fy + cy
                    if u >= x_lo and u < x_hi and v >= y_lo and v < y_hi:
                        u_out = u
                        v_out = v
                        ok = True

    elif cutlass.const_expr(cam_mode == _CAM_FTHETA):
        dx = px_c
        dy = py_c
        dz = pz_c
        if cutlass.const_expr(has_ext_dist):
            dx, dy, dz = _distort_ext_ray_cute(dx, dy, dz, ext_coeffs, ext_h_order, ext_v_order)
        r_xy = cute.max(cute.sqrt(dx * dx + dy * dy), eps_f)
        theta_full = cmath.atan2(r_xy, dz)
        max_ang = extra_params[12]
        if theta_full < max_ang:
            a0 = extra_params[6]
            a1 = extra_params[7]
            a2 = extra_params[8]
            a3 = extra_params[9]
            a4 = extra_params[10]
            a5 = extra_params[11]
            delta = a0 + theta_full * (
                a1 + theta_full * (a2 + theta_full * (a3 + theta_full * (a4 + theta_full * a5)))
            )
            if cutlass.const_expr(ftheta_ref_poly == 0):
                # PIXELDIST_TO_ANGLE: 3-iter Newton inversion starting from a2p(theta)
                p0 = extra_params[0]
                p1 = extra_params[1]
                p2 = extra_params[2]
                p3 = extra_params[3]
                p4 = extra_params[4]
                p5 = extra_params[5]
                conv = False
                for _n_it in cutlass.range_constexpr(3):
                    if not conv:
                        fv = (
                            p0
                            + delta * (p1 + delta * (p2 + delta * (p3 + delta * (p4 + delta * p5))))
                            - theta_full
                        )
                        dfv = p1 + delta * (
                            cute.Float32(2.0) * p2
                            + delta
                            * (
                                cute.Float32(3.0) * p3
                                + delta * (cute.Float32(4.0) * p4 + delta * cute.Float32(5.0) * p5)
                            )
                        )
                        if cmath.absf(dfv) > cute.Float32(1e-12):
                            step_d = fv / dfv
                            delta = delta - step_d
                            if cmath.absf(step_d) < cute.Float32(1e-6):
                                conv = True
                        else:
                            conv = True
            inv_r = one / r_xy
            ox = delta * dx * inv_r
            oy = delta * dy * inv_r
            lin_c = extra_params[13]
            lin_d = extra_params[14]
            lin_e = extra_params[15]
            cx = cam_params[cam_base + 2]
            cy = cam_params[cam_base + 3]
            u = lin_c * ox + lin_d * oy + cx
            v = lin_e * ox + oy + cy
            if u >= x_lo and u < x_hi and v >= y_lo and v < y_hi:
                u_out = u
                v_out = v
                ok = True

    elif cutlass.const_expr(cam_mode == _CAM_LIDAR):
        n2 = px_c * px_c + py_c * py_c + pz_c * pz_c
        r_norm = cute.sqrt(n2)
        if r_norm > cute.Float32(1e-8):
            inv_r = one / r_norm
            ux = px_c * inv_r
            uy = py_c * inv_r
            uz = pz_c * inv_r
            az = cmath.atan2(uy, ux)
            el = cmath.asin(cute.max(cute.Float32(-1.0), cute.min(one, uz)))
            h_start = extra_params[0]
            h_span = extra_params[1]
            v_start = extra_params[2]
            v_span = extra_params[3]
            rel_az = _pos_mod_2pi(az - h_start if cutlass.const_expr(lidar_h_ccw) else h_start - az)
            rel_el = _pos_mod_2pi(el - v_start if cutlass.const_expr(lidar_v_ccw) else v_start - el)
            m_az = h_span * margin_factor
            m_el = v_span * margin_factor
            two_pi = cute.Float32(_TWO_PI)
            az_ok = (rel_az <= h_span + m_az) or (rel_az >= two_pi - m_az)
            el_ok = (rel_el <= v_span + m_el) or (rel_el >= two_pi - m_el)
            if az_ok and el_ok:
                s = cute.Float32(ANGLE_TO_PIXEL_SCALING_FACTOR)
                u_out = az * s
                v_out = el * s
                ok = True

    return u_out, v_out, ok


@cute.jit
def _relative_time_cute(
    u,
    v,
    width: int,
    height: int,
    extra_params: cute.Tensor,
    lidar_a2c: cute.Tensor,
    cam_mode: cutlass.Constexpr,
    rs_mode: cutlass.Constexpr,
    lidar_h_ccw: cutlass.Constexpr,
    lidar_v_ccw: cutlass.Constexpr,
    lidar_h_map: cutlass.Constexpr,
    lidar_w_map: cutlass.Constexpr,
):
    zero = cute.Float32(0.0)
    one = cute.Float32(1.0)
    tau = zero
    if cutlass.const_expr(rs_mode == 4):
        tau = zero
    elif cutlass.const_expr(cam_mode == _CAM_LIDAR):
        n_cols = extra_params[4]
        if n_cols > one:
            inv_s = cute.Float32(1.0 / ANGLE_TO_PIXEL_SCALING_FACTOR)
            az = u * inv_s
            el = v * inv_s
            h_start = extra_params[0]
            h_span = extra_params[1]
            v_start = extra_params[2]
            v_span = extra_params[3]
            rel_az = _pos_mod_2pi(az - h_start if cutlass.const_expr(lidar_h_ccw) else h_start - az)
            rel_el = _pos_mod_2pi(el - v_start if cutlass.const_expr(lidar_v_ccw) else v_start - el)
            d_el = cute.max(v_span / cute.Float32(lidar_h_map), cute.Float32(1e-8))
            d_az = cute.max(h_span / cute.Float32(lidar_w_map), cute.Float32(1e-8))
            i_el = cutlass.Int32(cmath.floor(rel_el / d_el + cute.Float32(0.5)))
            i_az = cutlass.Int32(cmath.floor(rel_az / d_az + cute.Float32(0.5)))
            i_el = cute.max(cutlass.Int32(0), cute.min(cutlass.Int32(lidar_h_map - 1), i_el))
            i_az = cute.max(cutlass.Int32(0), cute.min(cutlass.Int32(lidar_w_map - 1), i_az))
            col_val = cute.Float32(lidar_a2c[i_el * lidar_w_map + i_az])
            tau = cute.max(zero, cute.min(one, col_val / (n_cols - one)))
    else:
        tau = cute.Float32(0.5)
        if cutlass.const_expr(rs_mode == 0):
            if height > 1:
                tau = cmath.floor(v) / cute.Float32(height - 1)
        elif cutlass.const_expr(rs_mode == 1):
            if width > 1:
                tau = cmath.floor(u) / cute.Float32(width - 1)
        elif cutlass.const_expr(rs_mode == 2):
            if height > 1:
                tau = (cute.Float32(height) - cmath.ceil(v)) / cute.Float32(height - 1)
        elif cutlass.const_expr(rs_mode == 3):
            if width > 1:
                tau = (cute.Float32(width) - cmath.ceil(u)) / cute.Float32(width - 1)
        tau = cute.max(zero, cute.min(one, tau))
    return tau


@cute.kernel
def _proj_ut_general_kernel(
    means: cute.Tensor,  # [B * N * 3]
    quats: cute.Tensor,  # [B * N * 4]
    scales: cute.Tensor,  # [B * N * 3]
    opacities: cute.Tensor,  # [B * N] or [1]
    pose0: cute.Tensor,  # [B * C * 7]
    pose1: cute.Tensor,  # [B * C * 7] or [1]
    pose_mid: cute.Tensor,  # [B * C * 7]
    cam_params: cute.Tensor,  # [B * C * 16]
    extra_params: cute.Tensor,  # [16]
    ext_coeffs: cute.Tensor,  # [42] or [1]
    lidar_a2c: cute.Tensor,  # [H_map * W_map] i32 or [1]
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
    cam_mode: cutlass.Constexpr,
    rs_mode: cutlass.Constexpr,
    has_rs: cutlass.Constexpr,
    has_ext_dist: cutlass.Constexpr,
    ext_h_order: cutlass.Constexpr,
    ext_v_order: cutlass.Constexpr,
    ftheta_ref_poly: cutlass.Constexpr,
    lidar_h_ccw: cutlass.Constexpr,
    lidar_v_ccw: cutlass.Constexpr,
    lidar_h_map: cutlass.Constexpr,
    lidar_w_map: cutlass.Constexpr,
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

        eps_f = cute.Float32(1.1920929e-7)
        rx = cutlass.Int32(0)
        ry = cutlass.Int32(0)
        mx2 = cute.Float32(0.0)
        my2 = cute.Float32(0.0)
        depth_out = cute.Float32(0.0)
        con0 = cute.Float32(0.0)
        con1 = cute.Float32(0.0)
        con2 = cute.Float32(0.0)
        comp_val = cute.Float32(0.0)

        mx = means[bn * 3]
        my = means[bn * 3 + 1]
        mz = means[bn * 3 + 2]

        # Center camera-space coordinates via pose_mid for early depth culling
        pb = bc * 7
        mt0 = pose_mid[pb]
        mt1 = pose_mid[pb + 1]
        mt2 = pose_mid[pb + 2]
        mqw = pose_mid[pb + 3]
        mqx = pose_mid[pb + 4]
        mqy = pose_mid[pb + 5]
        mqz = pose_mid[pb + 6]
        mc0, mc1, mc2 = _quat_rotate_cute(mqw, mqx, mqy, mqz, mx, my, mz)
        mc0 = mc0 + mt0
        mc1 = mc1 + mt1
        mc2 = mc2 + mt2

        radial_dist = cute.sqrt(mc0 * mc0 + mc1 * mc1 + mc2 * mc2)
        use_radial_cull: cutlass.Constexpr = (not global_z_order) and (
            cam_mode == _CAM_LIDAR or cam_mode == _CAM_FTHETA
        )
        cull_depth = radial_dist if cutlass.const_expr(use_radial_cull) else mc2
        depth_out = mc2 if cutlass.const_expr(global_z_order) else radial_dist

        valid = cull_depth >= near_plane and cull_depth <= far_plane
        if valid:
            qw = quats[bn * 4]
            qx = quats[bn * 4 + 1]
            qy = quats[bn * 4 + 2]
            qz = quats[bn * 4 + 3]
            q2 = qw * qw + qx * qx + qy * qy + qz * qz
            sx = scales[bn * 3]
            sy = scales[bn * 3 + 1]
            sz = scales[bn * 3 + 2]
            valid = q2 > eps_f and sx > eps_f and sy > eps_f and sz > eps_f
            if valid:
                q_inv = cute.rsqrt(q2)
                w = qw * q_inv
                x = qx * q_inv
                y = qy * q_inv
                z = qz * q_inv
                s0 = sqrt_d_lam * sx
                s1 = sqrt_d_lam * sy
                s2 = sqrt_d_lam * sz

                cam_base = bc * 16
                wf = cute.Float32(width)
                hf = cute.Float32(height)
                x_lo = -margin_factor * wf
                x_hi = (cute.Float32(1.0) + margin_factor) * wf
                y_lo = -margin_factor * hf
                y_hi = (cute.Float32(1.0) + margin_factor) * hf

                pu = cute.make_rmem_tensor(7, cutlass.Float32)
                pv = cute.make_rmem_tensor(7, cutlass.Float32)
                n_valid_pts = cutlass.Int32(0)

                if cutlass.const_expr(not has_rs):
                    # Compose q_cam = mq * q in 16 FLOPs (avoids 3-7 quaternion rotations
                    # and keeps only 1 delta column live per +/- conjugate pair)
                    qcw = mqw * w - mqx * x - mqy * y - mqz * z
                    qcx = mqw * x + mqx * w + mqy * z - mqz * y
                    qcy = mqw * y - mqx * z + mqy * w + mqz * x
                    qcz = mqw * z + mqx * y - mqy * x + mqz * w

                    dx_c = cute.Float32(0.0)
                    dy_c = cute.Float32(0.0)
                    dz_c = cute.Float32(0.0)
                    for step_i in cutlass.range_constexpr(7):
                        if cutlass.const_expr(step_i == 0):
                            c0x = mc0
                            c0y = mc1
                            c0z = mc2
                            slot: cutlass.Constexpr = 0
                        elif cutlass.const_expr(step_i == 1):
                            dx_c = (
                                cute.Float32(1.0) - cute.Float32(2.0) * (qcy * qcy + qcz * qcz)
                            ) * s0
                            dy_c = cute.Float32(2.0) * (qcx * qcy + qcw * qcz) * s0
                            dz_c = cute.Float32(2.0) * (qcx * qcz - qcw * qcy) * s0
                            c0x = mc0 + dx_c
                            c0y = mc1 + dy_c
                            c0z = mc2 + dz_c
                            slot = 1
                        elif cutlass.const_expr(step_i == 2):
                            c0x = mc0 - dx_c
                            c0y = mc1 - dy_c
                            c0z = mc2 - dz_c
                            slot = 4
                        elif cutlass.const_expr(step_i == 3):
                            dx_c = cute.Float32(2.0) * (qcx * qcy - qcw * qcz) * s1
                            dy_c = (
                                cute.Float32(1.0) - cute.Float32(2.0) * (qcx * qcx + qcz * qcz)
                            ) * s1
                            dz_c = cute.Float32(2.0) * (qcy * qcz + qcw * qcx) * s1
                            c0x = mc0 + dx_c
                            c0y = mc1 + dy_c
                            c0z = mc2 + dz_c
                            slot = 2
                        elif cutlass.const_expr(step_i == 4):
                            c0x = mc0 - dx_c
                            c0y = mc1 - dy_c
                            c0z = mc2 - dz_c
                            slot = 5
                        elif cutlass.const_expr(step_i == 5):
                            dx_c = cute.Float32(2.0) * (qcx * qcz + qcw * qcy) * s2
                            dy_c = cute.Float32(2.0) * (qcy * qcz - qcw * qcx) * s2
                            dz_c = (
                                cute.Float32(1.0) - cute.Float32(2.0) * (qcx * qcx + qcy * qcy)
                            ) * s2
                            c0x = mc0 + dx_c
                            c0y = mc1 + dy_c
                            c0z = mc2 + dz_c
                            slot = 3
                        else:
                            c0x = mc0 - dx_c
                            c0y = mc1 - dy_c
                            c0z = mc2 - dz_c
                            slot = 6

                        u_s, v_s, ok_s = _project_cam_pt_cute(
                            c0x,
                            c0y,
                            c0z,
                            cam_params,
                            cam_base,
                            extra_params,
                            ext_coeffs,
                            x_lo,
                            x_hi,
                            y_lo,
                            y_hi,
                            margin_factor,
                            cam_mode,
                            has_ext_dist,
                            ext_h_order,
                            ext_v_order,
                            ftheta_ref_poly,
                            lidar_h_ccw,
                            lidar_v_ccw,
                        )
                        if ok_s:
                            pu[slot] = u_s
                            pv[slot] = v_s
                            n_valid_pts += 1
                        else:
                            pu[slot] = cute.Float32(0.0)
                            pv[slot] = cute.Float32(0.0)
                else:
                    r00 = cute.Float32(1.0) - cute.Float32(2.0) * (y * y + z * z)
                    r01 = cute.Float32(2.0) * (x * y - w * z)
                    r02 = cute.Float32(2.0) * (x * z + w * y)
                    r10 = cute.Float32(2.0) * (x * y + w * z)
                    r11 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + z * z)
                    r12 = cute.Float32(2.0) * (y * z - w * x)
                    r20 = cute.Float32(2.0) * (x * z - w * y)
                    r21 = cute.Float32(2.0) * (y * z + w * x)
                    r22 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + y * y)

                    d0x = r00 * s0
                    d0y = r10 * s0
                    d0z = r20 * s0
                    d1x = r01 * s1
                    d1y = r11 * s1
                    d1z = r21 * s1
                    d2x = r02 * s2
                    d2y = r12 * s2
                    d2z = r22 * s2

                    p0t0 = pose0[pb]
                    p0t1 = pose0[pb + 1]
                    p0t2 = pose0[pb + 2]
                    p0qw = pose0[pb + 3]
                    p0qx = pose0[pb + 4]
                    p0qy = pose0[pb + 5]
                    p0qz = pose0[pb + 6]
                    p1t0 = pose1[pb]
                    p1t1 = pose1[pb + 1]
                    p1t2 = pose1[pb + 2]
                    p1qw = pose1[pb + 3]
                    p1qx = pose1[pb + 4]
                    p1qy = pose1[pb + 5]
                    p1qz = pose1[pb + 6]

                    c0_mx, c0_my, c0_mz = _quat_rotate_cute(p0qw, p0qx, p0qy, p0qz, mx, my, mz)
                    c0_mx = c0_mx + p0t0
                    c0_my = c0_my + p0t1
                    c0_mz = c0_mz + p0t2
                    c0_d0x, c0_d0y, c0_d0z = _quat_rotate_cute(
                        p0qw, p0qx, p0qy, p0qz, d0x, d0y, d0z
                    )
                    c0_d1x, c0_d1y, c0_d1z = _quat_rotate_cute(
                        p0qw, p0qx, p0qy, p0qz, d1x, d1y, d1z
                    )
                    c0_d2x, c0_d2y, c0_d2z = _quat_rotate_cute(
                        p0qw, p0qx, p0qy, p0qz, d2x, d2y, d2z
                    )
                    c1_mx, c1_my, c1_mz = _quat_rotate_cute(p1qw, p1qx, p1qy, p1qz, mx, my, mz)
                    c1_mx = c1_mx + p1t0
                    c1_my = c1_my + p1t1
                    c1_mz = c1_mz + p1t2
                    c1_d0x, c1_d0y, c1_d0z = _quat_rotate_cute(
                        p1qw, p1qx, p1qy, p1qz, d0x, d0y, d0z
                    )
                    c1_d1x, c1_d1y, c1_d1z = _quat_rotate_cute(
                        p1qw, p1qx, p1qy, p1qz, d1x, d1y, d1z
                    )
                    c1_d2x, c1_d2y, c1_d2z = _quat_rotate_cute(
                        p1qw, p1qx, p1qy, p1qz, d2x, d2y, d2z
                    )

                    for s_idx in cutlass.range_constexpr(7):
                        wx = mx
                        wy = my
                        wz = mz
                        c0x = c0_mx
                        c0y = c0_my
                        c0z = c0_mz
                        c1x = c1_mx
                        c1y = c1_my
                        c1z = c1_mz
                        if cutlass.const_expr(s_idx == 1):
                            wx = mx + d0x
                            wy = my + d0y
                            wz = mz + d0z
                            c0x = c0_mx + c0_d0x
                            c0y = c0_my + c0_d0y
                            c0z = c0_mz + c0_d0z
                            c1x = c1_mx + c1_d0x
                            c1y = c1_my + c1_d0y
                            c1z = c1_mz + c1_d0z
                        elif cutlass.const_expr(s_idx == 2):
                            wx = mx + d1x
                            wy = my + d1y
                            wz = mz + d1z
                            c0x = c0_mx + c0_d1x
                            c0y = c0_my + c0_d1y
                            c0z = c0_mz + c0_d1z
                            c1x = c1_mx + c1_d1x
                            c1y = c1_my + c1_d1y
                            c1z = c1_mz + c1_d1z
                        elif cutlass.const_expr(s_idx == 3):
                            wx = mx + d2x
                            wy = my + d2y
                            wz = mz + d2z
                            c0x = c0_mx + c0_d2x
                            c0y = c0_my + c0_d2y
                            c0z = c0_mz + c0_d2z
                            c1x = c1_mx + c1_d2x
                            c1y = c1_my + c1_d2y
                            c1z = c1_mz + c1_d2z
                        elif cutlass.const_expr(s_idx == 4):
                            wx = mx - d0x
                            wy = my - d0y
                            wz = mz - d0z
                            c0x = c0_mx - c0_d0x
                            c0y = c0_my - c0_d0y
                            c0z = c0_mz - c0_d0z
                            c1x = c1_mx - c1_d0x
                            c1y = c1_my - c1_d0y
                            c1z = c1_mz - c1_d0z
                        elif cutlass.const_expr(s_idx == 5):
                            wx = mx - d1x
                            wy = my - d1y
                            wz = mz - d1z
                            c0x = c0_mx - c0_d1x
                            c0y = c0_my - c0_d1y
                            c0z = c0_mz - c0_d1z
                            c1x = c1_mx - c1_d1x
                            c1y = c1_my - c1_d1y
                            c1z = c1_mz - c1_d1z
                        elif cutlass.const_expr(s_idx == 6):
                            wx = mx - d2x
                            wy = my - d2y
                            wz = mz - d2z
                            c0x = c0_mx - c0_d2x
                            c0y = c0_my - c0_d2y
                            c0z = c0_mz - c0_d2z
                            c1x = c1_mx - c1_d2x
                            c1y = c1_my - c1_d2y
                            c1z = c1_mz - c1_d2z

                        u0, v0, ok0 = _project_cam_pt_cute(
                            c0x,
                            c0y,
                            c0z,
                            cam_params,
                            cam_base,
                            extra_params,
                            ext_coeffs,
                            x_lo,
                            x_hi,
                            y_lo,
                            y_hi,
                            margin_factor,
                            cam_mode,
                            has_ext_dist,
                            ext_h_order,
                            ext_v_order,
                            ftheta_ref_poly,
                            lidar_h_ccw,
                            lidar_v_ccw,
                        )
                        u1, v1, ok1 = _project_cam_pt_cute(
                            c1x,
                            c1y,
                            c1z,
                            cam_params,
                            cam_base,
                            extra_params,
                            ext_coeffs,
                            x_lo,
                            x_hi,
                            y_lo,
                            y_hi,
                            margin_factor,
                            cam_mode,
                            has_ext_dist,
                            ext_h_order,
                            ext_v_order,
                            ftheta_ref_poly,
                            lidar_h_ccw,
                            lidar_v_ccw,
                        )
                        u_cur = u0 if ok0 else u1
                        v_cur = v0 if ok0 else v1
                        any_ok = ok0 or ok1
                        last_ok = any_ok
                        if any_ok:
                            prev_tau = cute.Float32(-1.0)
                            rs_it = cutlass.Int32(0)
                            rs_done = False
                            while rs_it < cutlass.Int32(10) and not rs_done:
                                tau = _relative_time_cute(
                                    u_cur,
                                    v_cur,
                                    width,
                                    height,
                                    extra_params,
                                    lidar_a2c,
                                    cam_mode,
                                    rs_mode,
                                    lidar_h_ccw,
                                    lidar_v_ccw,
                                    lidar_h_map,
                                    lidar_w_map,
                                )
                                if rs_it > cutlass.Int32(0) and cute.abs(
                                    tau - prev_tau
                                ) < cute.Float32(1e-6):
                                    rs_done = True
                                else:
                                    prev_tau = tau
                                    omt = cute.Float32(1.0) - tau
                                    tt0 = omt * p0t0 + tau * p1t0
                                    tt1 = omt * p0t1 + tau * p1t1
                                    tt2 = omt * p0t2 + tau * p1t2
                                    tqw, tqx, tqy, tqz = _quat_slerp_cute(
                                        p0qw, p0qx, p0qy, p0qz, p1qw, p1qx, p1qy, p1qz, tau
                                    )
                                    ctx, cty, ctz = _quat_rotate_cute(
                                        tqw, tqx, tqy, tqz, wx, wy, wz
                                    )
                                    un, vn, okn = _project_cam_pt_cute(
                                        ctx + tt0,
                                        cty + tt1,
                                        ctz + tt2,
                                        cam_params,
                                        cam_base,
                                        extra_params,
                                        ext_coeffs,
                                        x_lo,
                                        x_hi,
                                        y_lo,
                                        y_hi,
                                        margin_factor,
                                        cam_mode,
                                        has_ext_dist,
                                        ext_h_order,
                                        ext_v_order,
                                        ftheta_ref_poly,
                                        lidar_h_ccw,
                                        lidar_v_ccw,
                                    )
                                    last_ok = okn
                                    if okn:
                                        u_cur = un
                                        v_cur = vn
                                    else:
                                        rs_done = True
                                rs_it += cutlass.Int32(1)
                        ok_s = any_ok and last_ok
                        if ok_s:
                            pu[s_idx] = u_cur
                            pv[s_idx] = v_cur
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
                            in_screen = True
                            if cutlass.const_expr(cam_mode != _CAM_LIDAR):
                                in_screen = (
                                    (mx2 + rxf > cute.Float32(0.0))
                                    and (mx2 - rxf < wf)
                                    and (my2 + ryf > cute.Float32(0.0))
                                    and (my2 - ryf < hf)
                                )
                            if cute.max(rxf, ryf) > radius_clip and in_screen:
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
def launch_proj_ut_general(
    stream: cuda.CUstream,
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    opacities: cute.Tensor,
    pose0: cute.Tensor,
    pose1: cute.Tensor,
    pose_mid: cute.Tensor,
    cam_params: cute.Tensor,
    extra_params: cute.Tensor,
    ext_coeffs: cute.Tensor,
    lidar_a2c: cute.Tensor,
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
    cam_mode: cutlass.Constexpr,
    rs_mode: cutlass.Constexpr,
    has_rs: cutlass.Constexpr,
    has_ext_dist: cutlass.Constexpr,
    ext_h_order: cutlass.Constexpr,
    ext_v_order: cutlass.Constexpr,
    ftheta_ref_poly: cutlass.Constexpr,
    lidar_h_ccw: cutlass.Constexpr,
    lidar_v_ccw: cutlass.Constexpr,
    lidar_h_map: cutlass.Constexpr,
    lidar_w_map: cutlass.Constexpr,
    require_all_valid: cutlass.Constexpr,
    has_opacities: cutlass.Constexpr,
    calc_comp: cutlass.Constexpr,
    global_z_order: cutlass.Constexpr,
):
    if n_total > 0:
        _proj_ut_general_kernel(
            means,
            quats,
            scales,
            opacities,
            pose0,
            pose1,
            pose_mid,
            cam_params,
            extra_params,
            ext_coeffs,
            lidar_a2c,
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
            cam_mode,
            rs_mode,
            has_rs,
            has_ext_dist,
            ext_h_order,
            ext_v_order,
            ftheta_ref_poly,
            lidar_h_ccw,
            lidar_v_ccw,
            lidar_h_map,
            lidar_w_map,
            require_all_valid,
            has_opacities,
            calc_comp,
            global_z_order,
        ).launch(grid=[(n_total + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_proj_ut_general_call(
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
    cam_mode: int,
    rs_mode: int,
    has_rs: bool,
    has_ext_dist: bool,
    ext_h_order: int,
    ext_v_order: int,
    ftheta_ref_poly: int,
    lidar_h_ccw: bool,
    lidar_v_ccw: bool,
    lidar_h_map: int,
    lidar_w_map: int,
    require_all_valid: bool,
    has_opacities: bool,
    calc_comp: bool,
    global_z_order: bool,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_proj_ut_general,
        compile_key=launch_proj_ut_general,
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
        cam_mode=cam_mode,
        rs_mode=rs_mode,
        has_rs=has_rs,
        has_ext_dist=has_ext_dist,
        ext_h_order=ext_h_order,
        ext_v_order=ext_v_order,
        ftheta_ref_poly=ftheta_ref_poly,
        lidar_h_ccw=lidar_h_ccw,
        lidar_v_ccw=lidar_v_ccw,
        lidar_h_map=lidar_h_map,
        lidar_w_map=lidar_w_map,
        require_all_valid=require_all_valid,
        has_opacities=has_opacities,
        calc_comp=calc_comp,
        global_z_order=global_z_order,
    )


def _pad_last(arr: Array | None, target_len: int, bc_shape: tuple[int, ...]) -> Array:
    if arr is None:
        return jnp.zeros((*bc_shape, target_len), dtype=jnp.float32)
    c = jnp.broadcast_to(jnp.asarray(arr, dtype=jnp.float32), (*bc_shape, arr.shape[-1]))
    if c.shape[-1] < target_len:
        pad_w = [(0, 0)] * (c.ndim - 1) + [(0, target_len - c.shape[-1])]
        c = jnp.pad(c, pad_w)
    return c[..., :target_len]


def fully_fused_projection_ut_cute(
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
    camera_model: CameraModel = "pinhole",
    radial_coeffs: Array | None = None,
    tangential_coeffs: Array | None = None,
    thin_prism_coeffs: Array | None = None,
    ftheta_coeffs: FThetaCameraDistortionParameters | None = None,
    lidar_coeffs: RowOffsetStructuredSpinningLidarModelParametersExt | None = None,
    external_distortion_coeffs: ExternalDistortionModelParameters | None = None,
    rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
    viewmats_rs: Array | None = None,
    ut_alpha: float = 0.1,
    ut_beta: float = 2.0,
    ut_kappa: float = 0.0,
    margin_factor: float = 0.1,
    require_all_valid: bool = True,
    global_z_order: bool = True,
) -> tuple[Array, Array, Array, Array, Array | None]:
    """General non-differentiable CuTe GPU UT projection for all camera models and LiDAR."""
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

    rs_enum = RollingShutterType(rolling_shutter)
    has_rs = rs_enum != RollingShutterType.GLOBAL and viewmats_rs is not None
    rs_mode = int(rs_enum)

    bc_shape = (*batch_shape, C)
    vm0 = jnp.broadcast_to(jnp.asarray(viewmats, dtype=jnp.float32), (*bc_shape, 4, 4))
    p0 = viewmat_to_pose7(vm0)
    if has_rs:
        vm1 = jnp.broadcast_to(jnp.asarray(viewmats_rs, dtype=jnp.float32), (*bc_shape, 4, 4))
        p1 = viewmat_to_pose7(vm1)
        p_mid = interpolate_pose7(p0, p1, jnp.full(bc_shape, 0.5, dtype=jnp.float32))
    else:
        p1 = jnp.zeros((1,), dtype=jnp.float32)
        p_mid = p0

    Ks_b = jnp.broadcast_to(jnp.asarray(Ks, dtype=jnp.float32), (*bc_shape, 3, 3))
    fx = Ks_b[..., 0, 0]
    fy = Ks_b[..., 1, 1]
    cx = Ks_b[..., 0, 2]
    cy = Ks_b[..., 1, 2]

    extra_arr = jnp.zeros((16,), dtype=jnp.float32)
    lidar_a2c = jnp.zeros((1,), dtype=jnp.int32)
    ftheta_ref_poly = 0
    lidar_h_ccw = True
    lidar_v_ccw = True
    lidar_h_map = 1
    lidar_w_map = 1

    if camera_model == "pinhole":
        if radial_coeffs is None and tangential_coeffs is None and thin_prism_coeffs is None:
            cam_mode = _CAM_PINHOLE
            cam_params = jnp.zeros((*bc_shape, 16), dtype=jnp.float32)
            cam_params = (
                cam_params.at[..., 0]
                .set(fx)
                .at[..., 1]
                .set(fy)
                .at[..., 2]
                .set(cx)
                .at[..., 3]
                .set(cy)
            )
        else:
            cam_mode = _CAM_OPENCV_PINHOLE
            rad6 = _pad_last(radial_coeffs, 6, bc_shape)
            tan2 = _pad_last(tangential_coeffs, 2, bc_shape)
            tp4 = _pad_last(thin_prism_coeffs, 4, bc_shape)
            cam_params = jnp.concatenate(
                [fx[..., None], fy[..., None], cx[..., None], cy[..., None], rad6, tan2, tp4],
                axis=-1,
            )
    elif camera_model == "ortho":
        cam_mode = _CAM_ORTHO
        cam_params = jnp.zeros((*bc_shape, 16), dtype=jnp.float32)
        cam_params = (
            cam_params.at[..., 0].set(fx).at[..., 1].set(fy).at[..., 2].set(cx).at[..., 3].set(cy)
        )
    elif camera_model == "fisheye":
        cam_mode = _CAM_FISHEYE
        rad4 = _pad_last(radial_coeffs, 4, bc_shape)
        max_ang = OpenCVFisheyeCameraModel._compute_max_angle(Ks_b, rad4, width, height)
        cam_params = jnp.zeros((*bc_shape, 16), dtype=jnp.float32)
        cam_params = (
            cam_params.at[..., 0]
            .set(fx)
            .at[..., 1]
            .set(fy)
            .at[..., 2]
            .set(cx)
            .at[..., 3]
            .set(cy)
            .at[..., 4:8]
            .set(rad4)
            .at[..., 8]
            .set(max_ang)
        )
    elif camera_model == "ftheta":
        if ftheta_coeffs is None:
            raise ValueError("camera_model='ftheta' requires ftheta_coeffs")
        cam_mode = _CAM_FTHETA
        ftheta_ref_poly = (
            1 if ftheta_coeffs.reference_poly == FThetaPolynomialType.ANGLE_TO_PIXELDIST else 0
        )
        cam_params = jnp.zeros((*bc_shape, 16), dtype=jnp.float32)
        cam_params = cam_params.at[..., 2].set(cx + 0.5).at[..., 3].set(cy + 0.5)
        extra_arr = jnp.asarray(
            list(ftheta_coeffs.pixeldist_to_angle_poly)
            + list(ftheta_coeffs.angle_to_pixeldist_poly)
            + [float(ftheta_coeffs.max_angle)]
            + [float(v) for v in ftheta_coeffs.linear_cde],
            dtype=jnp.float32,
        )
    elif camera_model == "lidar":
        if lidar_coeffs is None:
            raise ValueError("camera_model='lidar' requires lidar_coeffs")
        cam_mode = _CAM_LIDAR
        cam_params = jnp.zeros((*bc_shape, 16), dtype=jnp.float32)
        lidar_h_ccw = lidar_coeffs.fov_horiz_rad.direction == SpinningDirection.COUNTER_CLOCKWISE
        lidar_v_ccw = lidar_coeffs.fov_vert_rad.direction == SpinningDirection.COUNTER_CLOCKWISE
        extra_arr = (
            jnp.zeros((16,), dtype=jnp.float32)
            .at[:5]
            .set(
                jnp.array(
                    [
                        float(lidar_coeffs.fov_horiz_rad.start),
                        float(lidar_coeffs.fov_horiz_rad.span),
                        float(lidar_coeffs.fov_vert_rad.start),
                        float(lidar_coeffs.fov_vert_rad.span),
                        float(lidar_coeffs.n_columns),
                    ],
                    dtype=jnp.float32,
                )
            )
        )
        if has_rs:
            a2c = jnp.asarray(lidar_coeffs.angles_to_columns_map, dtype=jnp.int32)
            lidar_h_map, lidar_w_map = int(a2c.shape[0]), int(a2c.shape[1])
            lidar_a2c = a2c.reshape(-1)
    else:
        raise ValueError(f"Unsupported camera_model: {camera_model!r}")

    has_ext_dist = external_distortion_coeffs is not None and camera_model != "lidar"
    ext_h_order = 0
    ext_v_order = 0
    ext_coeffs = jnp.zeros((1,), dtype=jnp.float32)
    if has_ext_dist:
        if not isinstance(external_distortion_coeffs, BivariateWindshieldModelParameters):
            raise TypeError(
                f"Unsupported external distortion type: {type(external_distortion_coeffs).__name__}"
            )
        if (
            external_distortion_coeffs.reference_poly
            == ExternalDistortionReferencePolynomial.BACKWARD
        ):
            hp = external_distortion_coeffs.horizontal_poly_inverse
            vp = external_distortion_coeffs.vertical_poly_inverse
        else:
            hp = external_distortion_coeffs.horizontal_poly
            vp = external_distortion_coeffs.vertical_poly
        ext_h_order = ref_compute_order(int(hp.shape[-1]))
        ext_v_order = ref_compute_order(int(vp.shape[-1]))
        hp_pad = jnp.pad(hp.astype(jnp.float32), (0, 21 - int(hp.shape[-1])))
        vp_pad = jnp.pad(vp.astype(jnp.float32), (0, 21 - int(vp.shape[-1])))
        ext_coeffs = jnp.concatenate([hp_pad, vp_pad], axis=0)

    has_op = opacities is not None
    op_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_op
        else jax.lax.stop_gradient(opacities.astype(jnp.float32).reshape(-1))
    )
    call = _get_proj_ut_general_call(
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
        cam_mode,
        rs_mode,
        has_rs,
        has_ext_dist,
        ext_h_order,
        ext_v_order,
        ftheta_ref_poly,
        lidar_h_ccw,
        lidar_v_ccw,
        lidar_h_map,
        lidar_w_map,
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
        jax.lax.stop_gradient(p0.reshape(-1)),
        jax.lax.stop_gradient(p1.reshape(-1)),
        jax.lax.stop_gradient(p_mid.reshape(-1)),
        jax.lax.stop_gradient(cam_params.reshape(-1)),
        jax.lax.stop_gradient(extra_arr),
        jax.lax.stop_gradient(ext_coeffs),
        lidar_a2c,
    )
    return (
        radii.reshape(*out_prefix, 2),
        m2d.reshape(*out_prefix, 2),
        depths.reshape(*out_prefix),
        conics.reshape(*out_prefix, 3),
        comp.reshape(*out_prefix) if calc_compensations else None,
    )


__all__ = ["fully_fused_projection_ut_cute", "fully_fused_projection_ut_pinhole_cute"]
