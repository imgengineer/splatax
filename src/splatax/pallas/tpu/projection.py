# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic TPU 3DGS EWA projection (forward + custom VJP backward).

Fuses ``quat_scale_to_covar``, ``world_to_cam``, EWA ``proj`` (``pinhole`` / ``ortho``),
low-pass blur (``eps2d``), 2x2 conic inversion, anti-aliasing compensation, and frustum/radii
culling into a single ``(8, 128)`` VREG-tiled Mosaic TPU kernel with zero HBM intermediates.
Backward recomputes intermediates in VMEM registers and skips culled entries.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import Array

from ..._constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND, MIN_COMPENSATION
from ..._impl.projection import _fully_fused_projection as _fully_fused_projection_jax
from .._vma import vary_outputs, vma_bwd, vma_fwd
from ._common import TPU_LANES, TPU_SUBLANES, ceil_div, pad_axis, pallas_tpu_call, pl

_BLOCK_N: int = TPU_SUBLANES * TPU_LANES  # 1024 Gaussians per VREG tile


def _pack_vreg(x: Array, n_blocks: int) -> Array:
    """``[L, N, F]`` -> ``[L, n_blocks, F, 8, 128]``."""
    lead, n, feat = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    n_pad = n_blocks * _BLOCK_N
    if n_pad > n:
        x = pad_axis(x, 1, n_pad, 0.0)
    return jnp.transpose(
        x.reshape(lead, n_blocks, TPU_SUBLANES, TPU_LANES, feat), (0, 1, 4, 2, 3)
    )


def _unpack_vreg(x: Array, n: int) -> Array:
    """``[L, n_blocks, F, 8, 128]`` -> ``[L, N, F]``."""
    lead, n_blocks, feat = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    return jnp.transpose(x, (0, 1, 3, 4, 2)).reshape(lead, n_blocks * _BLOCK_N, feat)[:, :n, :]


def _pack_cam_params(viewmats: Array, Ks: Array) -> Array:
    """Pack ``viewmats [B*C, 4, 4]`` and ``Ks [B*C, 3, 3]`` into ``[B*C, 16, 8, 128]``."""
    bc = int(viewmats.shape[0])
    r = viewmats[:, :3, :3].reshape(bc, 9)
    t = viewmats[:, :3, 3]
    fx = Ks[:, 0, 0:1]
    fy = Ks[:, 1, 1:2]
    cx = Ks[:, 0, 2:3]
    cy = Ks[:, 1, 2:3]
    cam16 = jnp.concatenate([r, t, fx, fy, cx, cy], axis=1)  # [B*C, 16]
    return jnp.broadcast_to(cam16[:, :, None, None], (bc, 16, TPU_SUBLANES, TPU_LANES))


def _quat_scale_to_cov3d_vreg(
    qw: Array,
    qx: Array,
    qy: Array,
    qz: Array,
    sx: Array,
    sy: Array,
    sz: Array,
) -> tuple[
    tuple[Array, Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array],
]:
    """Compute symmetric 3D covariance upper triangle + rotation + normalized quat in VREGs."""
    sq_norm = qw * qw + qx * qx + qy * qy + qz * qz
    inv_norm = jnp.where(sq_norm > 0.0, jax.lax.rsqrt(jnp.maximum(sq_norm, 1e-24)), 0.0)
    w = qw * inv_norm
    x = qx * inv_norm
    y = qy * inv_norm
    z = qz * inv_norm

    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)

    m00, m01, m02 = r00 * sx, r01 * sy, r02 * sz
    m10, m11, m12 = r10 * sx, r11 * sy, r12 * sz
    m20, m21, m22 = r20 * sx, r21 * sy, r22 * sz

    c00 = m00 * m00 + m01 * m01 + m02 * m02
    c01 = m00 * m10 + m01 * m11 + m02 * m12
    c02 = m00 * m20 + m01 * m21 + m02 * m22
    c11 = m10 * m10 + m11 * m11 + m12 * m12
    c12 = m10 * m20 + m11 * m21 + m12 * m22
    c22 = m20 * m20 + m21 * m21 + m22 * m22

    return (
        (c00, c01, c02, c11, c12, c22),
        (r00, r01, r02, r10, r11, r12, r20, r21, r22),
        (w, x, y, z, inv_norm),
    )


def _sym_conj_3x3(
    r: tuple[Array, ...],
    s: tuple[Array, Array, Array, Array, Array, Array],
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Symmetric congruence ``R @ S @ R^T`` where ``S`` is upper-triangle ``(s00,s01,s02,s11,s12,s22)``."""
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = r
    s00, s01, s02, s11, s12, s22 = s

    # T = R @ S
    t00 = r00 * s00 + r01 * s01 + r02 * s02
    t01 = r00 * s01 + r01 * s11 + r02 * s12
    t02 = r00 * s02 + r01 * s12 + r02 * s22

    t10 = r10 * s00 + r11 * s01 + r12 * s02
    t11 = r10 * s01 + r11 * s11 + r12 * s12
    t12 = r10 * s02 + r11 * s12 + r12 * s22

    t20 = r20 * s00 + r21 * s01 + r22 * s02
    t21 = r20 * s01 + r21 * s11 + r22 * s12
    t22 = r20 * s02 + r21 * s12 + r22 * s22

    # Out = T @ R^T (symmetric)
    o00 = t00 * r00 + t01 * r01 + t02 * r02
    o01 = t00 * r10 + t01 * r11 + t02 * r12
    o02 = t00 * r20 + t01 * r21 + t02 * r22
    o11 = t10 * r10 + t11 * r11 + t12 * r12
    o12 = t10 * r20 + t11 * r21 + t12 * r22
    o22 = t20 * r20 + t21 * r21 + t22 * r22
    return o00, o01, o02, o11, o12, o22


def _proj_3dgs_fwd_tpu(
    means_blk: Array,  # [B, NB, 3, 8, 128]
    cov_or_qs_blk: Array,  # [B, NB, 6 or 7, 8, 128]
    cam_hbm: Array,  # [B*C, 16, 8, 128]
    opa_blk: Array,  # [B, NB, 1, 8, 128] (dummy if not has_opa)
    *,
    b_size: int,
    c_size: int,
    n_blocks: int,
    width: int,
    height: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    use_covars: bool,
    calc_compensations: bool,
    camera_model: str,
    has_opa: bool,
) -> tuple[Array, Array, Array, Array, Array]:
    """Launch Mosaic TPU fused 3DGS projection forward kernel."""
    bc = b_size * c_size
    cs_feat = 6 if use_covars else 7
    w_f = float(width)
    h_f = float(height)
    eps2d_f = float(eps2d)
    near_f = float(near_plane)
    far_f = float(far_plane)
    rclip_f = float(radius_clip)
    is_pinhole = camera_model == "pinhole"

    def kernel(
        m_ref,
        cs_ref,
        cam_ref,
        opa_ref,
        rad_out,
        m2d_out,
        dep_out,
        con_out,
        comp_out,
    ):
        m = m_ref[...]  # [3, 8, 128]
        cs = cs_ref[...]  # [6 or 7, 8, 128]
        cam = cam_ref[...]  # [16, 8, 128]

        if use_covars:
            s3 = (cs[0], cs[1], cs[2], cs[3], cs[4], cs[5])
        else:
            s3, _, _ = _quat_scale_to_cov3d_vreg(
                cs[0], cs[1], cs[2], cs[3], cs[4], cs[5], cs[6]
            )

        r_cam = (cam[0], cam[1], cam[2], cam[3], cam[4], cam[5], cam[6], cam[7], cam[8])
        t0, t1, t2 = cam[9], cam[10], cam[11]
        fx, fy, cx, cy = cam[12], cam[13], cam[14], cam[15]

        # World -> camera means & covariance
        tx = r_cam[0] * m[0] + r_cam[1] * m[1] + r_cam[2] * m[2] + t0
        ty = r_cam[3] * m[0] + r_cam[4] * m[1] + r_cam[5] * m[2] + t1
        tz = r_cam[6] * m[0] + r_cam[7] * m[1] + r_cam[8] * m[2] + t2

        vc00, vc01, vc02, vc11, vc12, vc22 = _sym_conj_3x3(r_cam, s3)

        if is_pinhole:
            tan_fovx = 0.5 * w_f / fx
            tan_fovy = 0.5 * h_f / fy
            lim_xp = (w_f - cx) / fx + 0.3 * tan_fovx
            lim_xn = cx / fx + 0.3 * tan_fovx
            lim_yp = (h_f - cy) / fy + 0.3 * tan_fovy
            lim_yn = cy / fy + 0.3 * tan_fovy
            safe_tz = jnp.where(jnp.abs(tz) > 1e-8, tz, 1.0)
            rz = 1.0 / safe_tz
            rz2 = rz * rz
            tx_c = tz * jnp.clip(tx * rz, -lim_xn, lim_xp)
            ty_c = tz * jnp.clip(ty * rz, -lim_yn, lim_yp)

            j00 = fx * rz
            j02 = -fx * tx_c * rz2
            j11 = fy * rz
            j12 = -fy * ty_c * rz2

            mx2d = fx * tx * rz + cx
            my2d = fy * ty * rz + cy

            # cov2d = J @ cov_c @ J^T (using sparsity J01 = J10 = 0)
            c00_o = j00 * (j00 * vc00 + j02 * vc02) + j02 * (j00 * vc02 + j02 * vc22)
            c01_o = j00 * (j11 * vc01 + j12 * vc02) + j02 * (j11 * vc12 + j12 * vc22)
            c11_o = j11 * (j11 * vc11 + j12 * vc12) + j12 * (j11 * vc12 + j12 * vc22)
        else:
            mx2d = fx * tx + cx
            my2d = fy * ty + cy
            c00_o = fx * fx * vc00
            c01_o = fx * fy * vc01
            c11_o = fy * fy * vc11

        det_orig = c00_o * c11_o - c01_o * c01_o
        c00 = c00_o + eps2d_f
        c01 = c01_o
        c11 = c11_o + eps2d_f
        det_blur = c00 * c11 - c01 * c01

        valid_det = det_blur > 0.0
        safe_det = jnp.where(valid_det, det_blur, 1.0)
        inv_det = jnp.where(valid_det, 1.0 / safe_det, 0.0)
        con0 = c11 * inv_det
        con1 = -c01 * inv_det
        con2 = c00 * inv_det

        if calc_compensations:
            ratio = jnp.where(valid_det, det_orig / safe_det, 0.0)
            comp = jnp.sqrt(jnp.maximum(MIN_COMPENSATION * MIN_COMPENSATION, ratio))
        else:
            comp = jnp.zeros_like(tz)

        valid = valid_det & (tz >= near_f) & (tz <= far_f)
        extend = jnp.full_like(tz, GAUSSIAN_EXTEND)
        if has_opa:
            opac = opa_ref[0]
            if calc_compensations:
                opac = opac * comp
            valid = valid & (opac >= ALPHA_THRESHOLD)
            safe_opac = jnp.maximum(opac, ALPHA_THRESHOLD)
            extend = jnp.minimum(
                GAUSSIAN_EXTEND, jnp.sqrt(2.0 * jnp.log(safe_opac / ALPHA_THRESHOLD))
            )

        rx = jnp.ceil(extend * jnp.sqrt(jnp.maximum(c00, 0.0)))
        ry = jnp.ceil(extend * jnp.sqrt(jnp.maximum(c11, 0.0)))
        valid = (
            valid
            & ~((rx <= rclip_f) & (ry <= rclip_f))
            & (mx2d + rx > 0.0)
            & (mx2d - rx < w_f)
            & (my2d + ry > 0.0)
            & (my2d - ry < h_f)
        )

        rx_i = jnp.where(valid, rx, 0.0).astype(jnp.int32)
        ry_i = jnp.where(valid, ry, 0.0).astype(jnp.int32)
        rad_out[...] = jnp.stack([rx_i, ry_i], axis=0)
        m2d_out[...] = jnp.stack([jnp.where(valid, mx2d, 0.0), jnp.where(valid, my2d, 0.0)], axis=0)
        dep_out[...] = jnp.where(valid, tz, 0.0)[None, :, :]
        con_out[...] = jnp.stack(
            [
                jnp.where(valid, con0, 0.0),
                jnp.where(valid, con1, 0.0),
                jnp.where(valid, con2, 0.0),
            ],
            axis=0,
        )
        comp_out[...] = jnp.where(valid, comp, 0.0)[None, :, :]

    in_specs = [
        pl.BlockSpec(
            (None, None, 3, TPU_SUBLANES, TPU_LANES),
            lambda bc_i, blk_i: (bc_i // c_size, blk_i, 0, 0, 0),
        ),
        pl.BlockSpec(
            (None, None, cs_feat, TPU_SUBLANES, TPU_LANES),
            lambda bc_i, blk_i: (bc_i // c_size, blk_i, 0, 0, 0),
        ),
        pl.BlockSpec(
            (None, 16, TPU_SUBLANES, TPU_LANES),
            lambda bc_i, _blk_i: (bc_i, 0, 0, 0),
        ),
        pl.BlockSpec(
            (None, None, 1, TPU_SUBLANES, TPU_LANES),
            lambda bc_i, blk_i: (bc_i // c_size if has_opa else 0, blk_i if has_opa else 0, 0, 0, 0),
        ),
    ]
    out_specs = (
        pl.BlockSpec((None, None, 2, TPU_SUBLANES, TPU_LANES), lambda bc_i, blk_i: (bc_i, blk_i, 0, 0, 0)),
        pl.BlockSpec((None, None, 2, TPU_SUBLANES, TPU_LANES), lambda bc_i, blk_i: (bc_i, blk_i, 0, 0, 0)),
        pl.BlockSpec((None, None, 1, TPU_SUBLANES, TPU_LANES), lambda bc_i, blk_i: (bc_i, blk_i, 0, 0, 0)),
        pl.BlockSpec((None, None, 3, TPU_SUBLANES, TPU_LANES), lambda bc_i, blk_i: (bc_i, blk_i, 0, 0, 0)),
        pl.BlockSpec((None, None, 1, TPU_SUBLANES, TPU_LANES), lambda bc_i, blk_i: (bc_i, blk_i, 0, 0, 0)),
    )
    out_shapes = (
        jax.ShapeDtypeStruct((bc, n_blocks, 2, TPU_SUBLANES, TPU_LANES), jnp.int32),
        jax.ShapeDtypeStruct((bc, n_blocks, 2, TPU_SUBLANES, TPU_LANES), jnp.float32),
        jax.ShapeDtypeStruct((bc, n_blocks, 1, TPU_SUBLANES, TPU_LANES), jnp.float32),
        jax.ShapeDtypeStruct((bc, n_blocks, 3, TPU_SUBLANES, TPU_LANES), jnp.float32),
        jax.ShapeDtypeStruct((bc, n_blocks, 1, TPU_SUBLANES, TPU_LANES), jnp.float32),
    )
    return pallas_tpu_call(
        kernel,
        out_shape=out_shapes,
        grid=(bc, n_blocks),
        in_specs=in_specs,
        out_specs=out_specs,
        dimension_semantics=("parallel", "parallel"),
        name=f"splatax_proj_3dgs_{camera_model}_fwd_tpu",
    )(means_blk, cov_or_qs_blk, cam_hbm, opa_blk)


def _proj_3dgs_bwd_tpu(
    means_blk: Array,  # [B, NB, 3, 8, 128]
    cov_or_qs_blk: Array,  # [B, NB, 6 or 7, 8, 128]
    cam_hbm: Array,  # [B*C, 16, 8, 128]
    rad_blk: Array,  # [B*C, NB, 2, 8, 128] int32
    con_blk: Array,  # [B*C, NB, 3, 8, 128] float32
    comp_blk: Array,  # [B*C, NB, 1, 8, 128] float32
    v_m2d_blk: Array,  # [B*C, NB, 2, 8, 128]
    v_dep_blk: Array,  # [B*C, NB, 1, 8, 128]
    v_con_blk: Array,  # [B*C, NB, 3, 8, 128]
    v_comp_blk: Array,  # [B*C, NB, 1, 8, 128]
    *,
    b_size: int,
    c_size: int,
    n_blocks: int,
    width: int,
    height: int,
    eps2d: float,
    use_covars: bool,
    calc_compensations: bool,
    camera_model: str,
    compute_cam_grad: bool,
) -> tuple[Array, Array, Array]:
    """Launch Mosaic TPU fused 3DGS projection backward -> ``(v_means, v_cov_or_qs, v_vm_part)``."""
    bc = b_size * c_size
    cs_feat = 6 if use_covars else 7
    w_f = float(width)
    h_f = float(height)
    eps2d_f = float(eps2d)
    is_pinhole = camera_model == "pinhole"

    def kernel(
        m_ref,
        cs_ref,
        cam_ref,
        rad_ref,
        con_ref,
        comp_ref,
        vm2d_ref,
        vdep_ref,
        vcon_ref,
        vcomp_ref,
        vm_out,
        vcs_out,
        vcam_part_out,
    ):
        rad = rad_ref[...]  # [2, 8, 128]
        valid = (rad[0] > 0) & (rad[1] > 0)

        m = m_ref[...]
        cs = cs_ref[...]
        cam = cam_ref[...]
        con = con_ref[...]
        vm2d = vm2d_ref[...]
        vdep = vdep_ref[0]
        vcon = vcon_ref[...]

        v_mx2d = jnp.where(valid, vm2d[0], 0.0)
        v_my2d = jnp.where(valid, vm2d[1], 0.0)
        v_tz_in = jnp.where(valid, vdep, 0.0)
        va = jnp.where(valid, vcon[0], 0.0)
        vb = jnp.where(valid, vcon[1], 0.0)
        vc = jnp.where(valid, vcon[2], 0.0)

        if use_covars:
            s3 = (cs[0], cs[1], cs[2], cs[3], cs[4], cs[5])
        else:
            s3, rot, q_info = _quat_scale_to_cov3d_vreg(
                cs[0], cs[1], cs[2], cs[3], cs[4], cs[5], cs[6]
            )

        r_cam = (cam[0], cam[1], cam[2], cam[3], cam[4], cam[5], cam[6], cam[7], cam[8])
        t0, t1, t2 = cam[9], cam[10], cam[11]
        fx, fy, cx, cy = cam[12], cam[13], cam[14], cam[15]

        tx = r_cam[0] * m[0] + r_cam[1] * m[1] + r_cam[2] * m[2] + t0
        ty = r_cam[3] * m[0] + r_cam[4] * m[1] + r_cam[5] * m[2] + t1
        tz = r_cam[6] * m[0] + r_cam[7] * m[1] + r_cam[8] * m[2] + t2
        vc00, vc01, vc02, vc11, vc12, vc22 = _sym_conj_3x3(r_cam, s3)

        # 1. v_conics -> v_cov2d (using exact -C^{-1} V C^{-1})
        ca, cb, cc = con[0], con[1], con[2]
        v_c00 = -(ca * ca * va + ca * cb * vb + cb * cb * vc)
        v_c11 = -(cb * cb * va + cb * cc * vb + cc * cc * vc)
        v_c01 = -(2.0 * ca * cb * va + (ca * cc + cb * cb) * vb + 2.0 * cb * cc * vc)

        if is_pinhole:
            tan_fovx = 0.5 * w_f / fx
            tan_fovy = 0.5 * h_f / fy
            lim_xp = (w_f - cx) / fx + 0.3 * tan_fovx
            lim_xn = cx / fx + 0.3 * tan_fovx
            lim_yp = (h_f - cy) / fy + 0.3 * tan_fovy
            lim_yn = cy / fy + 0.3 * tan_fovy
            safe_tz = jnp.where(jnp.abs(tz) > 1e-8, tz, 1.0)
            rz = 1.0 / safe_tz
            rz2 = rz * rz
            raw_x = tx * rz
            raw_y = ty * rz
            in_x = (raw_x >= -lim_xn) & (raw_x <= lim_xp)
            in_y = (raw_y >= -lim_yn) & (raw_y <= lim_yp)
            clip_x = jnp.clip(raw_x, -lim_xn, lim_xp)
            clip_y = jnp.clip(raw_y, -lim_yn, lim_yp)
            tx_c = tz * clip_x
            ty_c = tz * clip_y

            j00 = fx * rz
            j02 = -fx * tx_c * rz2
            j11 = fy * rz
            j12 = -fy * ty_c * rz2

            c00_o = j00 * (j00 * vc00 + j02 * vc02) + j02 * (j00 * vc02 + j02 * vc22)
            c01_o = j00 * (j11 * vc01 + j12 * vc02) + j02 * (j11 * vc12 + j12 * vc22)
            c11_o = j11 * (j11 * vc11 + j12 * vc12) + j12 * (j11 * vc12 + j12 * vc22)
        else:
            j00 = fx
            j02 = jnp.zeros_like(fx)
            j11 = fy
            j12 = jnp.zeros_like(fy)
            c00_o = fx * fx * vc00
            c01_o = fx * fy * vc01
            c11_o = fy * fy * vc11

        if calc_compensations:
            v_cp = jnp.where(valid, vcomp_ref[0], 0.0)
            c00_b = c00_o + eps2d_f
            c11_b = c11_o + eps2d_f
            det_orig = c00_o * c11_o - c01_o * c01_o
            det_blur = c00_b * c11_b - c01_o * c01_o
            safe_det = jnp.where(det_blur > 0.0, det_blur, 1.0)
            ratio = det_orig / safe_det
            uncl_comp = valid & (det_blur > 0.0) & (ratio > MIN_COMPENSATION * MIN_COMPENSATION)
            comp_v = jnp.maximum(comp_ref[0], MIN_COMPENSATION)
            v_ratio = jnp.where(uncl_comp, v_cp / (2.0 * comp_v), 0.0)
            inv_db = 1.0 / safe_det
            v_c00 = v_c00 + v_ratio * (c11_o - ratio * c11_b) * inv_db
            v_c11 = v_c11 + v_ratio * (c00_o - ratio * c00_b) * inv_db
            v_c01 = v_c01 + v_ratio * (2.0 * c01_o * (ratio - 1.0)) * inv_db

        # Symmetric 2x2 cotangent matrix V2 = [[v_c00, v_c01_h], [v_c01_h, v_c11]]
        v_c01_h = 0.5 * v_c01

        # 2. v_cov_c = J^T @ V2 @ J (symmetric 3x3)
        # Rows of J^T @ V2 (3x2):
        # row 0: [j00 * v_c00,       j00 * v_c01_h]
        # row 1: [j11 * v_c01_h,     j11 * v_c11]
        # row 2: [j02*v_c00 + j12*v_c01_h, j02*v_c01_h + j12*v_c11]
        jt_v_00 = j00 * v_c00
        jt_v_01 = j00 * v_c01_h
        jt_v_10 = j11 * v_c01_h
        jt_v_11 = j11 * v_c11
        jt_v_20 = j02 * v_c00 + j12 * v_c01_h
        jt_v_21 = j02 * v_c01_h + j12 * v_c11

        v_vc00 = jt_v_00 * j00
        v_vc01 = jt_v_01 * j11
        v_vc02 = jt_v_00 * j02 + jt_v_01 * j12
        v_vc11 = jt_v_11 * j11
        v_vc12 = jt_v_10 * j02 + jt_v_11 * j12
        v_vc22 = jt_v_20 * j02 + jt_v_21 * j12

        # 3. v_means_c = d(means2d)/d(mc) + d(depths)/d(mc) + d(J)/d(mc)
        if is_pinhole:
            # v_J = 2 * V2 @ J @ cov_c (only need entries j00, j02, j11, j12)
            # First Q = J @ cov_c (2x3)
            q00 = j00 * vc00 + j02 * vc02
            q01 = j00 * vc01 + j02 * vc12
            q02 = j00 * vc02 + j02 * vc22
            q10 = j11 * vc01 + j12 * vc02
            q11 = j11 * vc11 + j12 * vc12
            q12 = j11 * vc12 + j12 * vc22

            v_j00 = 2.0 * (v_c00 * q00 + v_c01_h * q10)
            v_j02 = 2.0 * (v_c00 * q02 + v_c01_h * q12)
            v_j11 = 2.0 * (v_c01_h * q01 + v_c11 * q11)
            v_j12 = 2.0 * (v_c01_h * q02 + v_c11 * q12)

            # d(tx_c)/d(tx) = in_x, d(tx_c)/d(tz) = clip_x if not in_x else 0
            # Actually: j02 = -fx * tx_c * rz2 = -fx * clip(tx/tz) * rz!
            # Check exact derivative of j02 = -fx * tz * clip(tx/tz) / tz^2 = -fx * clip(tx/tz) / tz:
            #   dj02/dtx = -fx * rz2  (if in_x else 0)
            #   dj02/dtz = +2 * fx * tx * rz^3  (if in_x)  OR  +fx * clip_x * rz2  (if not in_x)
            # Notice: when in_x, clip_x == tx*rz, so dj02/dtz = 2*fx*clip_x*rz2 if in_x else fx*clip_x*rz2!
            tz_safe = jnp.abs(tz) > 1e-8
            v_tx = fx * rz * v_mx2d + jnp.where(in_x & tz_safe, -fx * rz2 * v_j02, 0.0)
            v_ty = fy * rz * v_my2d + jnp.where(in_y & tz_safe, -fy * rz2 * v_j12, 0.0)
            v_tz = (
                v_tz_in
                - (fx * tx * v_mx2d + fy * ty * v_my2d) * rz2
                - (fx * v_j00 + fy * v_j11) * rz2
                + jnp.where(tz_safe, jnp.where(in_x, 2.0, 1.0) * fx * clip_x * rz2 * v_j02, 0.0)
                + jnp.where(tz_safe, jnp.where(in_y, 2.0, 1.0) * fy * clip_y * rz2 * v_j12, 0.0)
            )
            v_tx = jnp.where(valid, v_tx, 0.0)
            v_ty = jnp.where(valid, v_ty, 0.0)
            v_tz = jnp.where(valid, v_tz, 0.0)
        else:
            v_tx = fx * v_mx2d
            v_ty = fy * v_my2d
            v_tz = v_tz_in

        # 4. World -> camera backward: v_means = R^T @ v_mc, v_cov3d = R^T @ V_vc @ R
        r_cam_t = (
            r_cam[0], r_cam[3], r_cam[6],
            r_cam[1], r_cam[4], r_cam[7],
            r_cam[2], r_cam[5], r_cam[8],
        )
        v_mx = r_cam[0] * v_tx + r_cam[3] * v_ty + r_cam[6] * v_tz
        v_my = r_cam[1] * v_tx + r_cam[4] * v_ty + r_cam[7] * v_tz
        v_mz = r_cam[2] * v_tx + r_cam[5] * v_ty + r_cam[8] * v_tz
        vm_out[...] = jnp.stack([v_mx, v_my, v_mz], axis=0)

        v_s00, v_s01, v_s02, v_s11, v_s12, v_s22 = _sym_conj_3x3(
            r_cam_t, (v_vc00, v_vc01, v_vc02, v_vc11, v_vc12, v_vc22)
        )

        # Optional camera pose gradient partial sums over this 1024-element block.
        if compute_cam_grad:
            # v_R = outer(v_mc, m) + 2 * V_vc @ (R @ S3)
            rs00 = r_cam[0] * s3[0] + r_cam[1] * s3[1] + r_cam[2] * s3[2]
            rs01 = r_cam[0] * s3[1] + r_cam[1] * s3[3] + r_cam[2] * s3[4]
            rs02 = r_cam[0] * s3[2] + r_cam[1] * s3[4] + r_cam[2] * s3[5]
            rs10 = r_cam[3] * s3[0] + r_cam[4] * s3[1] + r_cam[5] * s3[2]
            rs11 = r_cam[3] * s3[1] + r_cam[4] * s3[3] + r_cam[5] * s3[4]
            rs12 = r_cam[3] * s3[2] + r_cam[4] * s3[4] + r_cam[5] * s3[5]
            rs20 = r_cam[6] * s3[0] + r_cam[7] * s3[1] + r_cam[8] * s3[2]
            rs21 = r_cam[6] * s3[1] + r_cam[7] * s3[3] + r_cam[8] * s3[4]
            rs22 = r_cam[6] * s3[2] + r_cam[7] * s3[4] + r_cam[8] * s3[5]

            vr00 = v_tx * m[0] + 2.0 * (v_vc00 * rs00 + v_vc01 * rs10 + v_vc02 * rs20)
            vr01 = v_tx * m[1] + 2.0 * (v_vc00 * rs01 + v_vc01 * rs11 + v_vc02 * rs21)
            vr02 = v_tx * m[2] + 2.0 * (v_vc00 * rs02 + v_vc01 * rs12 + v_vc02 * rs22)
            vr10 = v_ty * m[0] + 2.0 * (v_vc01 * rs00 + v_vc11 * rs10 + v_vc12 * rs20)
            vr11 = v_ty * m[1] + 2.0 * (v_vc01 * rs01 + v_vc11 * rs11 + v_vc12 * rs21)
            vr12 = v_ty * m[2] + 2.0 * (v_vc01 * rs02 + v_vc11 * rs12 + v_vc12 * rs22)
            vr20 = v_tz * m[0] + 2.0 * (v_vc02 * rs00 + v_vc12 * rs10 + v_vc22 * rs20)
            vr21 = v_tz * m[1] + 2.0 * (v_vc02 * rs01 + v_vc12 * rs11 + v_vc22 * rs21)
            vr22 = v_tz * m[2] + 2.0 * (v_vc02 * rs02 + v_vc12 * rs12 + v_vc22 * rs22)

            parts = [
                jnp.sum(x)
                for x in (vr00, vr01, vr02, vr10, vr11, vr12, vr20, vr21, vr22, v_tx, v_ty, v_tz)
            ]
            z_s = jnp.float32(0.0)
            p16 = jnp.stack([*parts, z_s, z_s, z_s, z_s], axis=0)  # [16]
            vcam_part_out[...] = jnp.broadcast_to(
                p16[:, None, None], (16, TPU_SUBLANES, TPU_LANES)
            )
        else:
            vcam_part_out[...] = jnp.zeros((16, TPU_SUBLANES, TPU_LANES), dtype=jnp.float32)

        # 5. Covariance / (quat, scale) backward
        if use_covars:
            # Note: upper-triangle off-diagonals count twice in symmetric 3x3.
            vcs_out[...] = jnp.stack(
                [v_s00, 2.0 * v_s01, 2.0 * v_s02, v_s11, 2.0 * v_s12, v_s22], axis=0
            )
        else:
            r00, r01, r02, r10, r11, r12, r20, r21, r22 = rot
            w, x, y, z, inv_norm = q_info
            sx, sy, sz = cs[4], cs[5], cs[6]

            m00, m01, m02 = r00 * sx, r01 * sy, r02 * sz
            m10, m11, m12 = r10 * sx, r11 * sy, r12 * sz
            m20, m21, m22 = r20 * sx, r21 * sy, r22 * sz

            # v_M = 2 * V_s @ M
            vm00 = 2.0 * (v_s00 * m00 + v_s01 * m10 + v_s02 * m20)
            vm01 = 2.0 * (v_s00 * m01 + v_s01 * m11 + v_s02 * m21)
            vm02 = 2.0 * (v_s00 * m02 + v_s01 * m12 + v_s02 * m22)
            vm10 = 2.0 * (v_s01 * m00 + v_s11 * m10 + v_s12 * m20)
            vm11 = 2.0 * (v_s01 * m01 + v_s11 * m11 + v_s12 * m21)
            vm12 = 2.0 * (v_s01 * m02 + v_s11 * m12 + v_s12 * m22)
            vm20 = 2.0 * (v_s02 * m00 + v_s12 * m10 + v_s22 * m20)
            vm21 = 2.0 * (v_s02 * m01 + v_s12 * m11 + v_s22 * m21)
            vm22 = 2.0 * (v_s02 * m02 + v_s12 * m12 + v_s22 * m22)

            v_sx = vm00 * r00 + vm10 * r10 + vm20 * r20
            v_sy = vm01 * r01 + vm11 * r11 + vm21 * r21
            v_sz = vm02 * r02 + vm12 * r12 + vm22 * r22

            # v_Rot = v_M * diag(s)
            vr_00, vr_01, vr_02 = vm00 * sx, vm01 * sy, vm02 * sz
            vr_10, vr_11, vr_12 = vm10 * sx, vm11 * sy, vm12 * sz
            vr_20, vr_21, vr_22 = vm20 * sx, vm21 * sy, vm22 * sz

            # d(Rot)/d(w, x, y, z)
            v_w = 2.0 * (
                x * (vr_21 - vr_12) + y * (vr_02 - vr_20) + z * (vr_10 - vr_01)
            )
            v_x = 2.0 * (
                -2.0 * x * (vr_11 + vr_22)
                + y * (vr_01 + vr_10)
                + z * (vr_02 + vr_20)
                + w * (vr_21 - vr_12)
            )
            v_y = 2.0 * (
                x * (vr_01 + vr_10)
                - 2.0 * y * (vr_00 + vr_22)
                + z * (vr_12 + vr_21)
                + w * (vr_02 - vr_20)
            )
            v_z = 2.0 * (
                x * (vr_02 + vr_20)
                + y * (vr_12 + vr_21)
                - 2.0 * z * (vr_00 + vr_11)
                + w * (vr_10 - vr_01)
            )

            # Chain through safe_normalize
            dot_q = v_w * w + v_x * x + v_y * y + v_z * z
            v_qw = (v_w - dot_q * w) * inv_norm
            v_qx = (v_x - dot_q * x) * inv_norm
            v_qy = (v_y - dot_q * y) * inv_norm
            v_qz = (v_z - dot_q * z) * inv_norm

            vcs_out[...] = jnp.stack([v_qw, v_qx, v_qy, v_qz, v_sx, v_sy, v_sz], axis=0)

    in_specs = [
        pl.BlockSpec((None, None, 3, TPU_SUBLANES, TPU_LANES), lambda bc_i, blk_i: (bc_i // c_size, blk_i, 0, 0, 0)),
        pl.BlockSpec((None, None, cs_feat, TPU_SUBLANES, TPU_LANES), lambda bc_i, blk_i: (bc_i // c_size, blk_i, 0, 0, 0)),
        pl.BlockSpec((None, 16, TPU_SUBLANES, TPU_LANES), lambda bc_i, _blk_i: (bc_i, 0, 0, 0)),
        pl.BlockSpec((None, None, 2, TPU_SUBLANES, TPU_LANES), lambda bc_i, blk_i: (bc_i, blk_i, 0, 0, 0)),
        pl.BlockSpec((None, None, 3, TPU_SUBLANES, TPU_LANES), lambda bc_i, blk_i: (bc_i, blk_i, 0, 0, 0)),
        pl.BlockSpec((None, None, 1, TPU_SUBLANES, TPU_LANES), lambda bc_i, blk_i: (bc_i, blk_i, 0, 0, 0)),
        pl.BlockSpec((None, None, 2, TPU_SUBLANES, TPU_LANES), lambda bc_i, blk_i: (bc_i, blk_i, 0, 0, 0)),
        pl.BlockSpec((None, None, 1, TPU_SUBLANES, TPU_LANES), lambda bc_i, blk_i: (bc_i, blk_i, 0, 0, 0)),
        pl.BlockSpec((None, None, 3, TPU_SUBLANES, TPU_LANES), lambda bc_i, blk_i: (bc_i, blk_i, 0, 0, 0)),
        pl.BlockSpec((None, None, 1, TPU_SUBLANES, TPU_LANES), lambda bc_i, blk_i: (bc_i, blk_i, 0, 0, 0)),
    ]
    out_specs = (
        pl.BlockSpec((None, None, 3, TPU_SUBLANES, TPU_LANES), lambda bc_i, blk_i: (bc_i, blk_i, 0, 0, 0)),
        pl.BlockSpec((None, None, cs_feat, TPU_SUBLANES, TPU_LANES), lambda bc_i, blk_i: (bc_i, blk_i, 0, 0, 0)),
        pl.BlockSpec((None, None, 16, TPU_SUBLANES, TPU_LANES), lambda bc_i, blk_i: (bc_i, blk_i, 0, 0, 0)),
    )
    out_shapes = (
        jax.ShapeDtypeStruct((bc, n_blocks, 3, TPU_SUBLANES, TPU_LANES), jnp.float32),
        jax.ShapeDtypeStruct((bc, n_blocks, cs_feat, TPU_SUBLANES, TPU_LANES), jnp.float32),
        jax.ShapeDtypeStruct((bc, n_blocks, 16, TPU_SUBLANES, TPU_LANES), jnp.float32),
    )
    return pallas_tpu_call(
        kernel,
        out_shape=out_shapes,
        grid=(bc, n_blocks),
        in_specs=in_specs,
        out_specs=out_specs,
        dimension_semantics=("parallel", "parallel"),
        name=f"splatax_proj_3dgs_{camera_model}_bwd_tpu",
    )(
        means_blk,
        cov_or_qs_blk,
        cam_hbm,
        rad_blk,
        con_blk,
        comp_blk,
        v_m2d_blk,
        v_dep_blk,
        v_con_blk,
        v_comp_blk,
    )


def fully_fused_projection_tpu(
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
    *,
    compute_cam_grad: bool = True,
    packed: bool = False,
):
    """Pallas Mosaic TPU fused 3DGS projection (``packed=False`` + eager ``packed=True``)."""
    if packed:
        return _fully_fused_projection_jax(
            means,
            covars,
            quats,
            scales,
            viewmats,
            Ks,
            width,
            height,
            eps2d=eps2d,
            near_plane=near_plane,
            far_plane=far_plane,
            radius_clip=radius_clip,
            packed=True,
            calc_compensations=calc_compensations,
            camera_model=camera_model,
            opacities=opacities,
        )

    means_f = jnp.asarray(means, dtype=jnp.float32)
    vm_f = jnp.asarray(viewmats, dtype=jnp.float32)
    ks_f = jnp.asarray(Ks, dtype=jnp.float32)

    batch_shape = means_f.shape[:-2]
    b_size = int(math.prod(batch_shape)) if batch_shape else 1
    n_gauss = int(means_f.shape[-2])
    c_size = int(vm_f.shape[-3])
    bc = b_size * c_size

    if n_gauss == 0 or c_size == 0 or b_size == 0:
        z_rad = jnp.zeros((*batch_shape, c_size, n_gauss, 2), dtype=jnp.int32)
        z_m2d = jnp.zeros((*batch_shape, c_size, n_gauss, 2), dtype=jnp.float32)
        z_dep = jnp.zeros((*batch_shape, c_size, n_gauss), dtype=jnp.float32)
        z_con = jnp.zeros((*batch_shape, c_size, n_gauss, 3), dtype=jnp.float32)
        z_cmp = (
            jnp.zeros((*batch_shape, c_size, n_gauss), dtype=jnp.float32)
            if calc_compensations
            else None
        )
        return z_rad, z_m2d, z_dep, z_con, z_cmp

    use_covars = covars is not None
    cov_is_full_3x3 = use_covars and covars.ndim == len(batch_shape) + 3
    if use_covars:
        assert covars is not None
        cov_f = jnp.asarray(covars, dtype=jnp.float32)
        if cov_is_full_3x3:
            c_3x3 = cov_f.reshape(b_size, n_gauss, 3, 3)
            # Symmetrize off-diagonals as 0.5*(c_ij + c_ji) so VJP distributes evenly.
            cs_arg = jnp.stack(
                [
                    c_3x3[:, :, 0, 0],
                    0.5 * (c_3x3[:, :, 0, 1] + c_3x3[:, :, 1, 0]),
                    0.5 * (c_3x3[:, :, 0, 2] + c_3x3[:, :, 2, 0]),
                    c_3x3[:, :, 1, 1],
                    0.5 * (c_3x3[:, :, 1, 2] + c_3x3[:, :, 2, 1]),
                    c_3x3[:, :, 2, 2],
                ],
                axis=-1,
            )
        else:
            cs_arg = cov_f.reshape(b_size, n_gauss, 6)
    else:
        assert quats is not None and scales is not None
        q_f = jnp.asarray(quats, dtype=jnp.float32).reshape(b_size, n_gauss, 4)
        s_f = jnp.asarray(scales, dtype=jnp.float32).reshape(b_size, n_gauss, 3)
        cs_arg = jnp.concatenate([q_f, s_f], axis=-1)  # [B, N, 7]

    has_opa = opacities is not None
    n_blocks = ceil_div(n_gauss, _BLOCK_N)
    means_3d = means_f.reshape(b_size, n_gauss, 3)
    vm_3d = vm_f.reshape(bc, 4, 4)
    ks_3d = ks_f.reshape(bc, 3, 3)
    opa_blk = (
        jnp.zeros((1, 1, 1, TPU_SUBLANES, TPU_LANES), dtype=jnp.float32)
        if not has_opa
        else _pack_vreg(jnp.asarray(opacities, dtype=jnp.float32).reshape(b_size, n_gauss, 1), n_blocks)
    )

    @functools.partial(jax.custom_vjp)
    @vary_outputs
    def _proj_op(m_a, cs_a, vm_a, ks_a, opa_a):
        m_blk = _pack_vreg(m_a, n_blocks)
        cs_blk = _pack_vreg(cs_a, n_blocks)
        cam_hbm = _pack_cam_params(vm_a, ks_a)
        rad_b, m2d_b, dep_b, con_b, comp_b = _proj_3dgs_fwd_tpu(
            m_blk,
            cs_blk,
            cam_hbm,
            opa_a,
            b_size=b_size,
            c_size=c_size,
            n_blocks=n_blocks,
            width=width,
            height=height,
            eps2d=eps2d,
            near_plane=near_plane,
            far_plane=far_plane,
            radius_clip=radius_clip,
            use_covars=use_covars,
            calc_compensations=calc_compensations,
            camera_model=camera_model,
            has_opa=has_opa,
        )
        return (
            _unpack_vreg(rad_b, n_gauss),
            _unpack_vreg(m2d_b, n_gauss),
            _unpack_vreg(dep_b, n_gauss)[:, :, 0],
            _unpack_vreg(con_b, n_gauss),
            _unpack_vreg(comp_b, n_gauss)[:, :, 0],
        )

    def _proj_fwd(m_a, cs_a, vm_a, ks_a, opa_a):
        m_blk = _pack_vreg(m_a, n_blocks)
        cs_blk = _pack_vreg(cs_a, n_blocks)
        cam_hbm = _pack_cam_params(vm_a, ks_a)
        rad_b, m2d_b, dep_b, con_b, comp_b = _proj_3dgs_fwd_tpu(
            m_blk,
            cs_blk,
            cam_hbm,
            opa_a,
            b_size=b_size,
            c_size=c_size,
            n_blocks=n_blocks,
            width=width,
            height=height,
            eps2d=eps2d,
            near_plane=near_plane,
            far_plane=far_plane,
            radius_clip=radius_clip,
            use_covars=use_covars,
            calc_compensations=calc_compensations,
            camera_model=camera_model,
            has_opa=has_opa,
        )
        outs = (
            _unpack_vreg(rad_b, n_gauss),
            _unpack_vreg(m2d_b, n_gauss),
            _unpack_vreg(dep_b, n_gauss)[:, :, 0],
            _unpack_vreg(con_b, n_gauss),
            _unpack_vreg(comp_b, n_gauss)[:, :, 0],
        )
        res = (m_blk, cs_blk, cam_hbm, rad_b, con_b, comp_b)
        return outs, res

    def _proj_bwd(res, cotangents):
        m_blk, cs_blk, cam_hbm, rad_b, con_b, comp_b = res
        _, v_m2d, v_dep, v_con, v_comp = cotangents
        v_m2d_b = _pack_vreg(jnp.asarray(v_m2d, dtype=jnp.float32), n_blocks)
        v_dep_b = _pack_vreg(jnp.asarray(v_dep, dtype=jnp.float32)[:, :, None], n_blocks)
        v_con_b = _pack_vreg(jnp.asarray(v_con, dtype=jnp.float32), n_blocks)
        v_comp_b = _pack_vreg(jnp.asarray(v_comp, dtype=jnp.float32)[:, :, None], n_blocks)

        vm_b, vcs_b, vcam_part = _proj_3dgs_bwd_tpu(
            m_blk,
            cs_blk,
            cam_hbm,
            rad_b,
            con_b,
            comp_b,
            v_m2d_b,
            v_dep_b,
            v_con_b,
            v_comp_b,
            b_size=b_size,
            c_size=c_size,
            n_blocks=n_blocks,
            width=width,
            height=height,
            eps2d=eps2d,
            use_covars=use_covars,
            calc_compensations=calc_compensations,
            camera_model=camera_model,
            compute_cam_grad=compute_cam_grad,
        )
        v_means = jnp.sum(
            _unpack_vreg(vm_b, n_gauss).reshape(b_size, c_size, n_gauss, 3), axis=1
        )
        v_cs = jnp.sum(
            _unpack_vreg(vcs_b, n_gauss).reshape(b_size, c_size, n_gauss, 6 if use_covars else 7),
            axis=1,
        )

        if compute_cam_grad:
            # vcam_part: [BC, NB, 16, 8, 128] -> take [0, 0] per block and sum over NB.
            p_sum = jnp.sum(vcam_part[:, :, :12, 0, 0], axis=1)  # [BC, 12]
            v_r = p_sum[:, :9].reshape(bc, 3, 3)
            v_t = p_sum[:, 9:12].reshape(bc, 3, 1)
            v_top = jnp.concatenate([v_r, v_t], axis=-1)  # [BC, 3, 4]
            v_vm = jnp.concatenate([v_top, jnp.zeros((bc, 1, 4), dtype=jnp.float32)], axis=-2)
        else:
            v_vm = jnp.zeros((bc, 4, 4), dtype=jnp.float32)

        return v_means, v_cs, v_vm, jnp.zeros((bc, 3, 3), dtype=jnp.float32), None

    _proj_op.defvjp(vma_fwd(_proj_fwd), vma_bwd(_proj_bwd))
    rad, m2d, dep, con, comp = _proj_op(means_3d, cs_arg, vm_3d, ks_3d, opa_blk)

    rad_out = rad.reshape(*batch_shape, c_size, n_gauss, 2)
    m2d_out = m2d.reshape(*batch_shape, c_size, n_gauss, 2)
    dep_out = dep.reshape(*batch_shape, c_size, n_gauss)
    con_out = con.reshape(*batch_shape, c_size, n_gauss, 3)
    comp_out = comp.reshape(*batch_shape, c_size, n_gauss) if calc_compensations else None
    return rad_out, m2d_out, dep_out, con_out, comp_out


__all__ = ["fully_fused_projection_tpu"]
