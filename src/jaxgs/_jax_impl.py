"""Pure-JAX implementations of gsplat 3DGS primitives (CPU/GPU portable & differentiable)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ._constants import (
    ALPHA_THRESHOLD,
    GAUSSIAN_EXTEND,
    MAX_ALPHA,
    MIN_COMPENSATION,
    MIN_ONE_MINUS_ALPHA,
    SH_C0,
    TRANSMITTANCE_THRESHOLD,
    bits_for_count,
)
from ._math import _quat_scale_to_covar_preci, _safe_normalize

# ---------------------------------------------------------------------------
# 1. Coordinate & Covariance Transforms
# ---------------------------------------------------------------------------


def _world_to_cam(
    means: Array,  # [..., N, 3]
    covars: Array,  # [..., N, 3, 3]
    viewmats: Array,  # [..., C, 4, 4]
) -> tuple[Array, Array]:
    """Transform Gaussian means and 3x3 covariances from world to camera space."""
    R = viewmats[..., :3, :3]  # [..., C, 3, 3]
    t = viewmats[..., :3, 3]  # [..., C, 3]
    p = jax.lax.Precision.HIGHEST
    means_c = jnp.einsum("...cij,...nj->...cni", R, means, precision=p) + t[..., None, :]
    covars_c = jnp.einsum("...cij,...njk,...clk->...cnil", R, covars, R, precision=p)
    return means_c, covars_c


def _triu_to_full_3x3(triu: Array) -> Array:
    """Convert symmetric 6-element [c00, c01, c02, c11, c12, c22] to [..., 3, 3]."""
    c00, c01, c02, c11, c12, c22 = (triu[..., i] for i in range(6))
    return jnp.stack(
        [
            jnp.stack([c00, c01, c02], axis=-1),
            jnp.stack([c01, c11, c12], axis=-1),
            jnp.stack([c02, c12, c22], axis=-1),
        ],
        axis=-2,
    )


# ---------------------------------------------------------------------------
# 2. Spherical Harmonics (Degrees 0..4, Sloan JCGT 2013)
# ---------------------------------------------------------------------------


def _eval_sh_bases(degree: int, dirs: Array) -> Array:
    """Evaluate real SH basis functions up to `degree` (0..4) for unit dirs [..., 3]."""
    x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    bases = [jnp.full_like(x, SH_C0)]
    if degree >= 1:
        a = -0.48860251190292
        bases.extend([a * y, -a * z, a * x])
    if degree >= 2:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        bases.extend(
            [
                1.092548430592079 * xy,
                -1.092548430592079 * yz,
                0.9461746957575601 * zz - 0.3153915652525201,
                -1.092548430592079 * xz,
                0.5462742152960395 * (xx - yy),
            ]
        )
    if degree >= 3:
        c1 = xx - yy
        s1 = 2.0 * xy
        c2 = x * c1 - y * s1
        s2 = x * s1 + y * c1
        bases.extend(
            [
                -0.5900435899266435 * s2,
                1.445305721320277 * z * s1,
                (-2.285228997322329 * zz + 0.4570457994644658) * y,
                z * (1.865881662950577 * zz - 1.119528997770346),
                (-2.285228997322329 * zz + 0.4570457994644658) * x,
                1.445305721320277 * z * c1,
                -0.5900435899266435 * c2,
            ]
        )
    if degree >= 4:
        c3 = x * c2 - y * s2
        s3 = x * s2 + y * c2
        bases.extend(
            [
                0.6258357354491763 * s3,
                -1.770130769779931 * z * s2,
                (3.31161143515146 * zz - 0.47308734787878) * s1,
                z * (-4.683325804901025 * zz + 2.007139630671868) * y,
                1.984313483298443 * zz * (1.865881662950577 * zz - 1.119528997770346)
                - 1.006230589874905 * (0.9461746957575601 * zz - 0.3153915652525201),
                z * (-4.683325804901025 * zz + 2.007139630671868) * x,
                (3.31161143515146 * zz - 0.47308734787878) * c1,
                -1.770130769779931 * z * c2,
                0.6258357354491763 * c3,
            ]
        )
    return jnp.stack(bases, axis=-1)


def _sh_view_dirs(
    means: Array,
    viewmats: Array,
    viewmats_rs: Array | None = None,
    batch_ids: Array | None = None,
    camera_ids: Array | None = None,
    gaussian_ids: Array | None = None,
) -> Array:
    """Compute normalized view directions mu_w + R^T t (matching gsplat)."""
    # Camera offset o_cam = R^T t, so viewdir = mu_w - (-R^T t) = mu_w + R^T t
    p = jax.lax.Precision.HIGHEST
    R0 = viewmats[..., :3, :3]
    t0 = viewmats[..., :3, 3]
    o_cam = jnp.einsum("...ji,...j->...i", R0, t0, precision=p)  # [..., C, 3]
    if viewmats_rs is not None:
        R1 = viewmats_rs[..., :3, :3]
        t1 = viewmats_rs[..., :3, 3]
        o_cam1 = jnp.einsum("...ji,...j->...i", R1, t1, precision=p)
        o_cam = 0.5 * (o_cam + o_cam1)

    if gaussian_ids is not None:
        # Packed mode: means [..., N, 3] flattened over batch dims
        B = int(math.prod(means.shape[:-2])) if means.ndim > 2 else 1
        N = means.shape[-2]
        C = viewmats.shape[-3]
        means_flat = means.reshape(B, N, 3)
        o_cam_flat = o_cam.reshape(B, C, 3)
        b_idx = jnp.zeros_like(gaussian_ids) if batch_ids is None else batch_ids
        c_idx = jnp.zeros_like(gaussian_ids) if camera_ids is None else camera_ids
        dirs = means_flat[b_idx, gaussian_ids] + o_cam_flat[b_idx, c_idx]
    else:
        # Dense mode: [..., C, N, 3]
        dirs = means[..., None, :, :] + o_cam[..., :, None, :]
    return _safe_normalize(dirs)


def _spherical_harmonics(
    degrees_to_use: int,
    means: Array,
    viewmats: Array,
    coeffs: Array,
    masks: Array | None = None,
    batch_ids: Array | None = None,
    camera_ids: Array | None = None,
    gaussian_ids: Array | None = None,
    viewmats_rs: Array | None = None,
) -> Array:
    """Evaluate spherical harmonics from camera poses and Gaussian means."""
    if not 0 <= degrees_to_use <= 4:
        raise ValueError(f"degrees_to_use must be in [0, 4], got {degrees_to_use}")
    num_bases = (degrees_to_use + 1) ** 2
    if coeffs.shape[-2] < num_bases:
        raise ValueError(
            f"coeffs needs at least {num_bases} bases for degree {degrees_to_use}, "
            f"got {coeffs.shape[-2]}"
        )
    dirs = _sh_view_dirs(means, viewmats, viewmats_rs, batch_ids, camera_ids, gaussian_ids)
    bases = _eval_sh_bases(degrees_to_use, dirs)  # [..., C, N, K] or [nnz, K]
    c_used = coeffs[..., :num_bases, :].astype(means.dtype)
    p = jax.lax.Precision.HIGHEST
    if gaussian_ids is not None:
        # Packed: bases [nnz, K], c_used [nnz, K, D]
        out = jnp.einsum("nk,nkd->nd", bases, c_used, precision=p)
    else:
        # Dense: bases [..., C, N, K], c_used [..., N, K, D] or [N, K, D]
        if c_used.ndim == 3 and bases.ndim >= 4:
            # Broadcast [N, K, D] over [..., C]
            out = jnp.einsum("...cnk,nkd->...cnd", bases, c_used, precision=p)
        elif c_used.ndim == bases.ndim:
            # c_used [..., N, K, D] -> broadcast over C
            out = jnp.einsum("...cnk,...nkd->...cnd", bases, c_used, precision=p)
        else:
            out = jnp.einsum("...cnk,...cnkd->...cnd", bases, c_used, precision=p)
    if masks is not None:
        out = jnp.where(masks[..., None], out, 0.0)
    return out.astype(means.dtype)


def _spherical_harmonics_l0(sh0: Array) -> Array:
    """Evaluate degree-0 SH: sh0 [N, 1, D] -> [N, D] float32."""
    return sh0[..., 0, :].astype(jnp.float32) * SH_C0


def _spherical_harmonics_l1_plus(
    degrees_to_use: int,
    means: Array,
    viewmats: Array,
    shN: Array,
    masks: Array | None = None,
    batch_ids: Array | None = None,
    camera_ids: Array | None = None,
    gaussian_ids: Array | None = None,
    viewmats_rs: Array | None = None,
) -> Array:
    """Evaluate SH degrees 1..degrees_to_use using shN [..., K-1, D]."""
    if degrees_to_use <= 0:
        if gaussian_ids is not None:
            return jnp.zeros((gaussian_ids.shape[0], shN.shape[-1]), dtype=means.dtype)
        batch = means.shape[:-2]
        C = viewmats.shape[-3]
        N = means.shape[-2]
        return jnp.zeros((*batch, C, N, shN.shape[-1]), dtype=means.dtype)
    num_bases_l1 = (degrees_to_use + 1) ** 2 - 1
    dirs = _sh_view_dirs(means, viewmats, viewmats_rs, batch_ids, camera_ids, gaussian_ids)
    bases = _eval_sh_bases(degrees_to_use, dirs)[..., 1 : 1 + num_bases_l1]
    c_used = shN[..., :num_bases_l1, :].astype(means.dtype)
    p = jax.lax.Precision.HIGHEST
    if gaussian_ids is not None:
        out = jnp.einsum("nk,nkd->nd", bases, c_used, precision=p)
    else:
        if c_used.ndim == 3 and bases.ndim >= 4:
            out = jnp.einsum("...cnk,nkd->...cnd", bases, c_used, precision=p)
        elif c_used.ndim == bases.ndim:
            out = jnp.einsum("...cnk,...nkd->...cnd", bases, c_used, precision=p)
        else:
            out = jnp.einsum("...cnk,...cnkd->...cnd", bases, c_used, precision=p)
    if masks is not None:
        out = jnp.where(masks[..., None], out, 0.0)
    return out.astype(means.dtype)


# ---------------------------------------------------------------------------
# 3. 3DGS EWA Projection
# ---------------------------------------------------------------------------


def _proj(
    means: Array,  # [..., C, N, 3] in camera space
    covars: Array,  # [..., C, N, 3, 3] in camera space
    Ks: Array,  # [..., C, 3, 3]
    width: int,
    height: int,
    camera_model: str = "pinhole",
) -> tuple[Array, Array]:
    """EWA 3D-to-2D projection for pinhole, ortho, and fisheye cameras."""
    tx, ty, tz = means[..., 0], means[..., 1], means[..., 2]
    fx = Ks[..., 0, 0][..., None]
    fy = Ks[..., 1, 1][..., None]
    cx = Ks[..., 0, 2][..., None]
    cy = Ks[..., 1, 2][..., None]
    zeros = jnp.zeros_like(tz)

    if camera_model == "pinhole":
        tan_fovx = 0.5 * width / fx
        tan_fovy = 0.5 * height / fy
        lim_x_pos = (width - cx) / fx + 0.3 * tan_fovx
        lim_x_neg = cx / fx + 0.3 * tan_fovx
        lim_y_pos = (height - cy) / fy + 0.3 * tan_fovy
        lim_y_neg = cy / fy + 0.3 * tan_fovy
        safe_tz = jnp.where(jnp.abs(tz) > 1e-8, tz, 1.0)
        tx_clamped = tz * jnp.clip(tx / safe_tz, -lim_x_neg, lim_x_pos)
        ty_clamped = tz * jnp.clip(ty / safe_tz, -lim_y_neg, lim_y_pos)
        rz = 1.0 / safe_tz
        rz2 = rz * rz
        J = jnp.stack(
            [
                jnp.stack([fx * rz, zeros, -fx * tx_clamped * rz2], axis=-1),
                jnp.stack([zeros, fy * rz, -fy * ty_clamped * rz2], axis=-1),
            ],
            axis=-2,
        )
        means2d = jnp.stack([fx * tx * rz + cx, fy * ty * rz + cy], axis=-1)
    elif camera_model == "ortho":
        J = jnp.stack(
            [
                jnp.stack([fx + zeros, zeros, zeros], axis=-1),
                jnp.stack([zeros, fy + zeros, zeros], axis=-1),
            ],
            axis=-2,
        )
        means2d = jnp.stack([fx * tx + cx, fy * ty + cy], axis=-1)
    elif camera_model == "fisheye":
        eps = 1e-7
        x2 = tx * tx + eps
        y2 = ty * ty
        xy = tx * ty
        rho2 = x2 + y2
        r_xy = jnp.sqrt(rho2)
        theta = jnp.arctan2(r_xy, tz + eps)
        means2d = jnp.stack([tx * fx * theta / r_xy + cx, ty * fy * theta / r_xy + cy], axis=-1)
        tau = 1.0 / (rho2 + tz * tz)
        a = tz * tau / rho2
        b = jnp.arctan2(r_xy, tz) / (r_xy * rho2)
        J = jnp.stack(
            [
                jnp.stack([fx * (x2 * a + y2 * b), fx * xy * (a - b), -fx * tx * tau], axis=-1),
                jnp.stack([fy * xy * (a - b), fy * (y2 * a + x2 * b), -fy * ty * tau], axis=-1),
            ],
            axis=-2,
        )
    else:
        raise ValueError(f"Unsupported camera_model for _proj: {camera_model!r}")

    covars2d = jnp.einsum(
        "...ij,...jk,...lk->...il", J, covars, J, precision=jax.lax.Precision.HIGHEST
    )
    return means2d, covars2d


def _fully_fused_projection(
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
    packed: bool = False,
    sparse_grad: bool = False,
    calc_compensations: bool = False,
    camera_model: str = "pinhole",
    opacities: Array | None = None,
):
    """Differentiable 3DGS EWA projection (dense or packed)."""
    del sparse_grad
    if covars is None:
        if quats is None or scales is None:
            raise ValueError("Provide either covars or (quats, scales)")
        covars_3x3, _ = _quat_scale_to_covar_preci(
            quats, scales, compute_covar=True, compute_preci=False, triu=False
        )
    else:
        covars_3x3 = _triu_to_full_3x3(covars) if covars.shape[-1] == 6 else covars

    means_c, covars_c = _world_to_cam(means, covars_3x3, viewmats)
    means2d, covars2d = _proj(means_c, covars_c, Ks, width, height, camera_model=camera_model)

    det_orig = covars2d[..., 0, 0] * covars2d[..., 1, 1] - covars2d[..., 0, 1] * covars2d[..., 1, 0]
    c00 = covars2d[..., 0, 0] + eps2d
    c01 = 0.5 * (covars2d[..., 0, 1] + covars2d[..., 1, 0])
    c11 = covars2d[..., 1, 1] + eps2d
    det_blur = c00 * c11 - c01 * c01

    valid_det = det_blur > 0.0
    safe_det = jnp.where(valid_det, det_blur, 1.0)
    inv_det = jnp.where(valid_det, 1.0 / safe_det, 0.0)
    conics = jnp.stack([c11 * inv_det, -c01 * inv_det, c00 * inv_det], axis=-1)

    compensations = None
    if calc_compensations:
        ratio = jnp.where(valid_det, det_orig / safe_det, 0.0)
        compensations = jnp.sqrt(jnp.maximum(MIN_COMPENSATION * MIN_COMPENSATION, ratio))

    depths = means_c[..., 2]
    valid = valid_det & (depths >= near_plane) & (depths <= far_plane)

    extend = jnp.full_like(depths, GAUSSIAN_EXTEND)
    if opacities is not None:
        opac = jnp.broadcast_to(opacities[..., None, :], depths.shape)
        if compensations is not None:
            opac = opac * compensations
        valid = valid & (opac >= ALPHA_THRESHOLD)
        safe_opac = jnp.maximum(opac, ALPHA_THRESHOLD)
        extend = jnp.minimum(GAUSSIAN_EXTEND, jnp.sqrt(2.0 * jnp.log(safe_opac / ALPHA_THRESHOLD)))

    rx = jnp.ceil(extend * jnp.sqrt(jnp.maximum(c00, 0.0)))
    ry = jnp.ceil(extend * jnp.sqrt(jnp.maximum(c11, 0.0)))
    valid = (
        valid
        & ~((rx <= radius_clip) & (ry <= radius_clip))
        & (means2d[..., 0] + rx > 0.0)
        & (means2d[..., 0] - rx < float(width))
        & (means2d[..., 1] + ry > 0.0)
        & (means2d[..., 1] - ry < float(height))
    )

    radii = jnp.where(valid[..., None], jnp.stack([rx, ry], axis=-1), 0.0).astype(jnp.int32)
    means2d = jnp.where(valid[..., None], means2d, 0.0)
    depths = jnp.where(valid, depths, 0.0)
    conics = jnp.where(valid[..., None], conics, 0.0)
    if compensations is not None:
        compensations = jnp.where(valid, compensations, 0.0)

    if not packed:
        return radii, means2d, depths, conics, compensations

    # Pack visible entries along flattened (B, C, N)
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    C = viewmats.shape[-3]
    N = means.shape[-2]
    valid_3d = valid.reshape(B, C, N)
    b_idx, c_idx, g_idx = jnp.where(valid_3d)
    b_idx = b_idx.astype(jnp.int32)
    c_idx = c_idx.astype(jnp.int32)
    g_idx = g_idx.astype(jnp.int32)
    counts_per_img = jnp.sum(valid_3d.reshape(B * C, N), axis=-1, dtype=jnp.int32)
    indptr = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), jnp.cumsum(counts_per_img)])
    radii_p = radii.reshape(B, C, N, 2)[b_idx, c_idx, g_idx]
    means2d_p = means2d.reshape(B, C, N, 2)[b_idx, c_idx, g_idx]
    depths_p = depths.reshape(B, C, N)[b_idx, c_idx, g_idx]
    conics_p = conics.reshape(B, C, N, 3)[b_idx, c_idx, g_idx]
    comps_p = (
        compensations.reshape(B, C, N)[b_idx, c_idx, g_idx] if compensations is not None else None
    )
    return b_idx, c_idx, g_idx, indptr, radii_p, means2d_p, depths_p, conics_p, comps_p


# ---------------------------------------------------------------------------
# 4. Tile Intersection (AABB + AccuTile/SNUGBOX) & Offset Encoding
# ---------------------------------------------------------------------------


def _accutile_hit_jax(
    mx: Array,
    my: Array,
    c0: Array,
    c1: Array,
    c2: Array,
    opa: Array,
    tx: Array,
    ty: Array,
    tile_size: int,
) -> Array:
    """Exact vectorized convex-quadratic minimum over tile rectangle ``[x0, x1] x [y0, y1]``."""
    x0 = tx.astype(jnp.float32) * float(tile_size) + 0.5
    x1 = (tx + 1).astype(jnp.float32) * float(tile_size) - 0.5
    y0 = ty.astype(jnp.float32) * float(tile_size) + 0.5
    y1 = (ty + 1).astype(jnp.float32) * float(tile_size) - 0.5

    def _eval_q(px: Array, py: Array) -> Array:
        dx = px - mx
        dy = py - my
        return 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy

    # 1. Clamped center (0 if center lies inside tile)
    q_c = _eval_q(jnp.clip(mx, x0, x1), jnp.clip(my, y0, y1))
    # 2. Horizontal edges y = y0, y1
    safe_c0 = jnp.where(jnp.abs(c0) > 1e-12, c0, 1.0)
    x_y0 = jnp.clip(mx - (c1 / safe_c0) * (y0 - my), x0, x1)
    x_y1 = jnp.clip(mx - (c1 / safe_c0) * (y1 - my), x0, x1)
    q_h = jnp.minimum(_eval_q(x_y0, y0), _eval_q(x_y1, y1))
    # 3. Vertical edges x = x0, x1
    safe_c2 = jnp.where(jnp.abs(c2) > 1e-12, c2, 1.0)
    y_x0 = jnp.clip(my - (c1 / safe_c2) * (x0 - mx), y0, y1)
    y_x1 = jnp.clip(my - (c1 / safe_c2) * (x1 - mx), y0, y1)
    q_v = jnp.minimum(_eval_q(x0, y_x0), _eval_q(x1, y_x1))

    min_sigma = jnp.minimum(q_c, jnp.minimum(q_h, q_v))
    thresh = jnp.log(jnp.maximum(opa, 1e-12) / ALPHA_THRESHOLD)
    return (opa >= ALPHA_THRESHOLD) & (c0 > 0.0) & (c2 > 0.0) & (min_sigma <= thresh + 1e-5)


def _isect_tiles(
    means2d: Array,
    radii: Array,
    depths: Array,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    sort: bool = True,
    segmented: bool = False,
    packed: bool = False,
    n_images: int | None = None,
    image_ids: Array | None = None,
    gaussian_ids: Array | None = None,
    conics: Array | None = None,
    opacities: Array | None = None,
    *,
    max_isects: int | None = None,
) -> tuple[Array, Array, Array]:
    """Pure-JAX vectorized tile intersection (JIT/pmap-compatible, GPU+CPU, zero host NumPy)."""
    del segmented
    x64 = bool(jax.config.jax_enable_x64)
    key_dtype = jnp.int64 if x64 else jnp.uint32
    orig_shape = depths.shape

    if packed:
        if n_images is None or image_ids is None or gaussian_ids is None:
            raise ValueError("packed=True requires n_images, image_ids, and gaussian_ids")
        m_entries = int(depths.shape[0])
        m2d = jnp.asarray(means2d, dtype=jnp.float32).reshape(m_entries, 2)
        rad = jnp.asarray(radii, dtype=jnp.int32).reshape(m_entries, 2)
        dep = jnp.asarray(depths, dtype=jnp.float32).reshape(m_entries)
        img_ids = jnp.asarray(image_ids, dtype=jnp.uint32).reshape(m_entries)
    else:
        n_gauss = int(depths.shape[-1])
        n_imgs = int(math.prod(depths.shape[:-1])) if depths.ndim > 1 else 1
        m_entries = n_imgs * n_gauss
        m2d = jnp.asarray(means2d, dtype=jnp.float32).reshape(m_entries, 2)
        rad = jnp.asarray(radii, dtype=jnp.int32).reshape(m_entries, 2)
        dep = jnp.asarray(depths, dtype=jnp.float32).reshape(m_entries)
        img_ids = jnp.repeat(jnp.arange(n_imgs, dtype=jnp.uint32), n_gauss)

    if m_entries == 0:
        return (
            jnp.zeros(orig_shape, dtype=jnp.int32),
            jnp.zeros((0,), dtype=key_dtype),
            jnp.zeros((0,), dtype=jnp.int32),
        )

    use_accutile = conics is not None and opacities is not None
    num_tiles = tile_width * tile_height
    tile_n_bits = bits_for_count(num_tiles)
    depth_u32 = jax.lax.bitcast_convert_type(dep, jnp.uint32)

    valid = (rad[:, 0] > 0) & (rad[:, 1] > 0)
    rf = rad.astype(jnp.float32)
    tx_min = jnp.clip(
        jnp.floor((m2d[:, 0] - rf[:, 0]) / float(tile_size)).astype(jnp.int32), 0, tile_width
    )
    tx_max = jnp.clip(
        jnp.ceil((m2d[:, 0] + rf[:, 0]) / float(tile_size)).astype(jnp.int32), 0, tile_width
    )
    ty_min = jnp.clip(
        jnp.floor((m2d[:, 1] - rf[:, 1]) / float(tile_size)).astype(jnp.int32), 0, tile_height
    )
    ty_max = jnp.clip(
        jnp.ceil((m2d[:, 1] + rf[:, 1]) / float(tile_size)).astype(jnp.int32), 0, tile_height
    )
    w_tiles = jnp.maximum(tx_max - tx_min, 0)
    h_tiles = jnp.maximum(ty_max - ty_min, 0)
    aabb_counts = jnp.where(valid, w_tiles * h_tiles, 0)
    cum = jnp.cumsum(aabb_counts, dtype=jnp.int32)
    starts = cum - aabb_counts

    is_traced = isinstance(cum, jax.core.Tracer)
    is_padded = max_isects is not None or is_traced
    if max_isects is not None:
        alloc = int(max_isects)
    elif is_traced:
        alloc = min(m_entries * num_tiles, max(m_entries * 64, 4096))
    else:
        total = int(cum[-1])
        if total == 0:
            return (
                aabb_counts.reshape(orig_shape),
                jnp.zeros((0,), dtype=key_dtype),
                jnp.zeros((0,), dtype=jnp.int32),
            )
        alloc = total

    slots = jnp.arange(alloc, dtype=jnp.int32)
    g_idx = jnp.searchsorted(cum, slots, side="right")
    in_bounds = g_idx < m_entries
    safe_g = jnp.minimum(g_idx, m_entries - 1)
    local = slots - starts[safe_g]
    wt = jnp.maximum(w_tiles[safe_g], 1)
    ty = ty_min[safe_g] + local // wt
    tx = tx_min[safe_g] + local % wt
    tid = (ty * tile_width + tx).astype(jnp.uint32)

    if use_accutile:
        con = jnp.asarray(conics, dtype=jnp.float32).reshape(m_entries, 3)
        opa = jnp.asarray(opacities, dtype=jnp.float32).reshape(m_entries)
        hit = in_bounds & _accutile_hit_jax(
            m2d[safe_g, 0],
            m2d[safe_g, 1],
            con[safe_g, 0],
            con[safe_g, 1],
            con[safe_g, 2],
            opa[safe_g],
            tx,
            ty,
            tile_size,
        )
        tiles_per_gauss = (
            jnp.zeros((m_entries,), dtype=jnp.int32).at[safe_g].add(hit.astype(jnp.int32))
        )
    else:
        hit = in_bounds
        tiles_per_gauss = aabb_counts

    tile_keys = jnp.where(
        hit,
        (img_ids[safe_g] << jnp.uint32(tile_n_bits)) | tid,
        jnp.uint32(0xFFFFFFFF),
    )
    depth_keys = jnp.where(hit, depth_u32[safe_g], jnp.uint32(0xFFFFFFFF))
    flatten_ids = jnp.where(hit, safe_g, jnp.int32(-1))

    if not is_padded and use_accutile:
        # Compact exact AccuTile intersections when running eagerly
        keep = jnp.flatnonzero(hit)
        tile_keys = tile_keys[keep]
        depth_keys = depth_keys[keep]
        flatten_ids = flatten_ids[keep]

    if sort and int(tile_keys.shape[0]) > 0:
        tile_keys, depth_keys, flatten_ids = jax.lax.sort(
            (tile_keys, depth_keys, flatten_ids), num_keys=2, is_stable=True
        )
    if x64:
        isect_out = (tile_keys.astype(jnp.int64) << jnp.int64(32)) | depth_keys.astype(jnp.int64)
    else:
        isect_out = tile_keys
    return tiles_per_gauss.reshape(orig_shape), isect_out, flatten_ids


def _isect_offset_encode(
    isect_ids: Array,
    n_images: int,
    tile_width: int,
    tile_height: int,
) -> Array:
    """Compute exclusive start offset per (image, ty, tx) tile -> [n_images, TH, TW]."""
    num_tiles = tile_width * tile_height
    tile_n_bits = bits_for_count(num_tiles)
    if isect_ids.dtype in (jnp.int64, jnp.uint64):
        tile_keys_present = jnp.right_shift(isect_ids.astype(jnp.uint64), jnp.uint64(32))
        img_idx = jnp.arange(n_images, dtype=jnp.uint64)[:, None]
        tile_idx = jnp.arange(num_tiles, dtype=jnp.uint64)[None, :]
        query_keys = ((img_idx << jnp.uint64(tile_n_bits)) | tile_idx).reshape(-1)
    else:
        tile_keys_present = isect_ids.astype(jnp.uint32)
        img_idx = jnp.arange(n_images, dtype=jnp.uint32)[:, None]
        tile_idx = jnp.arange(num_tiles, dtype=jnp.uint32)[None, :]
        query_keys = ((img_idx << jnp.uint32(tile_n_bits)) | tile_idx).reshape(-1)
    out_dtype = jnp.int64 if jax.config.jax_enable_x64 else jnp.int32
    offsets = jnp.searchsorted(tile_keys_present, query_keys, side="left").astype(out_dtype)
    return offsets.reshape(n_images, tile_height, tile_width)


# ---------------------------------------------------------------------------
# 5. Sparse Tile Layout & Sparse Tile Intersection (Pure JAX, GPU+CPU)
# ---------------------------------------------------------------------------


def _build_sparse_tile_layout(
    pixels: Array,
    image_ids: Array,
    n_images: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
) -> tuple[Array, Array, Array, Array, Array]:
    """Pure-JAX active-tile bitmasks and pixel ordering for sparse rasterization."""
    pix = jnp.asarray(pixels, dtype=jnp.int32)  # [P, 2] (row, col)
    img = jnp.asarray(image_ids, dtype=jnp.int32).reshape(-1)
    P = int(pix.shape[0])
    use_u64 = bool(jax.config.jax_enable_x64)
    word_bits = 64 if use_u64 else 32
    jnp_mask_dtype = jnp.uint64 if use_u64 else jnp.uint32
    n_words = (tile_size * tile_size + word_bits - 1) // word_bits
    total_tiles = n_images * tile_height * tile_width

    if P == 0:
        return (
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.zeros((n_images, tile_height, tile_width), dtype=jnp.bool_),
            jnp.zeros((0, n_words), dtype=jnp_mask_dtype),
            jnp.zeros((1,), dtype=jnp.int32),
            jnp.zeros((0,), dtype=jnp.int32),
        )

    rows = pix[:, 0]
    cols = pix[:, 1]
    ty = rows // tile_size
    tx = cols // tile_size
    tile_id = img * (tile_height * tile_width) + ty * tile_width + tx
    pit = (rows % tile_size) * tile_size + (cols % tile_size)
    sorted_tids, sorted_pits, pixel_map = jax.lax.sort(
        (tile_id.astype(jnp.uint32), pit.astype(jnp.uint32), jnp.arange(P, dtype=jnp.int32)),
        num_keys=2,
        is_stable=True,
    )
    sorted_tids_i32 = sorted_tids.astype(jnp.int32)
    sorted_pits_i32 = sorted_pits.astype(jnp.int32)

    active_tile_mask = (
        jnp.zeros((total_tiles,), dtype=jnp.bool_)
        .at[sorted_tids_i32]
        .set(True)
        .reshape(n_images, tile_height, tile_width)
    )
    is_new_tile = jnp.concatenate([jnp.array([True]), sorted_tids_i32[1:] != sorted_tids_i32[:-1]])
    t_idx_per_pix = jnp.cumsum(is_new_tile.astype(jnp.int32)) - 1
    if isinstance(active_tile_mask, jax.core.Tracer):
        max_at = min(P, total_tiles)
        active_tiles = jnp.flatnonzero(
            active_tile_mask.reshape(-1), size=max_at, fill_value=-1
        ).astype(jnp.int32)
    else:
        active_tiles = jnp.flatnonzero(active_tile_mask.reshape(-1)).astype(jnp.int32)
    at = int(active_tiles.shape[0])

    counts = jnp.zeros((at,), dtype=jnp.int32).at[t_idx_per_pix].add(1)
    tile_pixel_cumsum = jnp.cumsum(counts, dtype=jnp.int32)

    bit_grid = (
        jnp.zeros((at, n_words * word_bits), dtype=jnp.bool_)
        .at[t_idx_per_pix, sorted_pits_i32]
        .set(True)
        .reshape(at, n_words, word_bits)
    )
    shifts = jnp.arange(word_bits, dtype=jnp_mask_dtype)
    tile_pixel_mask = jnp.sum(
        jnp.left_shift(bit_grid.astype(jnp_mask_dtype), shifts[None, None, :]),
        axis=-1,
        dtype=jnp_mask_dtype,
    )
    return active_tiles, active_tile_mask, tile_pixel_mask, tile_pixel_cumsum, pixel_map


def _isect_tiles_sparse(
    means2d: Array,
    radii: Array,
    depths: Array,
    tile_mask: Array,
    active_tiles: Array,
    n_images: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    image_ids: Array | None = None,
    *,
    max_isects: int | None = None,
) -> tuple[Array, Array]:
    """Pure-JAX tile intersection restricted to active tiles -> (tile_offsets [AT+1], flatten_ids)."""
    del tile_mask
    packed = image_ids is not None
    if packed:
        g_ids = jnp.arange(depths.shape[0], dtype=jnp.int32)
        _, isect_ids, flatten_ids = _isect_tiles(
            means2d,
            radii,
            depths,
            tile_size,
            tile_width,
            tile_height,
            sort=True,
            packed=True,
            n_images=n_images,
            image_ids=image_ids,
            gaussian_ids=g_ids,
            max_isects=max_isects,
        )
    else:
        _, isect_ids, flatten_ids = _isect_tiles(
            means2d,
            radii,
            depths,
            tile_size,
            tile_width,
            tile_height,
            sort=True,
            packed=False,
            max_isects=max_isects,
        )

    at = int(active_tiles.shape[0])
    n_isects = int(flatten_ids.shape[0])
    if at == 0 or n_isects == 0:
        return jnp.zeros((at + 1,), dtype=jnp.int32), jnp.zeros((0,), dtype=jnp.int32)

    offsets_dense = (
        _isect_offset_encode(isect_ids, n_images, tile_width, tile_height)
        .astype(jnp.int32)
        .reshape(-1)
    )
    total_tiles = int(offsets_dense.shape[0])
    # Effective end of valid (non-padded) entries
    n_valid = jnp.sum((flatten_ids >= 0).astype(jnp.int32))
    at_i32 = jnp.asarray(active_tiles, dtype=jnp.int32)
    valid_at = at_i32 >= 0
    safe_at = jnp.where(valid_at, at_i32, 0)
    starts_dense = offsets_dense[safe_at]
    next_tids = jnp.minimum(safe_at + 1, total_tiles - 1)
    ends_dense = jnp.where(safe_at + 1 < total_tiles, offsets_dense[next_tids], n_valid)
    counts = jnp.where(valid_at, jnp.maximum(ends_dense - starts_dense, 0), 0)
    cum = jnp.cumsum(counts, dtype=jnp.int32)
    sparse_offsets = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), cum])

    is_traced = isinstance(cum, jax.core.Tracer)
    if max_isects is not None:
        alloc = int(max_isects)
    elif is_traced:
        alloc = n_isects
    else:
        total_out = int(cum[-1])
        if total_out == 0:
            return sparse_offsets, jnp.zeros((0,), dtype=jnp.int32)
        alloc = total_out

    slots = jnp.arange(alloc, dtype=jnp.int32)
    t_idx = jnp.searchsorted(cum, slots, side="right")
    in_b = t_idx < at
    safe_t = jnp.minimum(t_idx, at - 1)
    src_idx = jnp.minimum(starts_dense[safe_t] + (slots - sparse_offsets[safe_t]), n_isects - 1)
    out_flat = jnp.where(in_b, flatten_ids[src_idx], jnp.int32(-1))
    return sparse_offsets, out_flat


# ---------------------------------------------------------------------------
# 6. 3DGS Rasterization (Pure JAX Forward + Exact Custom VJP with absgrad)
# ---------------------------------------------------------------------------


def _rasterize_3dgs_fwd_core(
    means2d: Array,  # [M, 2]
    conics: Array,  # [M, 3]
    colors: Array,  # [M, D]
    opacities: Array,  # [M]
    isect_offsets: Array,  # [I, TH, TW] int64
    flatten_ids: Array,  # [n_isects] int32
    backgrounds: Array | None,  # [I, D] or None
    masks: Array | None,  # [I, TH, TW] bool or None
    image_width: int,
    image_height: int,
    tile_size: int,
) -> tuple[Array, Array, Array, Array]:
    """Forward 3DGS alpha compositing returning (rgb [I,H,W,D], alpha [I,H,W,1], final_T, last_id)."""
    n_imgs, TH, TW = isect_offsets.shape
    D = colors.shape[-1]
    dtype = colors.dtype
    n_isects = flatten_ids.shape[0]

    offsets_flat = isect_offsets.reshape(n_imgs * TH * TW)
    ends_flat = jnp.concatenate([offsets_flat[1:], jnp.array([n_isects], dtype=jnp.int32)])

    # Safe sentinel entry for empty flatten_ids
    safe_m2d = jnp.concatenate([means2d, jnp.zeros((1, 2), dtype=dtype)], axis=0)
    safe_con = jnp.concatenate([conics, jnp.zeros((1, 3), dtype=dtype)], axis=0)
    safe_col = jnp.concatenate([colors, jnp.zeros((1, D), dtype=dtype)], axis=0)
    safe_opa = jnp.concatenate([opacities, jnp.zeros((1,), dtype=dtype)], axis=0)
    safe_fids = jnp.concatenate([flatten_ids, jnp.array([means2d.shape[0]], dtype=jnp.int32)])

    def render_pixel(img_id, py, px):
        ty = py // tile_size
        tx = px // tile_size
        tile_idx = img_id * (TH * TW) + ty * TW + tx
        tile_enabled = True if masks is None else masks[img_id, ty, tx]
        start = offsets_flat[tile_idx]
        end = jnp.where(tile_enabled, ends_flat[tile_idx], start)
        px_f = px.astype(dtype) + 0.5
        py_f = py.astype(dtype) + 0.5

        def cond_fn(carry):
            idx, _, T, _ = carry
            return (idx < end) & (T > TRANSMITTANCE_THRESHOLD)

        def body_fn(carry):
            idx, pix_out, T, last_id = carry
            raw_g = safe_fids[idx]
            is_pad = raw_g < 0
            g = jnp.where(is_pad, means2d.shape[0], raw_g)
            dx = safe_m2d[g, 0] - px_f
            dy = safe_m2d[g, 1] - py_f
            c0, c1, c2 = safe_con[g, 0], safe_con[g, 1], safe_con[g, 2]
            sigma = 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
            vis = jnp.exp(-jnp.maximum(sigma, 0.0))
            alpha = jnp.minimum(MAX_ALPHA, safe_opa[g] * vis)
            valid = (~is_pad) & (sigma >= 0.0) & (alpha >= ALPHA_THRESHOLD)
            next_T = T * (1.0 - alpha)
            stop = is_pad | (valid & (next_T <= TRANSMITTANCE_THRESHOLD))
            take = valid & (~stop)
            fac = jnp.where(take, alpha * T, 0.0)
            pix_out = pix_out + fac * safe_col[g]
            out_T = jnp.where(take, next_T, T)
            out_last = jnp.where(take, idx, last_id)
            next_idx = jnp.where(stop, end, idx + 1)
            return next_idx, pix_out, out_T, out_last

        init = (
            start,
            jnp.zeros((D,), dtype=dtype),
            jnp.asarray(1.0, dtype=dtype),
            jnp.asarray(-1, dtype=jnp.int32),
        )
        _, pix_out, final_T, last_id = jax.lax.while_loop(cond_fn, body_fn, init)
        if backgrounds is not None:
            pix_out = pix_out + final_T * backgrounds[img_id]
        return pix_out, 1.0 - final_T, final_T, last_id

    img_ids = jnp.arange(n_imgs, dtype=jnp.int32)
    ys = jnp.arange(image_height, dtype=jnp.int32)
    xs = jnp.arange(image_width, dtype=jnp.int32)

    render_row = jax.vmap(render_pixel, in_axes=(None, None, 0))
    render_img = jax.vmap(render_row, in_axes=(None, 0, None))
    render_all = jax.vmap(render_img, in_axes=(0, None, None))
    rgb, alpha, final_T, last_id = render_all(img_ids, ys, xs)
    return rgb, alpha[..., None], final_T, last_id


def _rasterize_3dgs_bwd_core(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None,
    masks: Array | None,
    final_T: Array,
    last_id: Array,
    v_rgb: Array,
    v_alpha: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    compute_absgrad: bool,
):
    """Exact reverse-order gsplat 3DGS backward returning gradients + optional absgrad."""
    n_imgs, TH, TW = isect_offsets.shape
    M = means2d.shape[0]
    D = colors.shape[-1]
    dtype = colors.dtype

    safe_m2d = jnp.concatenate([means2d, jnp.zeros((1, 2), dtype=dtype)], axis=0)
    safe_con = jnp.concatenate([conics, jnp.zeros((1, 3), dtype=dtype)], axis=0)
    safe_col = jnp.concatenate([colors, jnp.zeros((1, D), dtype=dtype)], axis=0)
    safe_opa = jnp.concatenate([opacities, jnp.zeros((1,), dtype=dtype)], axis=0)

    # Accumulate per-pixel gradients across pixels via sequential scan over tile intersections
    # or vectorized per-pixel loops + scatter-add.
    # For clean exactness & O(1) memory, run per-pixel backward via scan over flattened pixels,
    # or vmap over pixels with max_k steps per pixel? Wait: we cannot scatter-add inside vmap
    # without returning per-step grads; instead we loop over tiles/chunks or use tile-max k!
    # Best pure-JAX design: vmap over pixels within each tile step k up to max_tile_len!
    n_isects = flatten_ids.shape[0]
    if n_isects == 0:
        z_m2d = jnp.zeros_like(means2d)
        z_con = jnp.zeros_like(conics)
        z_col = jnp.zeros_like(colors)
        z_opa = jnp.zeros_like(opacities)
        z_bg = jnp.zeros_like(backgrounds) if backgrounds is not None else None
        z_abs = jnp.zeros_like(means2d) if compute_absgrad else None
        return z_m2d, z_con, z_col, z_opa, z_bg, z_abs

    safe_fids = jnp.concatenate([flatten_ids, jnp.array([M], dtype=jnp.int32)])

    # Compute gradients by iterating over intersections in reverse per tile using jax.lax.while_loop
    # over global step k = 0 .. max_tile_count - 1 (all pixels step in lockstep!).
    # Each step scatters into [M+1, ...] (sentinel slot M absorbs masked writes).
    tile_starts_pix = isect_offsets  # [I, TH, TW]
    ys = jnp.arange(image_height, dtype=jnp.int32)
    xs = jnp.arange(image_width, dtype=jnp.int32)
    py_grid, px_grid = jnp.meshgrid(ys, xs, indexing="ij")  # [H, W]
    ty_grid = py_grid // tile_size
    tx_grid = px_grid // tile_size
    pix_starts = tile_starts_pix[:, ty_grid, tx_grid]  # [I, H, W]
    pix_enabled = (
        jnp.ones((n_imgs, image_height, image_width), dtype=jnp.bool_)
        if masks is None
        else masks[:, ty_grid, tx_grid]
    )
    pix_last = jnp.where(pix_enabled, last_id, -1)
    # Number of remaining reverse steps for each pixel: last - start + 1 (0 if last < start)
    rem_steps = jnp.where(pix_last >= pix_starts, pix_last - pix_starts + 1, 0)
    max_steps = jnp.max(rem_steps)

    px_f = px_grid.astype(dtype)[None, :, :] + 0.5  # [1, H, W]
    py_f = py_grid.astype(dtype)[None, :, :] + 0.5  # [1, H, W]
    v_a_2d = v_alpha[..., 0]  # [I, H, W]
    if backgrounds is not None:
        v_bg = jnp.sum(final_T[..., None] * v_rgb, axis=(1, 2))  # [I, D]
        bg_dot = jnp.sum(backgrounds[:, None, None, :] * v_rgb, axis=-1)  # [I, H, W]
    else:
        v_bg = None
        bg_dot = jnp.zeros((n_imgs, image_height, image_width), dtype=dtype)

    init_carry = (
        jnp.asarray(0, dtype=jnp.int32),
        final_T,  # T [I, H, W]
        jnp.zeros((n_imgs, image_height, image_width, D), dtype=dtype),  # buf [I, H, W, D]
        jnp.zeros((M + 1, 2), dtype=dtype),  # v_m2d
        jnp.zeros((M + 1, 3), dtype=dtype),  # v_con
        jnp.zeros((M + 1, D), dtype=dtype),  # v_col
        jnp.zeros((M + 1,), dtype=dtype),  # v_opa
        jnp.zeros((M + 1, 2), dtype=dtype),  # v_abs
    )

    def cond_fn(carry):
        return carry[0] < max_steps

    def body_fn(carry):
        step, T, buf, v_m2d, v_con, v_col, v_opa, v_abs = carry
        idx = pix_last - step  # [I, H, W]
        in_range = (pix_last >= pix_starts) & (idx >= pix_starts)
        safe_idx = jnp.where(in_range, idx, n_isects)
        raw_g = safe_fids[safe_idx]
        is_pad = raw_g < 0
        g = jnp.where(is_pad, M, raw_g)  # [I, H, W], M when out of range

        dx = safe_m2d[g, 0] - px_f
        dy = safe_m2d[g, 1] - py_f
        c0 = safe_con[g, 0]
        c1 = safe_con[g, 1]
        c2 = safe_con[g, 2]
        sigma = 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
        vis = jnp.exp(-jnp.maximum(sigma, 0.0))
        opac = safe_opa[g]
        raw_alpha = opac * vis
        alpha = jnp.minimum(MAX_ALPHA, raw_alpha)
        valid = in_range & (~is_pad) & (sigma >= 0.0) & (alpha >= ALPHA_THRESHOLD)

        ra = 1.0 / jnp.maximum(MIN_ONE_MINUS_ALPHA, 1.0 - alpha)
        T_before = jnp.where(valid, T * ra, T)
        fac = jnp.where(valid, alpha * T_before, 0.0)

        col_g = safe_col[g]  # [I, H, W, D]
        g_col = fac[..., None] * v_rgb

        v_alpha_term = jnp.sum(
            (col_g * T_before[..., None] - buf * ra[..., None]) * v_rgb, axis=-1
        ) + final_T * ra * (v_a_2d - bg_dot)
        v_alpha_term = jnp.where(valid, v_alpha_term, 0.0)
        unclamped = valid & (raw_alpha <= MAX_ALPHA)
        v_sigma = jnp.where(unclamped, -raw_alpha * v_alpha_term, 0.0)
        g_opa = jnp.where(unclamped, vis * v_alpha_term, 0.0)
        g_con0 = 0.5 * v_sigma * dx * dx
        g_con1 = v_sigma * dx * dy
        g_con2 = 0.5 * v_sigma * dy * dy
        g_mx = v_sigma * (c0 * dx + c1 * dy)
        g_my = v_sigma * (c1 * dx + c2 * dy)

        g_slot = jnp.where(valid, g, M).reshape(-1)
        v_col = v_col.at[g_slot].add(g_col.reshape(-1, D))
        v_opa = v_opa.at[g_slot].add(g_opa.reshape(-1))
        v_con = v_con.at[g_slot].add(jnp.stack([g_con0, g_con1, g_con2], axis=-1).reshape(-1, 3))
        g_xy = jnp.stack([g_mx, g_my], axis=-1).reshape(-1, 2)
        v_m2d = v_m2d.at[g_slot].add(g_xy)
        if compute_absgrad:
            v_abs = v_abs.at[g_slot].add(jnp.abs(g_xy))

        new_buf = buf + col_g * fac[..., None]
        return step + 1, T_before, new_buf, v_m2d, v_con, v_col, v_opa, v_abs

    _, _, _, v_m2d, v_con, v_col, v_opa, v_abs = jax.lax.while_loop(cond_fn, body_fn, init_carry)
    return (
        v_m2d[:M],
        v_con[:M],
        v_col[:M],
        v_opa[:M],
        v_bg,
        v_abs[:M] if compute_absgrad else None,
    )


def _rasterize_to_pixels(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    packed: bool = False,
    absgrad: bool = False,
    *,
    absgrad_carrier: Array | None = None,
) -> tuple[Array, Array]:
    """Differentiable pure-JAX 3DGS tile rasterizer with custom_vjp and optional absgrad."""
    offsets_shape = isect_offsets.shape
    TH, TW = offsets_shape[-2], offsets_shape[-1]
    batch_img_shape = offsets_shape[:-2]
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    D = colors.shape[-1]
    dtype = colors.dtype

    m2d_flat = means2d.reshape(-1, 2)
    con_flat = conics.reshape(-1, 3)
    col_flat = colors.reshape(-1, D)
    opa_flat = opacities.reshape(-1)
    offsets_3d = isect_offsets.reshape(n_imgs, TH, TW)
    bg_2d = None if backgrounds is None else backgrounds.reshape(n_imgs, D)
    masks_3d = None if masks is None else masks.reshape(n_imgs, TH, TW)
    has_bg = bg_2d is not None
    bg_arg = jnp.zeros((n_imgs, D), dtype=dtype) if not has_bg else bg_2d
    has_carrier = absgrad and absgrad_carrier is not None
    carrier_arg = jnp.zeros_like(m2d_flat) if not has_carrier else absgrad_carrier.reshape(-1, 2)

    masks_arg = jnp.zeros((1,), dtype=jnp.bool_) if masks_3d is None else masks_3d
    has_mask = masks_3d is not None

    @jax.custom_vjp
    def _rast(m2d, con, col, opa, bg, carrier, off_a, fid_a, msk_a):
        del carrier
        rgb, alpha, _, _ = _rasterize_3dgs_fwd_core(
            m2d,
            con,
            col,
            opa,
            off_a,
            fid_a,
            bg if has_bg else None,
            msk_a if has_mask else None,
            image_width,
            image_height,
            tile_size,
        )
        return rgb, alpha

    def _rast_fwd(m2d, con, col, opa, bg, carrier, off_a, fid_a, msk_a):
        del carrier
        rgb, alpha, final_T, last_id = _rasterize_3dgs_fwd_core(
            m2d,
            con,
            col,
            opa,
            off_a,
            fid_a,
            bg if has_bg else None,
            msk_a if has_mask else None,
            image_width,
            image_height,
            tile_size,
        )
        return (rgb, alpha), (m2d, con, col, opa, bg, off_a, fid_a, msk_a, final_T, last_id)

    def _rast_bwd(res, cotangents):
        m2d, con, col, opa, bg, off_a, fid_a, msk_a, final_T, last_id = res
        v_rgb, v_alpha = cotangents
        v_m2d, v_con, v_col, v_opa, v_bg, v_abs = _rasterize_3dgs_bwd_core(
            m2d,
            con,
            col,
            opa,
            off_a,
            fid_a,
            bg if has_bg else None,
            msk_a if has_mask else None,
            final_T,
            last_id,
            v_rgb,
            v_alpha,
            image_width,
            image_height,
            tile_size,
            compute_absgrad=has_carrier,
        )
        return (
            v_m2d,
            v_con,
            v_col,
            v_opa,
            jnp.zeros_like(bg) if v_bg is None else v_bg,
            jnp.zeros_like(m2d) if v_abs is None else v_abs,
            None,
            None,
            None,
        )

    _rast.defvjp(_rast_fwd, _rast_bwd)
    rgb, alpha = _rast(
        m2d_flat,
        con_flat,
        col_flat,
        opa_flat,
        bg_arg,
        carrier_arg,
        offsets_3d,
        flatten_ids,
        masks_arg,
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, D),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
    )


# ---------------------------------------------------------------------------
# 7. Sparse Rasterization & Contributor Query Ops
# ---------------------------------------------------------------------------


def _rasterize_to_pixels_sparse(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    image_ids: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    packed: bool = False,
    absgrad: bool = False,
) -> tuple[Array, Array]:
    """Differentiable sparse-pixel 3DGS rasterizer returning ([P, D], [P, 1])."""
    del packed, absgrad
    P = int(pixel_map.shape[0])
    D = colors.shape[-1]
    dtype = colors.dtype
    if P == 0:
        return jnp.zeros((0, D), dtype=dtype), jnp.zeros((0, 1), dtype=dtype)

    # Reconstruct (row, col, img, start, end) per original pixel purely in JAX (JIT-compatible)
    orig_rows, orig_cols, orig_imgs, orig_starts, orig_ends = _decode_sparse_pixels_jax(
        active_tiles,
        tile_offsets,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        tile_size,
        tile_width,
        tile_height,
        masks=masks,
    )

    m2d_flat = means2d.reshape(-1, 2)
    con_flat = conics.reshape(-1, 3)
    col_flat = colors.reshape(-1, D)
    opa_flat = opacities.reshape(-1)
    M = m2d_flat.shape[0]
    n_isects = flatten_ids.shape[0]
    has_bg = backgrounds is not None
    bg_arg = jnp.zeros((1, D), dtype=dtype) if not has_bg else backgrounds.reshape(-1, D)

    @jax.custom_vjp
    def _sparse_rast(m2d, con, col, opa, bg):
        safe_m2d = jnp.concatenate([m2d, jnp.zeros((1, 2), dtype=dtype)], axis=0)
        safe_con = jnp.concatenate([con, jnp.zeros((1, 3), dtype=dtype)], axis=0)
        safe_col = jnp.concatenate([col, jnp.zeros((1, D), dtype=dtype)], axis=0)
        safe_opa = jnp.concatenate([opa, jnp.zeros((1,), dtype=dtype)], axis=0)
        safe_fids = jnp.concatenate([flatten_ids, jnp.array([M], dtype=jnp.int32)])

        def one_pixel(py, px, img_i, start, end):
            px_f = px.astype(dtype) + 0.5
            py_f = py.astype(dtype) + 0.5

            def cond(c):
                return (c[0] < end) & (c[2] > TRANSMITTANCE_THRESHOLD)

            def body(c):
                idx, acc, T, _ = c
                raw_g = safe_fids[idx]
                is_pad = raw_g < 0
                g = jnp.where(is_pad, M, raw_g)
                dx = safe_m2d[g, 0] - px_f
                dy = safe_m2d[g, 1] - py_f
                c0, c1, c2 = safe_con[g, 0], safe_con[g, 1], safe_con[g, 2]
                sigma = 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                vis = jnp.exp(-jnp.maximum(sigma, 0.0))
                alpha = jnp.minimum(MAX_ALPHA, safe_opa[g] * vis)
                valid = (~is_pad) & (sigma >= 0.0) & (alpha >= ALPHA_THRESHOLD)
                next_T = T * (1.0 - alpha)
                stop = is_pad | (valid & (next_T <= TRANSMITTANCE_THRESHOLD))
                take = valid & (~stop)
                fac = jnp.where(take, alpha * T, 0.0)
                return (
                    jnp.where(stop, end, idx + 1),
                    acc + fac * safe_col[g],
                    jnp.where(take, next_T, T),
                    jnp.where(take, idx, c[3]),
                )

            _, acc, fT, last_id = jax.lax.while_loop(
                cond,
                body,
                (
                    start,
                    jnp.zeros((D,), dtype=dtype),
                    jnp.asarray(1.0, dtype=dtype),
                    jnp.asarray(-1, dtype=jnp.int32),
                ),
            )
            if has_bg:
                acc = acc + fT * bg[img_i]
            return acc, 1.0 - fT, fT, last_id

        rgb, alpha, _, _ = jax.vmap(one_pixel)(
            orig_rows, orig_cols, orig_imgs, orig_starts, orig_ends
        )
        return rgb, alpha[:, None]

    def _sparse_fwd(m2d, con, col, opa, bg):
        safe_m2d = jnp.concatenate([m2d, jnp.zeros((1, 2), dtype=dtype)], axis=0)
        safe_con = jnp.concatenate([con, jnp.zeros((1, 3), dtype=dtype)], axis=0)
        safe_col = jnp.concatenate([col, jnp.zeros((1, D), dtype=dtype)], axis=0)
        safe_opa = jnp.concatenate([opa, jnp.zeros((1,), dtype=dtype)], axis=0)
        safe_fids = jnp.concatenate([flatten_ids, jnp.array([M], dtype=jnp.int32)])

        def one_pixel(py, px, img_i, start, end):
            px_f = px.astype(dtype) + 0.5
            py_f = py.astype(dtype) + 0.5

            def cond(c):
                return (c[0] < end) & (c[2] > TRANSMITTANCE_THRESHOLD)

            def body(c):
                idx, acc, T, last_id = c
                raw_g = safe_fids[idx]
                is_pad = raw_g < 0
                g = jnp.where(is_pad, M, raw_g)
                dx = safe_m2d[g, 0] - px_f
                dy = safe_m2d[g, 1] - py_f
                c0, c1, c2 = safe_con[g, 0], safe_con[g, 1], safe_con[g, 2]
                sigma = 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                vis = jnp.exp(-jnp.maximum(sigma, 0.0))
                alpha = jnp.minimum(MAX_ALPHA, safe_opa[g] * vis)
                valid = (~is_pad) & (sigma >= 0.0) & (alpha >= ALPHA_THRESHOLD)
                next_T = T * (1.0 - alpha)
                stop = is_pad | (valid & (next_T <= TRANSMITTANCE_THRESHOLD))
                take = valid & (~stop)
                fac = jnp.where(take, alpha * T, 0.0)
                return (
                    jnp.where(stop, end, idx + 1),
                    acc + fac * safe_col[g],
                    jnp.where(take, next_T, T),
                    jnp.where(take, idx, last_id),
                )

            _, acc, fT, last_id = jax.lax.while_loop(
                cond,
                body,
                (
                    start,
                    jnp.zeros((D,), dtype=dtype),
                    jnp.asarray(1.0, dtype=dtype),
                    jnp.asarray(-1, dtype=jnp.int32),
                ),
            )
            if has_bg:
                acc = acc + fT * bg[img_i]
            return acc, 1.0 - fT, fT, last_id

        rgb, alpha, fT, last_id = jax.vmap(one_pixel)(
            orig_rows, orig_cols, orig_imgs, orig_starts, orig_ends
        )
        return (rgb, alpha[:, None]), (m2d, con, col, opa, bg, fT, last_id)

    def _sparse_bwd(res, cotangents):
        m2d, con, col, opa, bg, fT, last_id = res
        v_rgb, v_alpha = cotangents
        v_a = v_alpha[:, 0]
        safe_m2d = jnp.concatenate([m2d, jnp.zeros((1, 2), dtype=dtype)], axis=0)
        safe_con = jnp.concatenate([con, jnp.zeros((1, 3), dtype=dtype)], axis=0)
        safe_col = jnp.concatenate([col, jnp.zeros((1, D), dtype=dtype)], axis=0)
        safe_opa = jnp.concatenate([opa, jnp.zeros((1,), dtype=dtype)], axis=0)
        safe_fids = jnp.concatenate([flatten_ids, jnp.array([M], dtype=jnp.int32)])

        rem = jnp.where(last_id >= orig_starts, last_id - orig_starts + 1, 0)
        max_steps = jnp.max(rem)
        px_f = orig_cols.astype(dtype) + 0.5
        py_f = orig_rows.astype(dtype) + 0.5
        if has_bg:
            v_bg = jnp.zeros_like(bg).at[orig_imgs].add(fT[:, None] * v_rgb)
            bg_dot = jnp.sum(bg[orig_imgs] * v_rgb, axis=-1)
        else:
            v_bg = jnp.zeros_like(bg)
            bg_dot = jnp.zeros((P,), dtype=dtype)

        init = (
            jnp.asarray(0, dtype=jnp.int32),
            fT,
            jnp.zeros((P, D), dtype=dtype),
            jnp.zeros((M + 1, 2), dtype=dtype),
            jnp.zeros((M + 1, 3), dtype=dtype),
            jnp.zeros((M + 1, D), dtype=dtype),
            jnp.zeros((M + 1,), dtype=dtype),
        )

        def cond(c):
            return c[0] < max_steps

        def body(c):
            step, T, buf, vm, vc, vcol, vop = c
            idx = last_id - step
            in_r = (last_id >= orig_starts) & (idx >= orig_starts)
            raw_g = safe_fids[jnp.where(in_r, idx, n_isects)]
            is_pad = raw_g < 0
            g = jnp.where(is_pad, M, raw_g)
            dx = safe_m2d[g, 0] - px_f
            dy = safe_m2d[g, 1] - py_f
            c0, c1, c2 = safe_con[g, 0], safe_con[g, 1], safe_con[g, 2]
            sigma = 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
            vis = jnp.exp(-jnp.maximum(sigma, 0.0))
            opac = safe_opa[g]
            raw_a = opac * vis
            a = jnp.minimum(MAX_ALPHA, raw_a)
            valid = in_r & (~is_pad) & (sigma >= 0.0) & (a >= ALPHA_THRESHOLD)
            ra = 1.0 / jnp.maximum(MIN_ONE_MINUS_ALPHA, 1.0 - a)
            T_b = jnp.where(valid, T * ra, T)
            fac = jnp.where(valid, a * T_b, 0.0)
            col_g = safe_col[g]
            va_term = jnp.where(
                valid,
                jnp.sum((col_g * T_b[:, None] - buf * ra[:, None]) * v_rgb, axis=-1)
                + fT * ra * (v_a - bg_dot),
                0.0,
            )
            unclamped = valid & (raw_a <= MAX_ALPHA)
            vs = jnp.where(unclamped, -raw_a * va_term, 0.0)
            slot = jnp.where(valid, g, M)
            vcol = vcol.at[slot].add(fac[:, None] * v_rgb)
            vop = vop.at[slot].add(jnp.where(unclamped, vis * va_term, 0.0))
            vc = vc.at[slot].add(
                jnp.stack([0.5 * vs * dx * dx, vs * dx * dy, 0.5 * vs * dy * dy], axis=-1)
            )
            vm = vm.at[slot].add(
                jnp.stack([vs * (c0 * dx + c1 * dy), vs * (c1 * dx + c2 * dy)], axis=-1)
            )
            return step + 1, T_b, buf + col_g * fac[:, None], vm, vc, vcol, vop

        _, _, _, vm, vc, vcol, vop = jax.lax.while_loop(cond, body, init)
        return vm[:M], vc[:M], vcol[:M], vop[:M], v_bg

    _sparse_rast.defvjp(_sparse_fwd, _sparse_bwd)
    return _sparse_rast(m2d_flat, con_flat, col_flat, opa_flat, bg_arg)


def _rasterize_to_indices_in_range(
    range_start: int,
    range_end: int,
    transmittances: Array,
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
) -> tuple[Array, Array, Array]:
    """Return (gaussian_ids, pixel_ids, image_ids) contributing in [range_start, range_end) batches."""
    offsets_np = np.asarray(isect_offsets, dtype=np.int64)
    n_imgs = int(math.prod(offsets_np.shape[:-2])) if offsets_np.ndim > 2 else 1
    TH, TW = offsets_np.shape[-2], offsets_np.shape[-1]
    offsets_flat = offsets_np.reshape(-1)
    fids_np = np.asarray(flatten_ids, dtype=np.int32)
    n_isects = len(fids_np)
    m2d = np.asarray(means2d, dtype=np.float32).reshape(-1, 2)
    con = np.asarray(conics, dtype=np.float32).reshape(-1, 3)
    opa = np.asarray(opacities, dtype=np.float32).reshape(-1)
    trans = np.asarray(transmittances, dtype=np.float32).reshape(n_imgs, image_height, image_width)

    block_size = tile_size * tile_size
    g_out: list[int] = []
    p_out: list[int] = []
    i_out: list[int] = []

    for img_i in range(n_imgs):
        for ty in range(TH):
            for tx in range(TW):
                tid = img_i * (TH * TW) + ty * TW + tx
                t_start = int(offsets_flat[tid])
                t_end = int(offsets_flat[tid + 1]) if tid + 1 < len(offsets_flat) else n_isects
                b_start = t_start + range_start * block_size
                b_end = min(t_end, t_start + range_end * block_size)
                if b_start >= b_end:
                    continue
                y0, y1 = ty * tile_size, min((ty + 1) * tile_size, image_height)
                x0, x1 = tx * tile_size, min((tx + 1) * tile_size, image_width)
                for py in range(y0, y1):
                    for px in range(x0, x1):
                        T = float(trans[img_i, py, px])
                        if T <= TRANSMITTANCE_THRESHOLD:
                            continue
                        px_f, py_f = px + 0.5, py + 0.5
                        for idx in range(b_start, b_end):
                            g = int(fids_np[idx])
                            dx = m2d[g, 0] - px_f
                            dy = m2d[g, 1] - py_f
                            sigma = (
                                0.5 * (con[g, 0] * dx * dx + con[g, 2] * dy * dy)
                                + con[g, 1] * dx * dy
                            )
                            if sigma < 0.0:
                                continue
                            alpha = min(MAX_ALPHA, float(opa[g]) * math.exp(-sigma))
                            if alpha < ALPHA_THRESHOLD:
                                continue
                            next_T = T * (1.0 - alpha)
                            if next_T <= TRANSMITTANCE_THRESHOLD:
                                break
                            g_out.append(g)
                            p_out.append(py * image_width + px)
                            i_out.append(img_i)
                            T = next_T

    return (
        jnp.asarray(g_out, dtype=jnp.int32),
        jnp.asarray(p_out, dtype=jnp.int32),
        jnp.asarray(i_out, dtype=jnp.int32),
    )


def _decode_sparse_pixels_jax(
    active_tiles: Array,
    tile_offsets: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    masks: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Pure-JAX bitmask decoder recovering original-order (row, col, img, start, end)."""
    P = int(pixel_map.shape[0])
    if P == 0:
        z = jnp.zeros((0,), dtype=jnp.int32)
        return z, z, z, z, z

    word_bits = 64 if tile_pixel_mask.dtype == jnp.uint64 else 32
    mask_dtype = tile_pixel_mask.dtype
    at_i32 = jnp.asarray(active_tiles, dtype=jnp.int32)
    t_off = jnp.asarray(tile_offsets, dtype=jnp.int32)
    cumsum = jnp.asarray(tile_pixel_cumsum, dtype=jnp.int32)
    pmap = jnp.asarray(pixel_map, dtype=jnp.int32)

    s_idx = jnp.arange(P, dtype=jnp.int32)
    t_idx = jnp.searchsorted(cumsum, s_idx, side="right")
    prev_cnt = jnp.where(t_idx > 0, cumsum[jnp.maximum(t_idx - 1, 0)], 0)
    rank_in_tile = s_idx - prev_cnt

    bit_pos = jnp.arange(tile_size * tile_size, dtype=jnp.int32)
    w_pos = bit_pos // word_bits
    b_pos = (bit_pos % word_bits).astype(mask_dtype)

    def _find_pit(ti: Array, rank: Array) -> Array:
        words = tile_pixel_mask[ti, w_pos]
        is_set = ((words >> b_pos) & jnp.asarray(1, dtype=mask_dtype)) != 0
        ranks = jnp.cumsum(is_set.astype(jnp.int32)) - 1
        return jnp.argmax(is_set & (ranks == rank)).astype(jnp.int32)

    pits = jax.vmap(_find_pit)(t_idx, rank_in_tile)
    tids = at_i32[t_idx]
    tiles_per_img = tile_height * tile_width
    sorted_imgs = tids // tiles_per_img
    rem = tids % tiles_per_img
    ty = rem // tile_width
    tx = rem % tile_width
    sorted_rows = ty * tile_size + pits // tile_size
    sorted_cols = tx * tile_size + pits % tile_size
    sorted_starts = t_off[t_idx]
    sorted_ends = t_off[t_idx + 1]
    if masks is not None:
        enabled = masks[sorted_imgs, ty, tx]
        sorted_ends = jnp.where(enabled, sorted_ends, sorted_starts)

    inv_pmap = jnp.zeros((P,), dtype=jnp.int32).at[pmap].set(s_idx)
    return (
        sorted_rows[inv_pmap],
        sorted_cols[inv_pmap],
        sorted_imgs[inv_pmap],
        sorted_starts[inv_pmap],
        sorted_ends[inv_pmap],
    )


def _trace_num_contrib_pixel(
    safe_m2d: Array,
    safe_con: Array,
    safe_opa: Array,
    safe_fids: Array,
    m_sentinel: int,
    start: Array,
    end: Array,
    px: Array,
    py: Array,
) -> tuple[Array, Array]:
    px_f = px.astype(jnp.float32) + 0.5
    py_f = py.astype(jnp.float32) + 0.5

    def cond(c):
        return (c[0] < end) & (c[1] > TRANSMITTANCE_THRESHOLD)

    def body(c):
        idx, T, cnt = c
        raw_g = safe_fids[idx]
        is_pad = raw_g < 0
        g = jnp.where(is_pad, m_sentinel, raw_g)
        dx = safe_m2d[g, 0] - px_f
        dy = safe_m2d[g, 1] - py_f
        sigma = (
            0.5 * (safe_con[g, 0] * dx * dx + safe_con[g, 2] * dy * dy) + safe_con[g, 1] * dx * dy
        )
        alpha = jnp.minimum(MAX_ALPHA, safe_opa[g] * jnp.exp(-jnp.maximum(sigma, 0.0)))
        valid = (~is_pad) & (sigma >= 0.0) & (alpha >= ALPHA_THRESHOLD)
        next_T = T * (1.0 - alpha)
        stop = is_pad | (valid & (next_T <= TRANSMITTANCE_THRESHOLD))
        take = valid & (~stop)
        return (
            jnp.where(stop, end, idx + 1),
            jnp.where(take, next_T, T),
            jnp.where(take, cnt + 1, cnt),
        )

    _, final_T, cnt = jax.lax.while_loop(
        cond, body, (start, jnp.asarray(1.0, dtype=jnp.float32), jnp.asarray(0, dtype=jnp.int32))
    )
    return cnt, 1.0 - final_T


def _trace_contrib_ids_pixel(
    safe_m2d: Array,
    safe_con: Array,
    safe_opa: Array,
    safe_fids: Array,
    m_sentinel: int,
    start: Array,
    end: Array,
    px: Array,
    py: Array,
    k_cap: int,
    n_gauss: int | None,
) -> tuple[Array, Array]:
    px_f = px.astype(jnp.float32) + 0.5
    py_f = py.astype(jnp.float32) + 0.5

    def cond(c):
        return (c[0] < end) & (c[1] > TRANSMITTANCE_THRESHOLD)

    def body(c):
        idx, T, cnt, out_ids, out_w = c
        raw_g = safe_fids[idx]
        is_pad = raw_g < 0
        g = jnp.where(is_pad, m_sentinel, raw_g)
        dx = safe_m2d[g, 0] - px_f
        dy = safe_m2d[g, 1] - py_f
        sigma = (
            0.5 * (safe_con[g, 0] * dx * dx + safe_con[g, 2] * dy * dy) + safe_con[g, 1] * dx * dy
        )
        alpha = jnp.minimum(MAX_ALPHA, safe_opa[g] * jnp.exp(-jnp.maximum(sigma, 0.0)))
        valid = (~is_pad) & (sigma >= 0.0) & (alpha >= ALPHA_THRESHOLD)
        next_T = T * (1.0 - alpha)
        stop = is_pad | (valid & (next_T <= TRANSMITTANCE_THRESHOLD))
        take = valid & (~stop)
        write = take & (cnt < k_cap)
        slot = jnp.minimum(cnt, max(k_cap - 1, 0))
        gid = g if n_gauss is None else (g % n_gauss)
        out_ids = jnp.where(write, out_ids.at[slot].set(gid), out_ids)
        out_w = jnp.where(write, out_w.at[slot].set(alpha * T), out_w)
        return (
            jnp.where(stop, end, idx + 1),
            jnp.where(take, next_T, T),
            jnp.where(take, cnt + 1, cnt),
            out_ids,
            out_w,
        )

    init_ids = jnp.full((k_cap,), -1, dtype=jnp.int32)
    init_w = jnp.zeros((k_cap,), dtype=jnp.float32)
    if k_cap == 0:
        return init_ids, init_w
    _, _, _, ids, ws = jax.lax.while_loop(
        cond,
        body,
        (
            start,
            jnp.asarray(1.0, dtype=jnp.float32),
            jnp.asarray(0, dtype=jnp.int32),
            init_ids,
            init_w,
        ),
    )
    return ids, ws


def _trace_top_k_pixel(
    safe_m2d: Array,
    safe_con: Array,
    safe_opa: Array,
    safe_fids: Array,
    m_sentinel: int,
    start: Array,
    end: Array,
    px: Array,
    py: Array,
    k_samples: int,
    n_gauss: int | None,
) -> tuple[Array, Array]:
    init_ids = jnp.full((k_samples,), -1, dtype=jnp.int32)
    init_w = jnp.zeros((k_samples,), dtype=jnp.float32)
    if k_samples <= 0:
        return init_ids, init_w
    px_f = px.astype(jnp.float32) + 0.5
    py_f = py.astype(jnp.float32) + 0.5
    init_ord = jnp.full((k_samples,), 0x3FFFFFFF, dtype=jnp.int32)

    def cond(c):
        return (c[0] < end) & (c[1] > TRANSMITTANCE_THRESHOLD)

    def body(c):
        idx, T, step_ord, cnt, ids, ws, ords = c
        raw_g = safe_fids[idx]
        is_pad = raw_g < 0
        g = jnp.where(is_pad, m_sentinel, raw_g)
        dx = safe_m2d[g, 0] - px_f
        dy = safe_m2d[g, 1] - py_f
        sigma = (
            0.5 * (safe_con[g, 0] * dx * dx + safe_con[g, 2] * dy * dy) + safe_con[g, 1] * dx * dy
        )
        alpha = jnp.minimum(MAX_ALPHA, safe_opa[g] * jnp.exp(-jnp.maximum(sigma, 0.0)))
        valid = (~is_pad) & (sigma >= 0.0) & (alpha >= ALPHA_THRESHOLD)
        next_T = T * (1.0 - alpha)
        stop = is_pad | (valid & (next_T <= TRANSMITTANCE_THRESHOLD))
        take = valid & (~stop)
        w = alpha * T
        gid = g if n_gauss is None else (g % n_gauss)

        min_pos = jnp.argmin(ws)
        has_room = cnt < k_samples
        replace = take & (has_room | (w > ws[min_pos]))
        slot = jnp.where(has_room, jnp.minimum(cnt, k_samples - 1), min_pos)

        ids = jnp.where(replace, ids.at[slot].set(gid), ids)
        ws = jnp.where(replace, ws.at[slot].set(w), ws)
        ords = jnp.where(replace, ords.at[slot].set(step_ord), ords)
        return (
            jnp.where(stop, end, idx + 1),
            jnp.where(take, next_T, T),
            jnp.where(take, step_ord + 1, step_ord),
            jnp.where(take, jnp.minimum(cnt + 1, k_samples), cnt),
            ids,
            ws,
            ords,
        )

    _, _, _, _, ids, ws, ords = jax.lax.while_loop(
        cond,
        body,
        (
            start,
            jnp.asarray(1.0, dtype=jnp.float32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            init_ids,
            init_w,
            init_ord,
        ),
    )
    order = jnp.argsort(ords, stable=True)
    return ids[order], ws[order]


def _prep_contrib_buffers(
    means2d: Array, conics: Array, opacities: Array, flatten_ids: Array
) -> tuple[Array, Array, Array, Array, int]:
    m2d = jnp.asarray(means2d, dtype=jnp.float32).reshape(-1, 2)
    con = jnp.asarray(conics, dtype=jnp.float32).reshape(-1, 3)
    opa = jnp.asarray(opacities, dtype=jnp.float32).reshape(-1)
    m_cnt = int(m2d.shape[0])
    safe_m2d = jnp.concatenate([m2d, jnp.zeros((1, 2), dtype=jnp.float32)], axis=0)
    safe_con = jnp.concatenate([con, jnp.zeros((1, 3), dtype=jnp.float32)], axis=0)
    safe_opa = jnp.concatenate([opa, jnp.zeros((1,), dtype=jnp.float32)], axis=0)
    safe_fids = jnp.concatenate(
        [jnp.asarray(flatten_ids, dtype=jnp.int32), jnp.array([m_cnt], dtype=jnp.int32)]
    )
    return safe_m2d, safe_con, safe_opa, safe_fids, m_cnt


def _rasterize_num_contributing_gaussians(
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_offsets: Array,
    flatten_ids: Array,
    packed: bool = False,
) -> tuple[Array, Array]:
    del packed
    offsets = jnp.asarray(tile_offsets, dtype=jnp.int32)
    batch_shape = offsets.shape[:-2]
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(batch_shape)) if batch_shape else 1
    offsets_flat = offsets.reshape(-1)
    n_isects = int(flatten_ids.shape[0])
    ends_flat = jnp.concatenate([offsets_flat[1:], jnp.array([n_isects], dtype=jnp.int32)])
    safe_m2d, safe_con, safe_opa, safe_fids, m_cnt = _prep_contrib_buffers(
        means2d, conics, opacities, flatten_ids
    )

    def _pix(img_i, py, px):
        tid = img_i * (TH * TW) + (py // tile_size) * TW + (px // tile_size)
        return _trace_num_contrib_pixel(
            safe_m2d,
            safe_con,
            safe_opa,
            safe_fids,
            m_cnt,
            offsets_flat[tid],
            ends_flat[tid],
            px,
            py,
        )

    counts, alphas = jax.vmap(
        jax.vmap(jax.vmap(_pix, in_axes=(None, None, 0)), in_axes=(None, 0, None)),
        in_axes=(0, None, None),
    )(
        jnp.arange(n_imgs, dtype=jnp.int32),
        jnp.arange(image_height, dtype=jnp.int32),
        jnp.arange(image_width, dtype=jnp.int32),
    )
    return (
        counts.reshape(*batch_shape, image_height, image_width),
        alphas.reshape(*batch_shape, image_height, image_width),
    )


def _rasterize_contributing_gaussian_ids(
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_offsets: Array,
    flatten_ids: Array,
    num_contributing_gaussians: Array,
    packed: bool = False,
) -> tuple[Array, Array]:
    offsets = jnp.asarray(tile_offsets, dtype=jnp.int32)
    batch_shape = offsets.shape[:-2]
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(batch_shape)) if batch_shape else 1
    offsets_flat = offsets.reshape(-1)
    n_isects = int(flatten_ids.shape[0])
    ends_flat = jnp.concatenate([offsets_flat[1:], jnp.array([n_isects], dtype=jnp.int32)])
    safe_m2d, safe_con, safe_opa, safe_fids, m_cnt = _prep_contrib_buffers(
        means2d, conics, opacities, flatten_ids
    )
    n_gauss = None if packed else int(opacities.shape[-1])
    if num_contributing_gaussians.size == 0:
        K = 0
    elif isinstance(num_contributing_gaussians, jax.core.Tracer):
        K = min(n_gauss if n_gauss is not None else int(opacities.size), n_isects)
    else:
        K = int(jnp.max(num_contributing_gaussians))

    def _pix(img_i, py, px):
        tid = img_i * (TH * TW) + (py // tile_size) * TW + (px // tile_size)
        return _trace_contrib_ids_pixel(
            safe_m2d,
            safe_con,
            safe_opa,
            safe_fids,
            m_cnt,
            offsets_flat[tid],
            ends_flat[tid],
            px,
            py,
            K,
            n_gauss,
        )

    out_ids, out_w = jax.vmap(
        jax.vmap(jax.vmap(_pix, in_axes=(None, None, 0)), in_axes=(None, 0, None)),
        in_axes=(0, None, None),
    )(
        jnp.arange(n_imgs, dtype=jnp.int32),
        jnp.arange(image_height, dtype=jnp.int32),
        jnp.arange(image_width, dtype=jnp.int32),
    )
    return (
        out_ids.reshape(*batch_shape, image_height, image_width, K),
        out_w.reshape(*batch_shape, image_height, image_width, K),
    )


def _rasterize_top_contributing_gaussian_ids(
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_offsets: Array,
    flatten_ids: Array,
    num_depth_samples: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    offsets = jnp.asarray(tile_offsets, dtype=jnp.int32)
    batch_shape = offsets.shape[:-2]
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(batch_shape)) if batch_shape else 1
    offsets_flat = offsets.reshape(-1)
    n_isects = int(flatten_ids.shape[0])
    ends_flat = jnp.concatenate([offsets_flat[1:], jnp.array([n_isects], dtype=jnp.int32)])
    safe_m2d, safe_con, safe_opa, safe_fids, m_cnt = _prep_contrib_buffers(
        means2d, conics, opacities, flatten_ids
    )
    n_gauss = None if packed else int(opacities.shape[-1])
    S = int(num_depth_samples)

    def _pix(img_i, py, px):
        tid = img_i * (TH * TW) + (py // tile_size) * TW + (px // tile_size)
        return _trace_top_k_pixel(
            safe_m2d,
            safe_con,
            safe_opa,
            safe_fids,
            m_cnt,
            offsets_flat[tid],
            ends_flat[tid],
            px,
            py,
            S,
            n_gauss,
        )

    out_ids, out_w = jax.vmap(
        jax.vmap(jax.vmap(_pix, in_axes=(None, None, 0)), in_axes=(None, 0, None)),
        in_axes=(0, None, None),
    )(
        jnp.arange(n_imgs, dtype=jnp.int32),
        jnp.arange(image_height, dtype=jnp.int32),
        jnp.arange(image_width, dtype=jnp.int32),
    )
    return (
        out_ids.reshape(*batch_shape, image_height, image_width, S),
        out_w.reshape(*batch_shape, image_height, image_width, S),
    )


def _rasterize_num_contributing_gaussians_sparse(
    means2d: Array,
    conics: Array,
    opacities: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    del image_width, image_height, packed
    rows, cols, _, starts, ends = _decode_sparse_pixels_jax(
        active_tiles,
        tile_offsets,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        tile_size,
        tile_width,
        tile_height,
    )
    if int(rows.shape[0]) == 0:
        return jnp.zeros((0,), dtype=jnp.int32), jnp.zeros((0,), dtype=jnp.float32)
    safe_m2d, safe_con, safe_opa, safe_fids, m_cnt = _prep_contrib_buffers(
        means2d, conics, opacities, flatten_ids
    )
    return jax.vmap(
        lambda s, e, px, py: _trace_num_contrib_pixel(
            safe_m2d, safe_con, safe_opa, safe_fids, m_cnt, s, e, px, py
        )
    )(starts, ends, cols, rows)


def _rasterize_contributing_gaussian_ids_sparse(
    means2d: Array,
    conics: Array,
    opacities: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    num_contributing_gaussians: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    del image_width, image_height
    rows, cols, _, starts, ends = _decode_sparse_pixels_jax(
        active_tiles,
        tile_offsets,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        tile_size,
        tile_width,
        tile_height,
    )
    P = int(rows.shape[0])
    n_gauss = None if packed else int(opacities.shape[-1])
    if P == 0:
        return jnp.zeros((0, 0), dtype=jnp.int32), jnp.zeros((0, 0), dtype=jnp.float32)
    if isinstance(num_contributing_gaussians, jax.core.Tracer):
        K = min(n_gauss if n_gauss is not None else int(opacities.size), int(flatten_ids.shape[0]))
    else:
        K = int(jnp.max(num_contributing_gaussians))
    safe_m2d, safe_con, safe_opa, safe_fids, m_cnt = _prep_contrib_buffers(
        means2d, conics, opacities, flatten_ids
    )
    return jax.vmap(
        lambda s, e, px, py: _trace_contrib_ids_pixel(
            safe_m2d, safe_con, safe_opa, safe_fids, m_cnt, s, e, px, py, K, n_gauss
        )
    )(starts, ends, cols, rows)


def _rasterize_top_contributing_gaussian_ids_sparse(
    means2d: Array,
    conics: Array,
    opacities: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    num_depth_samples: int,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    del image_width, image_height
    rows, cols, _, starts, ends = _decode_sparse_pixels_jax(
        active_tiles,
        tile_offsets,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        tile_size,
        tile_width,
        tile_height,
    )
    P = int(rows.shape[0])
    S = int(num_depth_samples)
    if P == 0:
        return jnp.zeros((0, S), dtype=jnp.int32), jnp.zeros((0, S), dtype=jnp.float32)
    safe_m2d, safe_con, safe_opa, safe_fids, m_cnt = _prep_contrib_buffers(
        means2d, conics, opacities, flatten_ids
    )
    n_gauss = None if packed else int(opacities.shape[-1])
    return jax.vmap(
        lambda s, e, px, py: _trace_top_k_pixel(
            safe_m2d, safe_con, safe_opa, safe_fids, m_cnt, s, e, px, py, S, n_gauss
        )
    )(starts, ends, cols, rows)


def accumulate(
    means2d: Array,
    conics: Array,
    opacities: Array,
    colors: Array,
    gaussian_ids: Array,
    pixel_ids: Array,
    image_ids: Array,
    image_width: int,
    image_height: int,
) -> tuple[Array, Array]:
    """Differentiable alpha-blending accumulation over explicit (gaussian, pixel, image) lists."""
    C = colors.shape[0]
    D = colors.shape[-1]
    dtype = colors.dtype
    m2d = means2d.reshape(-1, 2)
    con = conics.reshape(-1, 3)
    opa = opacities.reshape(-1)
    col = colors.reshape(-1, D)

    if gaussian_ids.shape[0] == 0:
        return (
            jnp.zeros((C, image_height, image_width, D), dtype=dtype),
            jnp.zeros((C, image_height, image_width, 1), dtype=dtype),
        )

    px = (pixel_ids % image_width).astype(dtype) + 0.5
    py = (pixel_ids // image_width).astype(dtype) + 0.5
    dx = m2d[gaussian_ids, 0] - px
    dy = m2d[gaussian_ids, 1] - py
    c0, c1, c2 = con[gaussian_ids, 0], con[gaussian_ids, 1], con[gaussian_ids, 2]
    sigma = 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
    alphas = jnp.clip(opa[gaussian_ids] * jnp.exp(-jnp.maximum(sigma, 0.0)), 0.0, MAX_ALPHA)
    alphas = jnp.where(sigma >= 0.0, alphas, 0.0)

    # Group by (image_id, pixel_id) using cumulative log(1 - alpha)
    flat_pix = image_ids * (image_height * image_width) + pixel_ids
    order = jnp.argsort(flat_pix, stable=True)
    spix = flat_pix[order]
    sa = alphas[order]
    scol = col[gaussian_ids[order]]

    # Segment exclusive cumprod of (1 - alpha)
    log_oma = jnp.log(jnp.maximum(1.0 - sa, MIN_ONE_MINUS_ALPHA))
    # Compute segment starts
    is_new = jnp.concatenate([jnp.array([True]), spix[1:] != spix[:-1]])
    cum_log = jnp.cumsum(log_oma)
    # Subtract prefix before each segment start
    seg_start_idx = jnp.where(is_new, jnp.arange(spix.shape[0]), 0)
    seg_start_idx = jax.lax.associative_scan(jnp.maximum, seg_start_idx)
    prev_cum = jnp.where(seg_start_idx > 0, cum_log[jnp.maximum(seg_start_idx - 1, 0)], 0.0)
    excl_log = (cum_log - log_oma) - prev_cum
    trans = jnp.exp(excl_log)
    weights = sa * trans

    total_pix = C * image_height * image_width
    out_rgb = jnp.zeros((total_pix, D), dtype=dtype).at[spix].add(weights[:, None] * scol)
    out_alpha = jnp.zeros((total_pix,), dtype=dtype).at[spix].add(weights)
    return (
        out_rgb.reshape(C, image_height, image_width, D),
        out_alpha.reshape(C, image_height, image_width, 1),
    )
