# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""gsplat's ``rasterization`` and ``rasterization_2dgs`` on top of :func:`splatax.render`.

For tests that compare with gsplat or that sweep its options. They also show where each argument of
gsplat went.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from splatax import ActivatedGaussians, RenderConfig, render
from splatax.cameras import Cameras, ShutterType, UnscentedTransform
from splatax.ops import depth_to_normals

_DEPTH_MODES = {
    "": {},
    "D": {"depth": "accumulated"},
    "ED": {"depth": "expected"},
    "d": {"depth": "accumulated", "ray_depth": True},
    "Ed": {"depth": "expected", "ray_depth": True},
}


def parse_render_mode(render_mode: str) -> dict[str, Any]:
    """``RenderConfig`` arguments of a render mode such as ``"RGB+ED"``."""
    color = render_mode.startswith("RGB")
    return {"color": color, **_DEPTH_MODES[render_mode.removeprefix("RGB").lstrip("+-")]}


def _gaussians(means, quats, scales, opacities, colors, sh_degree):
    """The Gaussians, and the colors if they are not spherical harmonics."""
    if colors is None or sh_degree is None:
        return ActivatedGaussians(means, quats, scales, opacities), colors
    sh0, shN = colors if isinstance(colors, tuple) else (colors[..., :1, :], colors[..., 1:, :])
    return ActivatedGaussians(means, quats, scales, opacities, sh0, shN), None


def _meta(out, **more) -> dict[str, Any]:
    info, tiles = out.info, out.info.tiles
    return {
        "means2d": info.means2d,
        "radii": info.radii,
        "depths": info.depths,
        "opacities": info.opacities,
        "tiles_per_gauss": tiles.counts,
        "isect_ids": tiles.tile_ids,
        "flatten_ids": tiles.gaussian_ids,
        "isect_offsets": tiles.offsets,
        "pair_count": tiles.num_pairs.reshape(1),
        "max_isects_required": tiles.required.reshape(1),
        "isect_overflow": tiles.overflow.reshape(1),
        "width": tiles.width,
        "height": tiles.height,
        "tile_size": tiles.tile_size,
        "tile_width": int(tiles.offsets.shape[-1]),
        "tile_height": int(tiles.offsets.shape[-2]),
        "n_cameras": int(info.means2d.shape[-3]),
        **more,
    }


def rasterization(
    means,
    quats,
    scales,
    opacities,
    colors,
    viewmats,
    Ks,
    width,
    height,
    near_plane=0.01,
    far_plane=1e10,
    radius_clip=0.0,
    eps2d=0.3,
    sh_degree=None,
    tile_size=None,
    backgrounds=None,
    render_mode="RGB",
    absgrad=False,
    rasterize_mode="classic",
    channel_chunk=32,
    camera_model="pinhole",
    covars=None,
    with_ut=False,
    with_eval3d=False,
    return_normals=False,
    global_z_order=True,
    rays=None,
    radial_coeffs=None,
    tangential_coeffs=None,
    thin_prism_coeffs=None,
    ftheta_coeffs=None,
    lidar_coeffs=None,
    external_distortion_coeffs=None,
    rolling_shutter=ShutterType.GLOBAL,
    viewmats_rs=None,
    ut_params=None,
    extra_signals=None,
    extra_signals_sh_degree=None,
    *,
    max_isects=None,
    means2d_grad_carrier=None,
    distributed_axis_name=None,
    deterministic=False,
):
    """Render 3D Gaussians to ``(colors, alphas, meta)``."""
    gaussians, colors = _gaussians(means, quats, scales, opacities, colors, sh_degree)
    cameras = Cameras(
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        model=camera_model,
        radial_coeffs=radial_coeffs,
        tangential_coeffs=tangential_coeffs,
        thin_prism_coeffs=thin_prism_coeffs,
        ftheta=ftheta_coeffs,
        windshield=external_distortion_coeffs,
        lidar=lidar_coeffs,
        shutter=rolling_shutter,
        viewmats_end=viewmats_rs,
        rays=rays,
    )
    config = RenderConfig(
        method="3dgut" if with_eval3d else "3dgs",
        projection="ut" if with_ut else "ewa",
        sh_degree=sh_degree,
        extras_sh_degree=extra_signals_sh_degree,
        normals=return_normals,
        near=near_plane,
        far=far_plane,
        radius_clip=radius_clip,
        eps2d=eps2d,
        antialiased=rasterize_mode == "antialiased",
        tile_size=tile_size,
        channel_chunk=channel_chunk,
        max_intersections=max_isects,
        absgrad=absgrad,
        deterministic=deterministic,
        axis_name=distributed_axis_name,
        depth_order="z" if global_z_order else "distance",
        unscented=ut_params or UnscentedTransform(),
        info=True,
        **parse_render_mode(render_mode),
    )
    out = render(
        gaussians,
        cameras,
        config,
        colors=colors,
        extras=extra_signals,
        covariances=covars,
        background=backgrounds,
        means2d_perturbation=means2d_grad_carrier,
    )
    images = [image for image in (out.rgb, out.depth) if image is not None]
    meta = _meta(out, conics=out.info.conics, render_extra_signals=out.extras, normals=out.normals)
    return jnp.concatenate(images, axis=-1), out.alpha, meta


def rasterization_2dgs(
    means,
    quats,
    scales,
    opacities,
    colors,
    viewmats,
    Ks,
    width,
    height,
    near_plane=0.01,
    far_plane=1e10,
    radius_clip=0.0,
    sh_degree=None,
    tile_size=16,
    backgrounds=None,
    render_mode="RGB",
    absgrad=False,
    distloss=False,
    depth_mode="expected",
    *,
    max_isects=None,
    gradient_2dgs_carrier=None,
):
    """Render flat Gaussians to ``(colors, alphas, normals, normals_from_depth, ...)``."""
    gaussians, colors = _gaussians(means, quats, scales, opacities, colors, sh_degree)
    cameras = Cameras(viewmats=viewmats, Ks=Ks, width=width, height=height)
    config = RenderConfig(
        method="2dgs",
        sh_degree=sh_degree,
        near=near_plane,
        far=far_plane,
        radius_clip=radius_clip,
        tile_size=tile_size,
        absgrad=absgrad,
        distortion=distloss,
        normals=True,
        median_depth=True,
        max_intersections=max_isects,
        info=True,
        **parse_render_mode(render_mode),
    )
    out = render(
        gaussians,
        cameras,
        config,
        colors=colors,
        background=backgrounds,
        means2d_perturbation=gradient_2dgs_carrier,
    )
    normals_from_depth = None
    if out.rgb is not None and out.depth is not None:
        depth = out.median_depth if depth_mode == "median" else out.depth
        normals_from_depth = depth_to_normals(depth, cameras)
    images = [image for image in (out.rgb, out.depth) if image is not None]
    distortion = out.distortion if distloss else jnp.zeros_like(out.alpha)
    return (
        jnp.concatenate(images, axis=-1),
        out.alpha,
        out.normals,
        normals_from_depth,
        distortion,
        out.median_depth,
        _meta(out, ray_transforms=out.info.ray_transforms, normals=out.info.normals),
    )
