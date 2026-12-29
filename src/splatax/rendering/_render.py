# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""The public rendering function."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .._src.cameras import Cameras
from ..gaussians import ActivatedGaussians, Gaussians
from ..profile import capture_inputs
from ._capacity import compile_render, render_compiled
from ._config import RenderConfig, RenderOutput
from ._gaussians_2d import render_2d
from ._gaussians_3d import render_3d


class _Inputs(NamedTuple):
    """Array arguments of :func:`render`."""

    gaussians: Any
    cameras: Cameras
    colors: Array | None
    extras: Array | None
    covariances: Array | None
    background: Array | None
    means2d_perturbation: Array | None

    def splats(self) -> ActivatedGaussians:
        g = self.gaussians
        return ActivatedGaussians(g.means, g.quats, g.scales, g.opacities, g.sh0, g.shN)


def _validate(x: _Inputs, config: RenderConfig) -> None:
    """Raise ``ValueError`` for cameras and arrays that ``config`` cannot render."""
    cameras = x.cameras
    cameras.validate()
    scenes, of_cameras = x.gaussians.means.shape[:-2], cameras.viewmats.shape[:-3]
    if of_cameras not in ((), scenes):
        raise ValueError(f"Cameras for a batch {of_cameras} of scenes, but Gaussians for {scenes}")
    if config.method == "2dgs":
        if not cameras.is_plain_pinhole:
            raise ValueError("method='2dgs' needs pinhole cameras without distortion")
        if x.extras is not None or x.covariances is not None:
            raise ValueError("method='2dgs' takes neither extras nor covariances")
    if cameras.rays is not None and config.method != "3dgut":
        raise ValueError("Cameras.rays need method='3dgut'")
    if not config.uses_ut and not (
        cameras.replace(model="pinhole").is_plain_pinhole and cameras.model in _EWA_MODELS
    ):
        raise ValueError(
            "Lens distortion, a windshield, a rolling shutter and 'ftheta' or 'lidar' cameras "
            "need the unscented transform: use method='3dgut' or projection='ut'"
        )
    if x.covariances is not None and (config.uses_ut or config.method == "3dgut"):
        raise ValueError("covariances need method='3dgs' and projection='ewa'")
    if config.axis_name is not None and x.gaussians.means.ndim != 2:
        raise ValueError("axis_name needs Gaussians without batch dimensions")


_EWA_MODELS = ("pinhole", "ortho", "fisheye")


def _for_each_scene(cameras: Cameras, scenes: tuple[int, ...]) -> Cameras:
    """Repeat the arrays of ``cameras`` for each scene of the batch, unless it has its own."""
    dims = {"viewmats": 3, "Ks": 3, "viewmats_end": 3, "rays": 4}
    dims |= {"radial_coeffs": 2, "tangential_coeffs": 2, "thin_prism_coeffs": 2}
    arrays = {name: getattr(cameras, name) for name in dims}
    return cameras.replace(
        **{
            name: jnp.broadcast_to(x, (*scenes, *x.shape[x.ndim - dims[name] :]))
            for name, x in arrays.items()
            if x is not None
        }
    )


@jax.named_scope("render")
def _render(x: _Inputs, config: RenderConfig) -> RenderOutput:
    _validate(x, config)
    x = jax.tree.map(jnp.asarray, x)
    cameras = _for_each_scene(x.cameras, x.gaussians.means.shape[:-2])
    common: dict[str, Any] = {
        "colors": x.colors,
        "background": x.background,
        "means2d_perturbation": x.means2d_perturbation,
    }
    if config.method == "2dgs":
        out = render_2d(x.splats(), cameras, config, **common)
    else:
        out = render_3d(
            x.splats(),
            cameras,
            config,
            extras=x.extras,
            covariances=x.covariances,
            **common,
        )
    n_color = int(out.image.shape[-1]) - (config.depth is not None)
    return RenderOutput(
        rgb=out.image[..., :n_color] if config.color else None,
        alpha=out.alpha,
        depth=None if config.depth is None else out.image[..., n_color:],
        median_depth=out.median_depth,
        normals=out.normals,
        distortion=out.distortion,
        extras=out.extras,
        overflow=out.overflow,
        required_intersections=out.required,
        info=out.info,
    )


@capture_inputs(envvar="SPLATAX_CAPTURE_RENDER")
def render(
    gaussians: Gaussians | ActivatedGaussians,
    cameras: Cameras,
    config: RenderConfig = RenderConfig(),
    *,
    colors: Array | None = None,
    extras: Array | None = None,
    covariances: Array | None = None,
    background: Array | None = None,
    means2d_perturbation: Array | None = None,
) -> RenderOutput:
    """Render Gaussians.

    A pure function that ``jax.grad`` differentiates with respect to every floating-point input,
    except on a GPU ``Cameras.Ks`` of ``"3dgs"`` and ``"2dgs"``.
    Outside ``jax.jit``, it runs a compiled function, which is kept for further calls with the
    same settings and shapes. The first call counts the (tile, Gaussian) pairs and reserves memory
    for 1.5 times as many. A view that needs more is rendered again with more memory. Inside
    ``jax.jit``, ``config.max_intersections`` has to be large enough; ``overflow`` of the result
    tells.

    Args:
        gaussians: :class:`~splatax.Gaussians`, or another pytree with the attributes ``means``,
            ``quats``, ``scales``, ``opacities``, ``sh0`` and ``shN`` of
            :class:`~splatax.ActivatedGaussians`. Leading dimensions ``...`` are a batch of scenes.
        cameras: Cameras of each scene, with the same leading dimensions. Without them, all scenes
            are seen from the same cameras.
        config: Static settings.
        colors: Colors or features rendered instead of the spherical harmonics, one for each
            Gaussian, ``(..., N, D)``, or for each camera and Gaussian, ``(..., C, N, D)``.
        extras: Further channels rendered along with the color. ``(..., N, E)`` or
            ``(..., C, N, E)``, or spherical harmonics coefficients ``(..., N, K, E)`` with
            ``config.extras_sh_degree``. Not for ``"2dgs"``.
        covariances: Covariances ``(..., N, 3, 3)``, or their upper triangles
            ``(xx, xy, xz, yy, yz, zz)`` of shape ``(..., N, 6)``, used instead of ``quats`` and
            ``scales``. Only for ``"3dgs"`` with the ``"ewa"`` projection.
        background: Color behind the Gaussians, black by default. One value for each color
            channel, optionally followed by one for each of ``extras``, with a shape that
            broadcasts to ``(..., C, D)``.
        means2d_perturbation: Zeros of shape ``(..., C, N, 2)``. Their gradient is that of the
            projected means, which densification needs.

    Returns:
        The rendered images.
    """
    x = _Inputs(gaussians, cameras, colors, extras, covariances, background, means2d_perturbation)
    return render_compiled(_render, x, config)


def compile_view(
    gaussians: Gaussians, cameras: Cameras, config: RenderConfig, required: int
) -> RenderOutput:
    """Compile :func:`render` for views with about ``required`` (tile, Gaussian) pairs.

    For the threads of ``compile_soon``. The arrays are ``jax.ShapeDtypeStruct``.
    """
    x = _Inputs(gaussians, cameras, None, None, None, None, None)
    return compile_render(_render, x, config, required)


__all__ = ["render"]
