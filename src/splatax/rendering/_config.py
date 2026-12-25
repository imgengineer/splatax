# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Settings and results of :func:`splatax.render`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

from flax import struct
from jax import Array

from .._src.cameras import UnscentedTransform
from ..ops._tiles import TileIntersections

RenderMethod = Literal["3dgs", "2dgs", "3dgut"]
Projection = Literal["ewa", "ut"]
DepthMode = Literal["accumulated", "expected"]
DepthOrder = Literal["z", "distance"]


@dataclass(frozen=True, kw_only=True)
class RenderConfig:
    """Settings of :func:`~splatax.render`.

    Immutable and hashable, so that a function compiled with ``jax.jit`` can take it as a static
    argument. Construction raises ``ValueError`` for settings that do not go together.

    Attributes:
        method: ``"3dgs"`` projects 3D Gaussians to the image and evaluates the 2D Gaussians
            there. ``"2dgs"`` renders flat Gaussians, whose third scale is not used, where each
            ray meets their plane. ``"3dgut"`` evaluates 3D Gaussians along each ray and works
            for every camera model.
        projection: How ``"3dgs"`` and ``"3dgut"`` project Gaussians. ``"ewa"`` linearizes the
            camera at the mean, ``"ut"`` uses the unscented transform, which every camera model
            supports. ``None`` is ``"ewa"`` for ``"3dgs"`` and ``"ut"`` for ``"3dgut"``. On the
            GPU, ``"3dgs"`` with ``"ut"`` has no gradient with respect to means, rotations and
            scales.
        sh_degree: Degree up to which spherical harmonics are evaluated. ``None`` evaluates all
            coefficients.
        extras_sh_degree: Set if ``extras`` are spherical harmonics coefficients, to the degree
            up to which they are evaluated.
        color: Whether to render color.
        depth: ``"accumulated"`` renders the depth weighted like the color, ``"expected"``
            divides it by the alpha.
        ray_depth: Whether ``depth`` is the distance along each ray to the point of highest
            density instead of the ``z`` coordinate of the mean. Only for ``"3dgut"``.
        median_depth: Whether to render the depth of the Gaussian with which the alpha reaches
            one half. Only for ``"2dgs"``.
        normals: Whether to render normals. For ``"2dgs"`` and ``"3dgut"``.
        distortion: Whether to render the depth distortion. Only for ``"2dgs"``.
        near: Gaussians closer than this are left out.
        far: Gaussians farther away than this are left out.
        radius_clip: Gaussians whose radii are at most this many pixels are left out.
        eps2d: Variance in square pixels added to each projected Gaussian, except for ``"2dgs"``.
        antialiased: Whether opacities are reduced by the factor by which ``eps2d`` enlarges the
            projected Gaussians. Only for ``"3dgs"``.
        tile_size: Edge length of a tile in pixels: 4, 8 or 16, and 8 or 16 for ``"3dgut"``.
            ``None`` selects it.
        channel_chunk: Largest number of channels rendered in one pass.
        max_intersections: Number of (tile, Gaussian) pairs that memory is reserved for.
            ``None`` lets :func:`~splatax.render` find it. Inside ``jax.jit`` it then follows
            from the numbers of Gaussians and tiles, which can take much more memory than
            needed. Pairs beyond it are dropped, which ``RenderOutput.overflow`` reports.
        absgrad: Whether the gradient of ``means2d_perturbation`` adds up absolute values.
        deterministic: Whether gradients are bitwise reproducible. Only for ``"3dgs"``, one scene
            per call, on the Pallas back end or the CPU.
        axis_name: Name of the mapped axis over which the Gaussians are distributed. The devices
            of the axis render all Gaussians together, each for its own cameras.
        depth_order: Whether Gaussians are sorted by their ``"z"`` coordinate or by their
            ``"distance"`` from the camera. ``"distance"`` needs the unscented transform and lets
            ``"ftheta"`` cameras see more than 180 degrees. LiDARs always use the distance.
        unscented: Parameters of the unscented transform.
        info: Whether to return the projected Gaussians and the tile lists.
    """

    method: RenderMethod = "3dgs"
    projection: Projection | None = None
    sh_degree: int | None = None
    extras_sh_degree: int | None = None
    color: bool = True
    depth: DepthMode | None = None
    ray_depth: bool = False
    median_depth: bool = False
    normals: bool = False
    distortion: bool = False
    near: float = 0.01
    far: float = 1e10
    radius_clip: float = 0.0
    eps2d: float = 0.3
    antialiased: bool = False
    tile_size: int | None = None
    channel_chunk: int = 32
    max_intersections: int | None = None
    absgrad: bool = False
    deterministic: bool = False
    axis_name: str | None = None
    depth_order: DepthOrder = "z"
    unscented: UnscentedTransform = UnscentedTransform()
    info: bool = False

    def __post_init__(self) -> None:
        for name, value, choices in (
            ("method", self.method, get_args(RenderMethod)),
            ("projection", self.projection, (None, *get_args(Projection))),
            ("depth", self.depth, (None, *get_args(DepthMode))),
            ("depth_order", self.depth_order, get_args(DepthOrder)),
        ):
            if value not in choices:
                raise ValueError(f"{name}={value!r} is not one of {choices}")
        for name, on, methods in (
            ("ray_depth", self.ray_depth, ("3dgut",)),
            ("median_depth", self.median_depth, ("2dgs",)),
            ("distortion", self.distortion, ("2dgs",)),
            ("normals", self.normals, ("2dgs", "3dgut")),
            ("antialiased", self.antialiased, ("3dgs",)),
            ("projection", self.projection is not None, ("3dgs", "3dgut")),
        ):
            if on and self.method not in methods:
                raise ValueError(f"{name} needs method {' or '.join(map(repr, methods))}")
        if self.ray_depth and self.depth is None:
            raise ValueError("ray_depth needs depth='accumulated' or depth='expected'")
        if self.antialiased and self.uses_ut:
            raise ValueError("antialiased needs projection='ewa'")
        if self.depth_order == "distance" and not self.uses_ut:
            raise ValueError("depth_order='distance' needs projection='ut'")
        tile_sizes = (8, 16) if self.method == "3dgut" else (4, 8, 16)
        if self.tile_size is not None and self.tile_size not in tile_sizes:
            raise ValueError(f"tile_size={self.tile_size} is not one of {tile_sizes}")
        if self.max_intersections is not None and self.max_intersections < 1:
            raise ValueError("max_intersections must be positive")
        if self.channel_chunk < 1:
            raise ValueError("channel_chunk must be positive")
        for name, on in (
            ("axis_name", self.axis_name is not None),
            ("deterministic", self.deterministic),
        ):
            if on and (self.method != "3dgs" or self.uses_ut):
                raise ValueError(f"{name} needs method='3dgs' and projection='ewa'")
        if self.deterministic and self.axis_name is not None:
            raise ValueError("deterministic does not go together with axis_name")

    @property
    def uses_ut(self) -> bool:
        """Whether Gaussians are projected with the unscented transform."""
        return self.projection == "ut" or (self.projection is None and self.method == "3dgut")

    def tile_size_for(self, width: int, height: int) -> int:
        """``tile_size``, or the selected one for an image of this size."""
        if self.tile_size is not None:
            return self.tile_size
        return 8 if self.method == "3dgut" and min(width, height) < 1080 else 16


class RenderInfo(struct.PyTreeNode):
    """Projected Gaussians of a rendered image, returned with ``RenderConfig(info=True)``.

    The arrays hold zeros for Gaussians that are not visible.

    Attributes:
        means2d: Projected means in pixels, ``(..., C, N, 2)``. For a LiDAR, azimuth and
            elevation in radians times ``1024``.
        radii: ``int32`` half extents of the projected Gaussians in pixels, ``(..., C, N, 2)``.
            A Gaussian is visible if both are positive.
        depths: Depths, ``(..., C, N)``.
        opacities: Opacities, ``(..., C, N)``.
        conics: Upper triangles ``(xx, xy, yy)`` of the inverse 2D covariances,
            ``(..., C, N, 3)``. ``None`` for ``"2dgs"``.
        ray_transforms: Transforms from pixels to the planes of flat Gaussians,
            ``(..., C, N, 3, 3)``. Only for ``"2dgs"``.
        normals: Normals of flat Gaussians in camera space, ``(..., C, N, 3)``. Only for
            ``"2dgs"``.
        tiles: Gaussians of each tile.
    """

    means2d: Array
    radii: Array
    depths: Array
    opacities: Array
    conics: Array | None
    ray_transforms: Array | None
    normals: Array | None
    tiles: TileIntersections


class RenderOutput(struct.PyTreeNode):
    """Images returned by :func:`~splatax.render`.

    ``...`` stands for the batch dimensions of the Gaussians. Images that
    :class:`RenderConfig` does not ask for are ``None``.

    Attributes:
        rgb: Colors, ``(..., C, H, W, 3)``, or the channels of ``colors``.
        alpha: Accumulated opacities, ``(..., C, H, W, 1)``.
        depth: Depths, ``(..., C, H, W, 1)``.
        median_depth: Median depths, ``(..., C, H, W, 1)``. Their gradient goes to the Gaussian
            whose depth they are.
        normals: Accumulated normals in world space, ``(..., C, H, W, 3)``.
        distortion: Depth distortion, ``(..., C, H, W, 1)``.
        extras: Rendered ``extras``, ``(..., C, H, W, E)``.
        overflow: Whether (tile, Gaussian) pairs were dropped because
            ``RenderConfig.max_intersections`` was too small, ``bool`` scalar.
        required_intersections: The ``max_intersections`` that holds all pairs, ``int32`` scalar.
        info: Projected Gaussians and tile lists.
    """

    rgb: Array | None
    alpha: Array
    depth: Array | None
    median_depth: Array | None
    normals: Array | None
    distortion: Array | None
    extras: Array | None
    overflow: Array
    required_intersections: Array
    info: RenderInfo | None


__all__ = ["RenderConfig", "RenderInfo", "RenderOutput"]
