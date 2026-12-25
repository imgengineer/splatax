# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Rendering of packed Gaussians."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from flax import struct
from jax import Array
from jax.typing import DTypeLike

from .._src.backend import use_cute, use_pallas
from .._src.cameras import Cameras
from .._src.ops.intersection import encode_tile_offsets, intersect_tiles
from .._src.ops.rasterization import rasterize_3dgs
from ..gaussians import ActivatedGaussians
from ..rendering._capacity import render_compiled
from ..rendering._config import RenderConfig
from ..rendering._gaussians_3d import project_3d, render_3d
from ._pack import PackedGaussians
from ._sh_codec import decompress_sh3

_SETTINGS = (
    "sh_degree",
    "near",
    "far",
    "radius_clip",
    "eps2d",
    "tile_size",
    "max_intersections",
)


class InferenceOutput(struct.PyTreeNode):
    """Image returned by :func:`~splatax.inference.render`.

    Attributes:
        rgbt: Colors, followed by the transmittance ``1 - alpha``, ``(1, H, W, 4)``.
        overflow: Whether (tile, Gaussian) pairs were dropped because
            ``RenderConfig.max_intersections`` was too small, ``bool`` scalar.
        required_intersections: The ``max_intersections`` that holds all pairs, ``int32`` scalar.
    """

    rgbt: Array
    overflow: Array
    required_intersections: Array


class _Inputs(NamedTuple):
    """Array arguments of :func:`render`."""

    gaussians: PackedGaussians
    cameras: Cameras
    background: Array | None


class _Projected(NamedTuple):
    """Projected Gaussians and the Gaussians of each tile of 16 pixels.

    ``aos`` holds the means, conics, opacities and colors in one array, in which case the
    separate arrays are not written.
    """

    means2d: Array
    conics: Array
    opacities: Array
    colors: Array
    aos: Array | None
    gaussian_ids: Array
    offsets: Array
    pair_count: Array
    required: Array
    overflow: Array


def _sh_degree(gaussians: PackedGaussians, config: RenderConfig) -> int:
    """Degree up to which spherical harmonics are evaluated, -1 for colors."""
    stored = -1 if gaussians.sh_degree is None else gaussians.sh_degree
    degree = stored if config.sh_degree is None else config.sh_degree
    if degree > stored:
        raise ValueError(f"sh_degree={degree}, but the Gaussians have {gaussians.sh_degree}")
    return degree


def _project(x: _Inputs, config: RenderConfig, dtype: Any) -> _Projected:
    """Project the Gaussians with the inference kernels and sort them into tiles."""
    g, cameras = x.gaussians, x.cameras
    width, height = cameras.width, cameras.height
    n = g.num_gaussians
    size, cols, rows = 16, math.ceil(width / 16), math.ceil(height / 16)
    x64 = bool(jax.config.jax_enable_x64)
    fused = dtype == jnp.float16
    if g.sh_degree is None:
        color_mode = 0
    elif g.sh_degree < 3:
        color_mode = 1
    else:
        color_mode = {"none": 2, "32b": 3, "16b": 4}[g.sh_compression]
    options: dict[str, Any] = {
        "scene_sh_degree": -1 if g.sh_degree is None else g.sh_degree,
        "eff_sh_degree": _sh_degree(g, config),
        "color_mode": color_mode,
        "eps2d": config.eps2d,
        "near_plane": config.near,
        "far_plane": config.far,
        "radius_clip": config.radius_clip,
        "sh_compressed": None if g.sh_scales is None else (g.colors, g.sh_scales),
        "return_aos": fused,
        "skip_soa_when_aos": fused,
        "skip_culled_writes": True,
    }
    project: Any
    if use_pallas(jnp.float32):
        from .._src.pallas._inference_proj import infer_proj_sh_pallas as project
        from .._src.pallas.isect import should_use_inline_meta_3dgs

        options["block_aabb"] = g.block_bounds
        inline = should_use_inline_meta_3dgs(n, 1, cols, rows, x64=x64, is_padded_call=True)
    else:
        from .._src.cute._inference_proj import infer_proj_sh_cute as project
        from .._src.cute.isect import should_use_inline_meta_3dgs_cute

        inline = should_use_inline_meta_3dgs_cute(n, 1, cols, rows, x64=x64)
    radii, means2d, depths, conics, opacities, colors, tile_counts = project(
        g.means,
        g.quats_scales_opacities,
        g.colors,
        cameras.viewmats[0],
        cameras.Ks[0],
        width,
        height,
        tile_count_spec=(size, cols, rows, inline),
        **options,
    )
    aos = colors if fused else None
    _, tile_ids, gaussian_ids, pair_count, required, overflow = intersect_tiles(
        means2d,
        radii,
        depths,
        size,
        cols,
        rows,
        sort=True,
        conics=conics,
        opacities=opacities,
        max_isects=config.max_intersections,
        _skip_tail=not x64,
        _return_overflow=True,
        _precomputed_counts=(tile_counts, inline),
        _packed_aos=aos,
    )
    offsets = encode_tile_offsets(tile_ids, 1, cols, rows, _pair_count=pair_count)
    return _Projected(
        means2d,
        conics,
        opacities,
        colors,
        aos,
        gaussian_ids,
        offsets,
        pair_count,
        required[0],
        overflow[0],
    )


def _rasterize(p: _Projected, x: _Inputs, tile_size: int, dtype: Any) -> Array:
    """Render RGBT, for tiles of 8 pixels by testing each quarter of the tiles of 16 pixels."""
    values = p.means2d, p.conics, p.colors, p.opacities, x.cameras.width, x.cameras.height
    lists = p.offsets, p.gaussian_ids
    background = None if x.background is None else x.background.reshape(1, 3)
    fused = dtype == jnp.float16
    subtiles: Any
    tiles: Any
    if use_pallas(jnp.float32):
        from .._src.pallas.inference_fused import (
            infer_rasterize_macro16_pallas as subtiles,
            infer_rasterize_rgbt_f16_pallas as tiles,
        )
    else:
        from .._src.cute.inference_fused import (
            infer_rasterize_macro16_cute as subtiles,
            infer_rasterize_rgbt_f16_cute as tiles,
        )
    if tile_size == 8:
        out = subtiles(
            *values,
            *lists,
            background=background,
            pair_count=p.pair_count,
            output_rgbt_f16=fused,
            packed_aos=p.aos,
        )
    elif fused:
        out = tiles(
            *values,
            16,
            *lists,
            background=background,
            pair_count=p.pair_count,
            packed_aos=p.aos,
        )
    else:
        out = rasterize_3dgs(*values, 16, *lists, backgrounds=background, _pair_count=p.pair_count)
    if fused:
        return out
    rgb, alpha = out
    return jnp.concatenate([rgb, 1.0 - alpha], axis=-1).astype(dtype)


def _unpack(g: PackedGaussians) -> tuple[ActivatedGaussians, Array | None]:
    """Gaussians in ``float32``, with colors if they have no spherical harmonics."""
    qso = g.quats_scales_opacities.astype(jnp.float32)
    colors = g.colors
    if g.sh_scales is not None:
        colors = decompress_sh3(colors, g.sh_scales, g.sh_compression)
    colors = colors.astype(jnp.float32)
    splats = ActivatedGaussians(g.means.T, qso[:, :4], qso[:, 4:7], qso[:, 7])
    if g.sh_degree is None:
        return splats, colors[:, :3]
    return splats.replace(sh0=colors[:, :1], shN=colors[:, 1:]), None


def _has_kernels() -> bool:
    return use_pallas(jnp.float32) or use_cute(jnp.float32)


def _count(x: _Inputs, config: RenderConfig, dtype: Any) -> Array:
    """Number of (tile, Gaussian) pairs."""
    if _has_kernels():
        return _project(x, config, dtype).required
    splats, colors = _unpack(x.gaussians)
    return project_3d(splats, x.cameras, config, colors=colors).tiles.required[0]


def _render(x: _Inputs, config: RenderConfig, dtype: Any) -> InferenceOutput:
    assert config.tile_size is not None
    if _has_kernels():
        p = _project(x, config, dtype)
        return InferenceOutput(_rasterize(p, x, config.tile_size, dtype), p.overflow, p.required)
    splats, colors = _unpack(x.gaussians)
    out = render_3d(splats, x.cameras, config, colors=colors, background=x.background)
    rgbt = jnp.concatenate([out.image, 1.0 - out.alpha], axis=-1).astype(dtype)
    return InferenceOutput(rgbt, out.overflow, out.required)


def render(
    gaussians: PackedGaussians,
    cameras: Cameras,
    config: RenderConfig = RenderConfig(),
    *,
    background: Array | None = None,
    dtype: DTypeLike = jnp.float16,
) -> InferenceOutput:
    """Render packed Gaussians as fast as possible, without gradients.

    Outside ``jax.jit``, it runs a compiled function, which is kept for further calls with the
    same settings and shapes. It then waits for each image to check that no (tile, Gaussian) pair
    was dropped, and repeats the call with more memory if necessary. With
    ``config.max_intersections`` it returns at once, and ``overflow`` of the result tells whether
    the image is complete.

    Args:
        gaussians: Result of :func:`~splatax.inference.pack`.
        cameras: One pinhole camera without distortion.
        config: Settings, of which ``sh_degree``, ``near``, ``far``, ``radius_clip``, ``eps2d``,
            ``tile_size`` (8 by default, or 16) and ``max_intersections`` can be changed.
        background: Color behind the Gaussians, ``(3,)``, black by default.
        dtype: ``float16`` or ``float32``, the type of the image. ``float16`` is faster.

    Returns:
        The rendered image.
    """
    for field in dataclasses.fields(config):
        if field.name not in _SETTINGS and getattr(config, field.name) != field.default:
            raise ValueError(f"inference.render cannot change {field.name}")
    if config.tile_size is None:
        config = dataclasses.replace(config, tile_size=8)
    if config.tile_size not in (8, 16):
        raise ValueError(f"tile_size={config.tile_size} is not one of (8, 16)")
    dtype = jnp.dtype(dtype)
    if dtype.name not in ("float16", "float32"):
        raise ValueError(f"dtype={dtype.name} is neither float16 nor float32")
    cameras.validate()
    if cameras.viewmats.shape != (1, 4, 4) or not cameras.is_plain_pinhole:
        raise ValueError("inference.render needs one pinhole camera without distortion")
    _sh_degree(gaussians, config)
    if background is not None:
        background = jnp.asarray(background, dtype=jnp.float32)
    inputs = _Inputs(gaussians, cameras, background)
    return render_compiled(_render, _count, inputs, config, dtype)


__all__ = ["InferenceOutput", "render"]
