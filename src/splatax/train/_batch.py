# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Training images of one step."""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .._src.backend import use_pallas
from .._src.cameras import Cameras
from .._src.numerics import NO_AUTOTUNING
from ._config import TrainConfig


class Batch(NamedTuple):
    """Training images of one step.

    Each combination of shapes compiles its own step.

    Attributes:
        cameras: ``C`` cameras.
        target_rgb: Images with values from 0 to 1, or ``uint8`` images, ``(C, H, W, 3)``. They can
            be in ``pinned_host`` memory, see :func:`splatax.data.training_images`.
        image_ids: Which training image each one is, ``(C,)``, for ``TrainConfig.pose_opt`` and
            ``TrainConfig.post_processing``. ``None`` stands for image 0.
        camera_ids: Which camera took each image, ``(C,)``, for ``post_processing="ppisp"``.
            ``None`` stands for camera 0.
        depth_points: Pixel coordinates ``(u, v)`` of the depth samples, ``(C, M, 2)``, for
            ``TrainConfig.depth_loss``.
        depth_values: Their depths, ``(C, M)``. Samples whose depth is not positive are left out,
            so that images with fewer samples can be padded with zeros.
        mask: Pixels that the image loss compares, boolean ``(C, H, W)``. The other ones are black
            in both images.
    """

    cameras: Cameras
    target_rgb: Array
    image_ids: Array | None = None
    camera_ids: Array | None = None
    depth_points: Array | None = None
    depth_values: Array | None = None
    mask: Array | None = None


def is_on_host(images: Array) -> bool:
    """Whether the images are in ``pinned_host`` memory."""
    sharding = getattr(images, "sharding", None)
    return getattr(sharding, "memory_kind", None) == "pinned_host"


def _on_device(images: Array) -> Array:
    return jax.device_put(images, jax.memory.Space.Device) if is_on_host(images) else images


def prepared(batch: Batch, config: TrainConfig, step: int) -> Batch:
    """The images at the resolution of step ``step``, without the fields that it does not use."""
    # The parameters are float32 as well with ``jax_enable_x64``.
    batch = jax.tree.map(lambda x: x.astype(jnp.float32) if x.dtype == jnp.float64 else x, batch)
    cameras, rgb, mask = batch.cameras, batch.target_rgb, batch.mask
    size = (cameras.num_cameras, cameras.height, cameras.width)
    if cameras.viewmats.ndim != 3 or rgb.shape != (*size, 3):
        raise ValueError(
            f"target_rgb has the shape {rgb.shape}, and the cameras need {(*size, 3)}. The "
            f"viewmats have the shape {cameras.viewmats.shape}"
        )
    if mask is not None:
        mask = jnp.asarray(mask, dtype=jnp.bool_)
        if mask.shape != size:
            raise ValueError(f"mask has the shape {mask.shape}, and the cameras need {size}")

    points, values = None, None
    if (
        config.depth_loss
        and batch.depth_points is not None
        and batch.depth_values is not None
        and batch.depth_values.size > 0
    ):
        points = jnp.asarray(batch.depth_points, dtype=jnp.float32)
        values = jnp.asarray(batch.depth_values, dtype=jnp.float32)
        num_samples = values.shape[-1]
        if values.shape != (size[0], num_samples) or points.shape != (size[0], num_samples, 2):
            raise ValueError(
                f"depth_points {points.shape} and depth_values {values.shape} must have the "
                f"shapes (C, M, 2) and (C, M) for the C = {size[0]} cameras"
            )

    factor = next((f for until, f in config.resolution_schedule if step < until), 1)
    if factor > 1 and min(size[1:]) // factor >= 16:
        if cameras.model in ("ftheta", "lidar") or cameras.rays is not None:
            raise ValueError(
                "resolution_schedule needs cameras whose Ks describe the size of the pixels, not "
                "a LiDAR, an 'ftheta' camera or rays"
            )
        rgb, Ks = _downsample(_on_device(rgb), cameras.Ks, factor)
        cameras = cameras.replace(Ks=Ks, height=rgb.shape[1], width=rgb.shape[2])
        if mask is not None:
            mask = _downsample_mask(mask, factor)
        if points is not None:
            points = points / jnp.float32(factor)

    if not use_pallas(jnp.float32):
        rgb = _on_device(rgb)

    image_ids = camera_ids = None
    if config.pose_opt or config.post_processing != "none":
        image_ids, camera_ids = (
            jnp.zeros(size[0], dtype=jnp.int32) if ids is None else jnp.asarray(ids, jnp.int32)
            for ids in (batch.image_ids, batch.camera_ids)
        )
    return Batch(cameras, rgb, image_ids, camera_ids, points, values, mask)


@functools.partial(jax.jit, static_argnums=2, compiler_options=NO_AUTOTUNING)
def _downsample(rgb: Array, Ks: Array, factor: int) -> tuple[Array, Array]:
    """Average blocks of ``factor`` times ``factor`` pixels, and adapt the intrinsics."""
    cameras, height, width = rgb.shape[0], rgb.shape[1] // factor, rgb.shape[2] // factor
    cropped = rgb[:, : height * factor, : width * factor].astype(jnp.float32)
    if rgb.dtype == jnp.uint8:
        cropped = cropped / 255.0
    blocks = cropped.reshape(cameras, height, factor, width, factor, rgb.shape[-1])
    return blocks.mean(axis=(2, 4)), Ks.at[..., :2, :].divide(jnp.float32(factor))


def _downsample_mask(mask: Array, factor: int) -> Array:
    """Keep the blocks of :func:`_downsample` whose pixels are all kept."""
    height, width = mask.shape[1] // factor, mask.shape[2] // factor
    cropped = mask[:, : height * factor, : width * factor]
    return cropped.reshape(mask.shape[0], height, factor, width, factor).all(axis=(2, 4))
