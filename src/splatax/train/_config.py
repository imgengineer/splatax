# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Training configuration dataclass, schedule parsing, and splat initialization."""

from __future__ import annotations

import copy
import functools
import math
import os
from dataclasses import FrozenInstanceError, dataclass
from typing import TYPE_CHECKING, Any, Literal

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array

from .._src.scene.gaussian_scene import GaussianScene
from ..data._loading import DEFAULT_NUM_WORKERS
from ..data._points import knn_scale_init


@functools.partial(jax.jit, static_argnums=(2,))
def _downsample_view(target_rgb: Array, Ks: Array, factor: int) -> tuple[Array, Array]:
    """Box-downsample RGB target by integer ``factor`` and rescale camera intrinsics consistently."""
    h, w, ch = int(target_rgb.shape[-3]), int(target_rgb.shape[-2]), int(target_rgb.shape[-1])
    hd, wd = h // factor, w // factor
    lead = target_rgb.shape[:-3]
    crop = target_rgb[..., : hd * factor, : wd * factor, :]
    img = (
        crop.astype(jnp.float32) * jnp.float32(1.0 / 255.0)
        if crop.dtype == jnp.uint8
        else crop.astype(jnp.float32)
    )
    ds = img.reshape(*lead, hd, factor, wd, factor, ch).mean(axis=(-4, -2))
    ks_ds = Ks.at[..., :2, :].divide(jnp.float32(factor))
    return ds, ks_ds


def _downsample_mask(mask: Array, factor: int) -> Array:
    """Keep the pixels of :func:`_downsample_view` whose ``factor ** 2`` pixels are all kept."""
    h, w = int(mask.shape[-2]) // factor, int(mask.shape[-1]) // factor
    crop = mask[..., : h * factor, : w * factor]
    return crop.reshape(*mask.shape[:-2], h, factor, w, factor).all(axis=(-3, -1))


def _xla_deterministic_ops_enabled() -> bool:
    """Whether ``XLA_FLAGS`` turns on ``--xla_gpu_deterministic_ops`` (the last setting wins).

    XLA reads the variable when JAX initializes its GPU backend, so it must be set before that.
    """
    enabled = False
    for token in os.environ.get("XLA_FLAGS", "").split():
        name, _, value = token.partition("=")
        if name == "--xla_gpu_deterministic_ops":
            enabled = value.lower() in ("", "true", "1")
    return enabled


def _sample_depth_at_points(depth_map: Array, points_2d: Array) -> Array:
    """Differentiable bilinear sampling of ``depth_map [H, W]`` at ``points_2d [M, 2]`` ``(u, v)``."""
    h, w = int(depth_map.shape[0]), int(depth_map.shape[1])
    u = jnp.clip(points_2d[:, 0], 0.0, float(max(w - 1, 0)))
    v = jnp.clip(points_2d[:, 1], 0.0, float(max(h - 1, 0)))
    u0 = jnp.floor(u).astype(jnp.int32)
    v0 = jnp.floor(v).astype(jnp.int32)
    u1 = jnp.minimum(u0 + 1, w - 1)
    v1 = jnp.minimum(v0 + 1, h - 1)
    wu = u - u0.astype(jnp.float32)
    wv = v - v0.astype(jnp.float32)
    d00 = depth_map[v0, u0]
    d01 = depth_map[v0, u1]
    d10 = depth_map[v1, u0]
    d11 = depth_map[v1, u1]
    return (1.0 - wv) * ((1.0 - wu) * d00 + wu * d01) + wv * ((1.0 - wu) * d10 + wu * d11)


def parse_resolution_schedule_arg(spec: str) -> tuple[tuple[int, int], ...]:
    """Parse a comma-separated ``until_step:factor`` resolution schedule string.

    An empty or whitespace-only string returns ``()``. For example, ``"4000:4,10000:2"``
    returns ``((4000, 4), (10000, 2))``. Raises ``ValueError`` on malformed entries or
    values outside ``until_step >= 0`` and ``factor >= 1``.
    """
    text = spec.strip()
    if not text:
        return ()
    pairs: list[tuple[int, int]] = []
    for raw_item in text.split(","):
        item = raw_item.strip()
        parts = item.split(":")
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            raise ValueError(
                f"Invalid resolution schedule entry {raw_item!r}; expected 'until_step:factor'"
            )
        try:
            until_step = int(parts[0].strip())
            factor = int(parts[1].strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid resolution schedule entry {raw_item!r}; step and factor must be integers"
            ) from exc
        if until_step < 0 or factor < 1:
            raise ValueError(
                "resolution_schedule entries must satisfy until_step >= 0 and factor >= 1, "
                f"got {(until_step, factor)!r}"
            )
        pairs.append((until_step, factor))
    return tuple(sorted(pairs))


@dataclass
class TrainConfig:
    """Configuration for 3DGS / 2DGS / 3DGUT training.

    Attributes:
        max_steps: Number of steps of :func:`train`, and length of the decay to ``means_lr_final``.
        sh_degree: Highest degree of the spherical harmonics (SH) that represent the colors.
        sh_degree_interval: Steps between the activations of two SH degrees, starting with
            degree 0.
        init_opacity: Opacity of the initial Gaussians. Used by :func:`train` only.
        init_scale: Factor on the initial scales, which are the RMS distances of the points to
            their three nearest neighbors. Used by :func:`train` only.
        means_lr: Learning rate of the positions, multiplied by the ``scene_scale`` of the
            :class:`Trainer`.
        means_lr_final: Learning rate of the positions after an exponential decay over
            ``max_steps``, also multiplied by the scene scale. ``None`` keeps ``means_lr``.
        means_lr_delay_steps: Length of a warm-up of the decaying learning rate in steps.
        means_lr_delay_mult: Factor on the learning rate at the start of this warm-up.
        scales_lr: Learning rate of the logarithmic scales.
        opacities_lr: Learning rate of the opacity logits.
        quats_lr: Learning rate of the quaternions.
        sh0_lr: Learning rate of the SH coefficients of degree 0.
        shN_lr: Learning rate of the SH coefficients of higher degrees, ``shN``.
        shN_moment_dtype: Storage of the Adam moments of ``shN``: ``"float32"``, ``"bfloat16"``,
            ``"bfloat16_row"`` (bfloat16 first moments and one second moment per Gaussian) or
            ``"rmsprop_row"`` (only the second moment per Gaussian).
        shn_active_ratio: Fraction of the Gaussians whose ``shN`` is rendered and trained: those
            with the largest second moments. Values below 1 require ``"bfloat16_row"`` or
            ``"rmsprop_row"`` moments and have an effect only on the Pallas backend with one
            camera per step.
        shn_active_start_iter: First step with this selection.
        shn_active_update_every: Steps between two updates of its threshold.
        resolution_schedule: Pairs ``(until_step, factor)``. The images are downsampled by the
            ``factor`` of the first pair with ``step < until_step``, unless a side would become
            shorter than 16 pixels.
        tile_bwd_keep_ratio: Expected fraction of the screen tiles that pass on their gradient.
            Tiles with a large gradient are kept more often.
        tile_bwd_start_iter: First step with this sampling.
        tile_bwd_stop_iter: First step after this sampling. ``None`` samples until the end.
        adam_bias_correction: Whether to correct the bias of the Adam moments.
        ssim_lambda: Weight of the SSIM term in the image loss
            ``(1 - ssim_lambda) * L1 + ssim_lambda * (1 - SSIM)``.
        opacity_reg: Weight of the mean opacity in the loss.
        scale_reg: Weight of the mean scale in the loss.
        normal_loss_weight: Weight of the loss between the rendered normals and the normals of the
            depth map. 2DGS only.
        normal_loss_depth: Depth map that these normals are computed from, ``"expected"`` or
            ``"accumulated"``.
        normal_start_iter: Step after which the normal loss is active, or 0 for all steps.
        dist_loss_weight: Weight of the depth distortion loss. 2DGS only.
        dist_start_iter: Step after which the distortion loss is active, or 0 for all steps.
        near_plane: Smallest rendered depth. ``None`` selects 0.2 for 2DGS and 0.01 otherwise.
        far_plane: Largest rendered depth. ``None`` selects 200 for 2DGS and 1e10 otherwise.
        depth_loss: Whether to compare the rendered depth with the sparse depths given to
            :meth:`Trainer.train_step`: the L1 distance of the inverse depths times the scene
            scale.
        depth_lambda: Weight of the depth loss.
        pose_opt: Whether to optimize a correction of the camera pose of every training image.
        pose_opt_lr: Learning rate of the pose corrections.
        pose_opt_reg: Weight decay of the pose corrections.
        post_processing: Color correction of the renders in the loss: ``"none"``,
            ``"bilateral_grid"`` (see :class:`BilateralGrid`) or ``"ppisp"`` (see :class:`PPISP`).
        bilateral_grid_shape: Number of grid cells in x, y and luminance.
        bilateral_grid_lr: Learning rate of the bilateral grids.
        bilateral_grid_tv_weight: Weight of the total variation of the grids in the loss.
        ppisp_lr: Learning rate of the PPISP parameters.
        ppisp_reg_weight: Factor on the regularization of :class:`PPISPConfig` in the loss.
        lpips_net: Network of the LPIPS metric in :meth:`Trainer.evaluate`, ``"alex"`` or ``"vgg"``.
        eval_color_correct: Whether :meth:`Trainer.evaluate` also reports the metrics of
            color-corrected renders.
        strategy: ``"default"`` for :class:`~splatax.DefaultStrategy` or ``"mcmc"`` for
            :class:`~splatax.MCMCStrategy`.
        mode: ``"3dgs"``, ``"2dgs"`` or ``"3dgut"``. In the last mode, only the MCMC strategy adds
            Gaussians.
        packed: Whether the projection returns only the visible Gaussians. Such steps are compiled
            only on the Pallas backend, for 3DGS and 2DGS with pinhole cameras. They ignore
            ``shn_active_ratio`` and ``tile_bwd_keep_ratio``.
        absgrad: Whether the default strategy uses sums of absolute gradients (AbsGS). It then
            needs a larger ``grow_grad2d``, for example 0.0006.
        grow_grad2d: Gradient above which the default strategy clones or splits a Gaussian.
        prune_opa: Opacity below which the default strategy removes a Gaussian.
        antialiased: Whether to use the antialiasing of Mip-Splatting. 3DGS only.
        tile_size: Side length of the screen tiles in pixels.
        cap_max: Largest number of Gaussians of the MCMC strategy.
        grow_budget_max: Largest number of Gaussians after the densification of the default
            strategy. The limit rises to this value from the initial number, and the Gaussians with
            the largest gradients are preferred. ``None`` sets no limit. Requires
            ``use_bucketing``.
        post_prune_every: Steps between removals of transparent Gaussians after the densification
            of the default strategy, or 0 for none. Requires ``use_bucketing``.
        post_prune_stop_iter: Last step with such a removal.
        post_prune_opa: Opacity below which they remove a Gaussian.
        seed: Seed of the image order in :func:`train` and of the random numbers of the strategy,
            the tile sampling and the rounding of bfloat16 second moments.
        deterministic: Whether to use bitwise-reproducible gradients. 3DGS only, see
            :func:`~splatax.rasterization`.
        use_jit: Whether to compile the training step and the evaluation. Uncompiled steps ignore
            ``shn_active_ratio`` and ``tile_bwd_keep_ratio``.
        use_bucketing: Whether to pad the arrays to a capacity (see :func:`bucket_capacity`), so
            that a new number of Gaussians does not always need a new compilation.
        bucket_min_size: Smallest capacity.
        bucket_step: Distance between the capacities. ``None`` selects powers of two and, for large
            scenes, quarters between them.
        jit_cache_maxsize: Number of compiled functions that the trainer keeps.
        adaptive_max_isects: Whether to start with a small buffer for the intersections of
            Gaussians and tiles, which grows on demand.
        cache_images: Whether to keep the decoded images in host memory. ``"auto"`` does so up to
            4 GiB. Used by :func:`train` only.
        num_workers: Number of processes that load images otherwise. Used by :func:`train` only.
        normalize: Whether the input cameras and points were normalized (``None``: unknown).
            Training does not use it. It is stored in checkpoints, which can then only be resumed
            in the same frame.
    """

    max_steps: int = 30_000
    sh_degree: int = 3
    sh_degree_interval: int = 1000
    init_opacity: float = 0.1
    init_scale: float = 1.0
    means_lr: float = 1.6e-4
    means_lr_final: float | None = None
    means_lr_delay_steps: int = 0
    means_lr_delay_mult: float = 1.0
    scales_lr: float = 5e-3
    opacities_lr: float = 5e-2
    quats_lr: float = 1e-3
    sh0_lr: float = 2.5e-3
    shN_lr: float = 2.5e-3 / 20.0
    shN_moment_dtype: Literal["float32", "bfloat16", "bfloat16_row", "rmsprop_row"] = "float32"
    shn_active_ratio: float = 1.0
    shn_active_start_iter: int = 15_000
    shn_active_update_every: int = 500
    resolution_schedule: tuple[tuple[int, int], ...] = ()
    tile_bwd_keep_ratio: float = 1.0
    tile_bwd_start_iter: int = 0
    tile_bwd_stop_iter: int | None = None
    adam_bias_correction: bool = True
    ssim_lambda: float = 0.2
    opacity_reg: float = 0.0
    scale_reg: float = 0.0
    normal_loss_weight: float = 0.0
    normal_loss_depth: Literal["expected", "accumulated"] = "expected"
    normal_start_iter: int = 0
    dist_loss_weight: float = 0.0
    dist_start_iter: int = 0
    near_plane: float | None = None
    far_plane: float | None = None
    depth_loss: bool = False
    depth_lambda: float = 1e-2
    pose_opt: bool = False
    pose_opt_lr: float = 1e-5
    pose_opt_reg: float = 1e-6
    post_processing: Literal["none", "bilateral_grid", "ppisp"] = "none"
    bilateral_grid_shape: tuple[int, int, int] = (16, 16, 8)
    bilateral_grid_lr: float = 2e-3
    bilateral_grid_tv_weight: float = 10.0
    ppisp_lr: float = 2e-3
    ppisp_reg_weight: float = 1.0
    lpips_net: Literal["alex", "vgg"] = "alex"
    eval_color_correct: bool = False
    strategy: Literal["default", "mcmc"] = "default"
    mode: Literal["3dgs", "2dgs", "3dgut"] = "3dgs"
    packed: bool = False
    absgrad: bool = False
    grow_grad2d: float = 0.0002
    prune_opa: float = 0.005
    antialiased: bool = False
    tile_size: int = 16
    cap_max: int = 1_000_000
    grow_budget_max: int | None = None
    post_prune_every: int = 0
    post_prune_stop_iter: int = 0
    post_prune_opa: float = 0.015
    seed: int = 42
    deterministic: bool = False
    use_jit: bool = True
    use_bucketing: bool = False
    bucket_min_size: int = 1024
    bucket_step: int | None = None
    jit_cache_maxsize: int = 32
    adaptive_max_isects: bool = True
    cache_images: bool | Literal["auto"] = False
    num_workers: int = DEFAULT_NUM_WORKERS
    normalize: bool | None = None

    def _fixed_copy(self) -> TrainConfig:
        """Return a copy that refuses changes, as a trainer would ignore most of them."""
        fixed = copy.copy(self)
        fixed.__dict__["_fixed"] = True
        return fixed

    if not TYPE_CHECKING:  # Seeing this method, type checkers would accept misspelled fields.

        def __setattr__(self, name: str, value: Any) -> None:
            if "_fixed" in self.__dict__:
                raise FrozenInstanceError(
                    f"Cannot change {name!r}: a Trainer reads its configuration when it is "
                    "created. Create a new Trainer with dataclasses.replace(trainer.cfg, ...) "
                    "instead, and load a checkpoint of the old one to continue its training"
                )
            super().__setattr__(name, value)

    def _geometry_weights(self, step: int) -> tuple[float, float]:
        """Return the 2DGS weights active at this step on every training path."""
        if self.mode != "2dgs":
            return 0.0, 0.0
        normal = (
            self.normal_loss_weight
            if self.normal_start_iter <= 0 or step > self.normal_start_iter
            else 0.0
        )
        dist = (
            self.dist_loss_weight
            if self.dist_start_iter <= 0 or step > self.dist_start_iter
            else 0.0
        )
        return max(float(normal), 0.0), max(float(dist), 0.0)


def _rgb_to_sh0(rgb: Array) -> Array:
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


def create_splats_from_points(
    points: Array,
    colors: Array,
    *,
    sh_degree: int = 3,
    init_opacity: float = 0.1,
    init_scale: float = 1.0,
    scene_id: str = "scene",
) -> GaussianScene:
    """Initialize a :class:`GaussianScene` from a point cloud ``(N, 3)`` & RGB ``(N, 3)``."""
    pts = jnp.asarray(points, dtype=jnp.float32)
    rgb = jnp.clip(jnp.asarray(colors, dtype=jnp.float32), 0.0, 1.0)
    n = int(pts.shape[0])

    if n >= 4:
        log_avg_dist = knn_scale_init(pts, k=3)
        scales = (log_avg_dist + math.log(max(init_scale, 1e-6)))[:, None]
        scales = jnp.broadcast_to(scales, (n, 3))
    else:
        scales = jnp.full((n, 3), math.log(max(init_scale * 0.1, 1e-4)), dtype=jnp.float32)

    quats = jnp.zeros((n, 4), dtype=jnp.float32).at[:, 0].set(1.0)
    opa_clamped = max(1e-6, min(1.0 - 1e-6, float(init_opacity)))
    opacities = jnp.full((n,), math.log(opa_clamped / (1.0 - opa_clamped)), dtype=jnp.float32)
    sh0 = _rgb_to_sh0(rgb)[:, None, :]
    n_shn = (sh_degree + 1) ** 2 - 1
    shN = jnp.zeros((n, n_shn, 3), dtype=jnp.float32)

    return GaussianScene.from_splats(
        {
            "means": nnx.Param(pts),
            "scales": nnx.Param(scales),
            "quats": nnx.Param(quats),
            "opacities": nnx.Param(opacities),
            "sh0": nnx.Param(sh0),
            "shN": nnx.Param(shN),
        },
        id=scene_id,
    )
